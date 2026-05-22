# correction_lab.py
"""
Manual correction-learning lab for Nemotron RNNT.

Flow:
1. Record a short utterance.
2. RNNT transcribes it normally.
3. The learned sidecar tries to apply past user corrections.
4. You type the corrected sentence if the output is wrong.
5. The lab stores audio, correction metadata, and a frozen-encoder embedding.

This is the testing version of the future app loop. It does not alter RNNT
weights, so normal ASR behavior is preserved unless a learned correction passes
an acoustic similarity threshold.
"""

from __future__ import annotations

import os
import queue
import re
import tempfile
import time
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent
NEMO_TMP_DIR = WORKSPACE_DIR / ".nemo_tmp"
NEMO_TMP_DIR.mkdir(exist_ok=True)
os.environ.setdefault("TMPDIR", str(NEMO_TMP_DIR))
os.environ.setdefault("TEMP", str(NEMO_TMP_DIR))
os.environ.setdefault("TMP", str(NEMO_TMP_DIR))
tempfile.tempdir = str(NEMO_TMP_DIR)

import nemo.collections.asr as nemo_asr
import numpy as np
import pyaudio
import soundfile as sf
from omegaconf import OmegaConf

from correction_sidecar import (
    SAMPLE_RATE,
    CorrectionEvent,
    CorrectionStore,
    PrototypeSidecar,
    crop_audio_for_span,
    encoder_embedding,
    extract_word_offsets,
    find_correction_spans,
    replace_word_span,
    text_words,
)

CHUNK_FRAMES = 1600
RECORD_SECS = 4.0
SILENCE_RMS = 0.003
CORRECTION_ROOT = WORKSPACE_DIR / "correction_data" / "default_user"


class MicRecorder:
    def __init__(self) -> None:
        self.pa: pyaudio.PyAudio | None = None
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = None

    def _cb(self, in_data, frame_count, time_info, status):
        audio = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
        self.q.put(audio)
        return (None, pyaudio.paContinue)

    def start(self) -> None:
        self.clear()
        self.pa = pyaudio.PyAudio()
        self.stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_FRAMES,
            stream_callback=self._cb,
        )
        self.stream.start_stream()

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        if self.pa is not None:
            self.pa.terminate()
            self.pa = None
        self.clear()

    def clear(self) -> None:
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def read_segment(self, secs: float) -> np.ndarray:
        needed_chunks = int(secs * SAMPLE_RATE / CHUNK_FRAMES)
        chunks = []
        for _ in range(needed_chunks):
            try:
                chunks.append(self.q.get(timeout=secs + 1.0))
            except queue.Empty:
                break
        if not chunks:
            return np.zeros(int(secs * SAMPLE_RATE), dtype=np.float32)
        return np.concatenate(chunks)


def make_decoding_cfg():
    return OmegaConf.create(
        {
            "strategy": "greedy_batch",
            "compute_timestamps": True,
            "rnnt_timestamp_type": "word",
            "greedy": {
                "max_symbols": 10,
                "preserve_alignments": False,
                "compute_timestamps": True,
                "loop_labels": True,
                "use_cuda_graph_decoder": False,
                "boosting_tree": None,
                "boosting_tree_alpha": 0.0,
            },
        }
    )


def write_temp_wav(audio: np.ndarray) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
        path = wav_file.name
    sf.write(path, audio, SAMPLE_RATE)
    return path


def transcribe_with_hypothesis(model, audio: np.ndarray):
    wav_path = write_temp_wav(audio)
    try:
        result = model.transcribe(
            [wav_path],
            batch_size=1,
            return_hypotheses=True,
            num_workers=0,
            verbose=False,
            timestamps=True,
        )
    finally:
        os.unlink(wav_path)

    if isinstance(result, tuple):
        result = result[0]
    hyp = result[0]
    text = hyp.text if hasattr(hyp, "text") else str(hyp)
    return text, hyp


def print_banner() -> None:
    print("\nCorrection lab commands:")
    print("  4=Vansh                   -> correct only word #4")
    print("  1=Vansh 3=Hinglish        -> correct multiple words")
    print("  Enter corrected sentence  -> fallback full-sentence diff")
    print("  blank / Enter             -> accept output, learn nothing")
    print("  q                         -> quit")
    print("The sidecar only applies learned corrections when acoustic similarity passes threshold.\n")


def numbered_words(text: str) -> str:
    words = text_words(text)
    if not words:
        return "(no words)"
    return "  ".join(f"{idx + 1}:{word}" for idx, word in enumerate(words))


def correction_text_from_command(current_text: str, command: str) -> str:
    multi_pattern = re.compile(r"(\d+)\s*(?:=|:|->)\s*([^=:\-]+?)(?=\s+\d+\s*(?:=|:|->)|\s*$)")
    matches = list(multi_pattern.finditer(command.strip()))
    if not matches:
        return command

    updated = current_text
    edits = []
    for match in matches:
        word_index = int(match.group(1)) - 1
        replacement = match.group(2).strip()
        edits.append((word_index, replacement))

    for word_index, replacement in sorted(edits, reverse=True):
        updated = replace_word_span(updated, word_index, word_index + 1, replacement)
    return updated


def main() -> None:
    print("Loading Nemotron RNNT on CPU...")
    model = nemo_asr.models.ASRModel.restore_from("./nemotron_streaming.nemo", map_location="cpu")
    model.to("cpu")
    model.eval()
    model.change_decoding_strategy(make_decoding_cfg(), verbose=False)

    store = CorrectionStore(CORRECTION_ROOT)
    sidecar = PrototypeSidecar(store, threshold=0.82)
    print(f"Loaded {len(store.load_events())} correction example(s) from {CORRECTION_ROOT}")
    print_banner()

    recorder = MicRecorder()
    segment_idx = 0

    try:
        while True:
            segment_idx += 1
            print(f"Segment {segment_idx}: speak now...", flush=True)
            recorder.start()
            audio = recorder.read_segment(RECORD_SECS)
            recorder.stop()
            rms = float(np.sqrt(np.mean(audio**2)))
            if rms < SILENCE_RMS:
                print(f"silence skipped (RMS={rms:.4f})\n")
                continue

            start = time.time()
            raw_text, hyp = transcribe_with_hypothesis(model, audio)
            word_offsets = extract_word_offsets(hyp)
            sidecar_text, sidecar_note = sidecar.apply_with_audio(model, raw_text, audio, word_offsets)
            elapsed = time.time() - start

            print(f"\nRAW:     {raw_text}")
            print(f"SIDECAR: {sidecar_text}")
            print(f"WORDS:   {numbered_words(sidecar_text or raw_text)}")
            print(f"note:    {sidecar_note}")
            print(f"time:    {elapsed:.1f}s, RMS={rms:.4f}")

            corrected_command = input("Correction (example 4=Vansh, blank=accept, q=quit): ").strip()
            corrected = correction_text_from_command(sidecar_text or raw_text, corrected_command)
            if corrected.lower() in {"q", "quit", "exit"}:
                break
            if not corrected_command:
                print("accepted; no learning\n")
                continue

            spans = [span for span in find_correction_spans(sidecar_text, corrected) if span.correct]
            if not spans:
                print("Could not identify a clean correction span; nothing saved.\n")
                continue

            learned = []
            for span in spans:
                clip = crop_audio_for_span(audio, word_offsets, span)
                clip_embedding = encoder_embedding(model, clip)

                event_id = store.next_id()
                audio_path = store.save_audio(event_id, audio)
                clip_path = store.save_clip(event_id, clip)
                embedding_path = store.save_embedding(event_id, clip_embedding)
                event = CorrectionEvent(
                    id=event_id,
                    created_at=time.time(),
                    raw_text=sidecar_text,
                    corrected_text=corrected,
                    wrong_span=span.wrong,
                    correct_span=span.correct,
                    raw_word_start=span.raw_word_start,
                    raw_word_end=span.raw_word_end,
                    audio_path=audio_path,
                    clip_path=clip_path,
                    embedding_path=embedding_path,
                    notes="prototype-sidecar-example",
                )
                store.append_event(event)
                sidecar.add_event(event)
                learned.append(f"{span.wrong!r}->{span.correct!r}")

            print(f"learned: {', '.join(learned)}")
            print(f"saved:   {len(spans)} correction example(s)\n")

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        recorder.stop()


if __name__ == "__main__":
    main()
