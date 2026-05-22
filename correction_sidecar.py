from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 16000
ENCODER_FRAME_SEC = 0.08


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


def text_words(text: str) -> list[str]:
    return normalize_text(text).split()


def phrase_in_text(text: str, phrase: str) -> bool:
    phrase_norm = normalize_text(phrase)
    if not phrase_norm:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase_norm)}(?![a-z0-9])", normalize_text(text)) is not None


def replace_phrase(text: str, phrase: str, replacement: str) -> str:
    phrase_words = text_words(phrase)
    if not phrase_words:
        return text
    pattern = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(word) for word in phrase_words)
    pattern += r"(?![A-Za-z0-9])"
    return re.sub(pattern, replacement, text, count=1, flags=re.IGNORECASE)


def replace_word_span(text: str, start_word: int, end_word: int, replacement: str) -> str:
    matches = list(re.finditer(r"[A-Za-z0-9']+", text))
    if start_word < 0 or end_word <= start_word or start_word >= len(matches):
        return text
    end_word = min(end_word, len(matches))
    start_char = matches[start_word].start()
    end_char = matches[end_word - 1].end()
    return text[:start_char] + replacement + text[end_char:]


@dataclass
class CorrectionSpan:
    wrong: str
    correct: str
    raw_word_start: int
    raw_word_end: int


@dataclass
class CorrectionEvent:
    id: str
    created_at: float
    raw_text: str
    corrected_text: str
    wrong_span: str
    correct_span: str
    raw_word_start: int
    raw_word_end: int
    audio_path: str
    clip_path: str | None
    embedding_path: str
    notes: str = ""


@dataclass
class NegativeEvent:
    id: str
    created_at: float
    raw_text: str
    wrong_span: str
    correct_span: str
    audio_path: str | None
    embedding_path: str
    notes: str = ""


class CorrectionStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.audio_dir = self.root / "audio"
        self.clip_dir = self.root / "clips"
        self.embedding_dir = self.root / "embeddings"
        self.negative_embedding_dir = self.root / "negative_embeddings"
        self.events_path = self.root / "corrections.jsonl"
        self.negative_events_path = self.root / "negatives.jsonl"
        for path in [self.root, self.audio_dir, self.clip_dir, self.embedding_dir, self.negative_embedding_dir]:
            path.mkdir(parents=True, exist_ok=True)

    def next_id(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]

    def save_audio(self, event_id: str, audio: np.ndarray, suffix: str = "full") -> str:
        path = self.audio_dir / f"{event_id}_{suffix}.wav"
        sf.write(path, audio, SAMPLE_RATE)
        return str(path)

    def save_clip(self, event_id: str, audio: np.ndarray) -> str:
        path = self.clip_dir / f"{event_id}_clip.wav"
        sf.write(path, audio, SAMPLE_RATE)
        return str(path)

    def save_embedding(self, event_id: str, embedding: np.ndarray) -> str:
        path = self.embedding_dir / f"{event_id}.npy"
        np.save(path, embedding.astype(np.float32))
        return str(path)

    def save_negative_embedding(self, event_id: str, embedding: np.ndarray) -> str:
        path = self.negative_embedding_dir / f"{event_id}.npy"
        np.save(path, embedding.astype(np.float32))
        return str(path)

    def append_event(self, event: CorrectionEvent) -> None:
        with self.events_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

    def append_negative(self, event: NegativeEvent) -> None:
        with self.negative_events_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

    def load_events(self) -> list[CorrectionEvent]:
        if not self.events_path.exists():
            return []
        events = []
        with self.events_path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    events.append(CorrectionEvent(**json.loads(line)))
        return events

    def load_negatives(self) -> list[NegativeEvent]:
        if not self.negative_events_path.exists():
            return []
        events = []
        with self.negative_events_path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    events.append(NegativeEvent(**json.loads(line)))
        return events


def find_first_correction_span(raw_text: str, corrected_text: str) -> CorrectionSpan | None:
    spans = find_correction_spans(raw_text, corrected_text)
    return spans[0] if spans else None


def find_correction_spans(raw_text: str, corrected_text: str) -> list[CorrectionSpan]:
    raw_words = text_words(raw_text)
    corrected_words = text_words(corrected_text)
    matcher = SequenceMatcher(a=raw_words, b=corrected_words, autojunk=False)
    spans = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        wrong = " ".join(raw_words[i1:i2]).strip()
        correct = " ".join(corrected_words[j1:j2]).strip()
        if correct:
            spans.append(CorrectionSpan(wrong=wrong, correct=correct, raw_word_start=i1, raw_word_end=i2))
    return spans


def find_phrase_word_span(text: str, phrase: str) -> CorrectionSpan | None:
    spans = find_all_phrase_word_spans(text, phrase)
    return spans[0] if spans else None


def find_all_phrase_word_spans(text: str, phrase: str) -> list[CorrectionSpan]:
    words = text_words(text)
    phrase_words = text_words(phrase)
    if not words or not phrase_words or len(phrase_words) > len(words):
        return []
    spans = []
    for start in range(0, len(words) - len(phrase_words) + 1):
        end = start + len(phrase_words)
        if words[start:end] == phrase_words:
            spans.append(
                CorrectionSpan(
                    wrong=" ".join(phrase_words),
                    correct="",
                    raw_word_start=start,
                    raw_word_end=end,
                )
            )
    return spans


def extract_word_offsets(hypothesis: Any) -> list[dict[str, Any]]:
    timestamp = getattr(hypothesis, "timestamp", None)
    if not isinstance(timestamp, dict):
        return []
    words = timestamp.get("word") or []
    return words if isinstance(words, list) else []


def crop_audio_for_span(
    audio: np.ndarray,
    word_offsets: list[dict[str, Any]],
    span: CorrectionSpan,
    margin_sec: float = 0.25,
) -> np.ndarray:
    if not word_offsets or span.raw_word_start >= len(word_offsets):
        return audio

    start_idx = max(0, span.raw_word_start)
    end_idx = min(len(word_offsets), max(span.raw_word_end, span.raw_word_start + 1)) - 1
    start_offset = float(word_offsets[start_idx].get("start_offset", 0.0))
    end_offset = float(word_offsets[end_idx].get("end_offset", start_offset + 1.0))

    start_sec = max(0.0, start_offset * ENCODER_FRAME_SEC - margin_sec)
    end_sec = min(len(audio) / SAMPLE_RATE, end_offset * ENCODER_FRAME_SEC + margin_sec)
    start_sample = max(0, int(start_sec * SAMPLE_RATE))
    end_sample = min(len(audio), int(end_sec * SAMPLE_RATE))
    if end_sample <= start_sample:
        return audio
    return audio[start_sample:end_sample]


@torch.inference_mode()
def encoder_embedding(model, audio: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    signal = torch.tensor(audio, dtype=torch.float32, device=device).unsqueeze(0)
    length = torch.tensor([audio.shape[0]], dtype=torch.long, device=device)
    encoded, encoded_len = model.forward(input_signal=signal, input_signal_length=length)
    encoded = encoded.detach()
    encoded_len_int = int(encoded_len[0].item())

    if encoded.ndim != 3:
        flat = encoded.reshape(-1).float()
        vector = flat / flat.norm().clamp_min(1e-8)
        return vector.cpu().numpy().astype(np.float32)

    if encoded.shape[2] >= encoded_len_int:
        frames = encoded[0, :, :encoded_len_int]
        vector = frames.mean(dim=1)
    else:
        frames = encoded[0, :encoded_len_int, :]
        vector = frames.mean(dim=0)

    vector = vector.float()
    vector = vector / vector.norm().clamp_min(1e-8)
    return vector.cpu().numpy().astype(np.float32)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float32)
    right = right.astype(np.float32)
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(left, right) / denom)


class PrototypeSidecar:
    def __init__(self, store: CorrectionStore, threshold: float = 0.82, margin: float = -1.0) -> None:
        self.store = store
        self.threshold = threshold
        self.margin = margin
        self.rules: dict[tuple[str, str], list[np.ndarray]] = {}
        self.negatives: dict[tuple[str, str], list[np.ndarray]] = {}
        self.reload()

    def reload(self) -> None:
        self.rules.clear()
        self.negatives.clear()
        for event in self.store.load_events():
            if not event.wrong_span or not event.correct_span:
                continue
            embedding_path = Path(event.embedding_path)
            if not embedding_path.exists():
                continue
            key = (normalize_text(event.wrong_span), normalize_text(event.correct_span))
            self.rules.setdefault(key, []).append(np.load(embedding_path))
        for event in self.store.load_negatives():
            if not event.wrong_span or not event.correct_span:
                continue
            embedding_path = Path(event.embedding_path)
            if not embedding_path.exists():
                continue
            key = (normalize_text(event.wrong_span), normalize_text(event.correct_span))
            self.negatives.setdefault(key, []).append(np.load(embedding_path))

    def add_event(self, event: CorrectionEvent) -> None:
        key = (normalize_text(event.wrong_span), normalize_text(event.correct_span))
        self.rules.setdefault(key, []).append(np.load(event.embedding_path))

    def add_negative(self, event: NegativeEvent) -> None:
        key = (normalize_text(event.wrong_span), normalize_text(event.correct_span))
        self.negatives.setdefault(key, []).append(np.load(event.embedding_path))

    def _score_key(self, key: tuple[str, str], embedding: np.ndarray) -> tuple[float, float, float]:
        positives = self.rules.get(key, [])
        negatives = self.negatives.get(key, [])
        positive_score = max((cosine(embedding, prototype) for prototype in positives), default=0.0)
        negative_score = max((cosine(embedding, prototype) for prototype in negatives), default=0.0)
        contrast = positive_score - negative_score
        return positive_score, negative_score, contrast

    def apply(self, raw_text: str, embedding: np.ndarray) -> tuple[str, str]:
        best: tuple[float, str, str] | None = None
        for (wrong, correct), prototypes in self.rules.items():
            if not wrong or not correct or not phrase_in_text(raw_text, wrong):
                continue
            score, negative_score, contrast = self._score_key((wrong, correct), embedding)
            if best is None or score > best[0]:
                best = (score, wrong, correct)

        if best is None:
            return raw_text, "no learned correction candidate"

        score, wrong, correct = best
        _, negative_score, contrast = self._score_key((wrong, correct), embedding)
        if score < self.threshold:
            return raw_text, f"candidate {wrong}->{correct} rejected, positive={score:.3f} < {self.threshold:.3f}"
        if self.margin >= 0 and negative_score > 0 and contrast < self.margin:
            return raw_text, (
                f"candidate {wrong}->{correct} rejected, positive={score:.3f}, "
                f"negative={negative_score:.3f}, margin={contrast:.3f} < {self.margin:.3f}"
            )

        corrected = replace_phrase(raw_text, wrong, correct)
        return corrected, f"applied {wrong}->{correct}, acoustic score={score:.3f}"

    def apply_with_audio(
        self,
        model,
        raw_text: str,
        audio: np.ndarray,
        word_offsets: list[dict[str, Any]],
    ) -> tuple[str, str]:
        best: tuple[float, float, float, str, str, CorrectionSpan] | None = None

        for (wrong, correct), prototypes in self.rules.items():
            if not wrong or not correct or not phrase_in_text(raw_text, wrong):
                continue
            for span in find_all_phrase_word_spans(raw_text, wrong):
                clip = crop_audio_for_span(audio, word_offsets, span)
                embedding = encoder_embedding(model, clip)
                positive_score, negative_score, contrast = self._score_key((wrong, correct), embedding)
                if best is None or positive_score > best[0]:
                    best = (positive_score, negative_score, contrast, wrong, correct, span)

        if best is None:
            return raw_text, "no learned correction candidate"

        score, negative_score, contrast, wrong, correct, span = best
        if score < self.threshold:
            return raw_text, f"candidate {wrong}->{correct} rejected, positive={score:.3f} < {self.threshold:.3f}"
        if self.margin >= 0 and negative_score > 0 and contrast < self.margin:
            return raw_text, (
                f"candidate {wrong}->{correct} rejected, positive={score:.3f}, "
                f"negative={negative_score:.3f}, margin={contrast:.3f} < {self.margin:.3f}"
            )

        corrected = replace_word_span(raw_text, span.raw_word_start, span.raw_word_end, correct)
        position = span.raw_word_start + 1
        return corrected, f"applied {wrong}->{correct} at word #{position}, positive={score:.3f}"

    def learn_negatives_from_accept(
        self,
        model,
        raw_text: str,
        audio: np.ndarray,
        word_offsets: list[dict[str, Any]],
    ) -> int:
        saved = 0
        for wrong, correct in list(self.rules.keys()):
            if not wrong or not correct or not phrase_in_text(raw_text, wrong):
                continue
            for span in find_all_phrase_word_spans(raw_text, wrong):
                clip = crop_audio_for_span(audio, word_offsets, span)
                embedding = encoder_embedding(model, clip)
                event_id = self.store.next_id()
                embedding_path = self.store.save_negative_embedding(event_id, embedding)
                event = NegativeEvent(
                    id=event_id,
                    created_at=time.time(),
                    raw_text=raw_text,
                    wrong_span=wrong,
                    correct_span=correct,
                    audio_path=None,
                    embedding_path=embedding_path,
                    notes="accepted-as-not-correction",
                )
                self.store.append_negative(event)
                self.add_negative(event)
                saved += 1
        return saved
