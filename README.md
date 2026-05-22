# Utter Booster Correction Lab

This is a local testing app for personalized ASR corrections. The main Nemotron RNNT model stays unchanged. When you correct a word, the app saves that word's audio clip and uses it later as a sidecar verifier before applying the same correction again.

## Setup

Use Python 3.11.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio
pip install -r requirements.txt
```

On macOS, if `PyAudio` fails, install PortAudio first:

```bash
brew install portaudio
pip install PyAudio
```

## Download The Model

Run this once:

```bash
python load_model.py
```

It creates `nemotron_streaming.nemo`. The model is large, so it is not stored in Git.

## Run

```bash
python correction_lab.py
```

Speak after the prompt. The app prints the raw transcript, the sidecar-corrected transcript, and numbered words.
Recording pauses while you type corrections, then starts again for the next prompt.

## Correct Words

If one word is wrong, correct it by number:

```text
4=Vansh
```

If multiple words are wrong, correct them in one line:

```text
1=Vansh 3=Hinglish
```

Press Enter with no text if the output is already okay.

Corrections are saved under `correction_data/`. This folder is local user data and is ignored by Git, so one user's learned words do not affect another user.
