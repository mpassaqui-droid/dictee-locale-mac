# dictee-locale-mac

Fully offline dictation for macOS on Apple Silicon. Speech goes through a
Silero voice activity detector, then NVIDIA Parakeet TDT 0.6B v3 running on
Apple's MLX. French, English and Spanish were measured; the model detects the
language by itself. After a one-time model download, nothing leaves the Mac:
no account, no API key, no hosted fallback.

It is a small Python library plus a command line tool, extracted from the
dictation engine of a larger macOS assistant so it can be reused on its own.

## Requirements

- A Mac with Apple Silicon (M1 or later). MLX does not run on Intel Macs.
- A recent macOS. Measured on macOS 26.6.2; memory wiring needs macOS 15 or later.
- Python 3.11 or later.
- About 2.51 GB of disk for the models, and about 3.4 GB of free memory while dictating.

## Install

```sh
git clone https://github.com/mpassaqui-droid/dictee-locale-mac.git
cd dictee-locale-mac
python3 -m venv .venv
.venv/bin/pip install -e '.[mic]'      # drop [mic] if you only transcribe files
.venv/bin/dictee-locale setup          # downloads 2.51 GB once, verifies SHA-256
.venv/bin/dictee-locale status         # {"parakeet": true, "silero": true}
```

Models go to `~/Library/Application Support/dictee-locale/models`, or to
`$DICTEE_LOCALE_MODELS` / `--models DIR`. Every file comes from a pinned
Hugging Face revision and is checked for size and SHA-256 before use. The
Hugging Face cache is never read and no token is ever sent. An interrupted
download resumes where it stopped.

## Use

Transcribe a file. Anything Core Audio can read (wav, m4a, mp3, aiff, caf) is
converted with the built-in `afconvert`, so ffmpeg is not needed:

```sh
dictee-locale transcribe meeting-note.m4a
dictee-locale transcribe note.wav --json --languages fr,en,es
```

Dictate from the microphone: press Enter to start, Enter to stop, Ctrl-C to
quit. The first time, macOS asks for microphone access for your terminal.

```sh
dictee-locale listen --languages fr,en
```

From Python:

```python
from dictee_locale import Engine

engine = Engine(languages=["fr", "en"])
engine.preload()                     # optional: load and warm up in the background
result = engine.transcribe("take.wav")   # PCM16 mono 16 kHz WAV
print(result.text, result.timings_ms)
```

### Behaviour worth knowing

- **Silence is not an error.** If the VAD finds no speech, the result is an
  empty string and Parakeet is not run. If speech is found but no text comes
  out, or anything fails, a `DictationError` is raised. Its message never
  contains paths, dependency details or audio content.
- **Bounded.** Takes are limited to 300 s. Parakeet attends to 30 s chunks
  with a 2 s overlap. At most two requests are admitted; only one runs in MLX.
  A native MLX call cannot be interrupted midway.
- **Language guard.** Parakeet v3 picks the language itself and cannot be
  forced; an English sentence can come out in Cyrillic letters. With
  `languages=[...]`, a transcript in a script none of them uses is returned
  with `script_expected = False` (the CLI prints a warning).
- **Memory wiring.** Before loading, 3072 MB are wired with
  `mx.set_wired_limit` so the model is not swapped out under memory pressure.
  `DICTEE_LOCALE_WIRED_MB=0` disables it. A refusal never blocks dictation.
- **MLX compile disabled.** MLX 0.32.1 could crash natively when a dictation
  thread exited; compilation is disabled before loading. `tests/test_native.py`
  covers this with the real models.

### Quechua and Aymara (optional)

Parakeet v3 does not cover Andean languages. An optional second engine runs
Meta Omnilingual ASR CTC 300M v2 (Apache-2.0, ONNX through `sherpa-onnx`, CPU):

```sh
.venv/bin/pip install -e '.[andean]'
.venv/bin/dictee-locale setup --andean      # 1.30 GB more, verified SHA-256
dictee-locale transcribe rimay.m4a --language quz
```

`--language` takes one of the 38 Quechua codes in Meta's list (`quz`, `quy`,
`qxp`, `qug`...) or Aymara `ayr`. The model does not use the code; it selects
the engine. Without `--language`, nothing changes and the extra package is not
imported. Measured on 12 December 2026: 18.1 % CER (61.4 % WER) on Ecuadorian
Kichwa, 9.6 % CER on short Southern Quechua phrases, 1.87 GB of memory. Usable
for drafts, not yet for comfortable dictation. Details in
[`benchmark/andean/`](benchmark/andean/README.md) and
[`docs/etat-de-l-art.md`](docs/etat-de-l-art.md).

## Measured results (24 September 2026)

These figures come from the validation run of 24 September 2026, on the
engine this project was extracted from. They are quoted as recorded.

Hardware: Apple M4, 24 GiB, macOS 26.6.2. Public corpus Google FLEURS: 10
French clips, 10 English, 10 Latin American Spanish, 3 language
concatenations, 2 silences and 1 noise clip. No personal recording.

| Check | Result |
| --- | --- |
| Transcriptions completed | 36/36, no engine error |
| Speech, word edit distance after normalisation | 35/753 (4.65 %) |
| Silence and noise with no text | 3/3 |
| Latency VAD + ASR, 30 takes with speech | median 0.773 s; p95 4.555 s |
| Long French take, 42.88 s | 2/109 words changed; 4.199 s |
| Peak MLX memory, long take included | 3.39 GB |
| Socket connections and forbidden HF calls observed | 0 |

Known limits from the same run:

- The 3 language concatenations remain imperfect: 44/136 word edits. Whole
  passages can disappear. Do not rely on switching language mid-take.
- First load plus first transcription: 13.899 s. `preload()` moves this cost
  to start-up, it does not remove it.
- Public clips do not replace testing with your own microphone and room noise.

The protocol, per-clip outputs and a script to rebuild the inputs from FLEURS
are in [`benchmark/`](benchmark/README.md).

## Tests

```sh
.venv/bin/python -m unittest discover -s tests -t . -v
```

The unit tests need no models, network or microphone. `tests/test_native.py`
runs only when the models are installed: it feeds synthetic speech from macOS
`say` through the real VAD and Parakeet with Python sockets disabled.

## Licence

Code: Apache-2.0 (see [LICENSE](LICENSE)). The model weights are not part of
this repository; they keep their own licences: Parakeet TDT 0.6B v3 is
CC BY 4.0 (NVIDIA), Silero VAD is MIT (Silero Team). Attribution and details
are in [NOTICE](NOTICE).
