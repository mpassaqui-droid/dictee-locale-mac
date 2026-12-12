# Roadmap

> **DRAFT.** Working estimate for a grant application (NLnet). Hours are
> estimates, not commitments, and nothing here is done yet.

Goal: turn this extracted engine into a piece of local-first infrastructure
that anyone can install, audit and rebuild without trusting a hosted service.

## 1. Standalone installable package (80 h)

| Task | Hours |
| --- | --- |
| Publish to PyPI with pinned, hash-locked dependencies (`pip install dictee-locale-mac`) | 12 |
| Homebrew formula and a signed, notarised command line binary | 20 |
| Push-to-talk global shortcut and text insertion into the focused app (Accessibility API), opt-in | 32 |
| First-run model download with progress, resume and offline status in the CLI | 8 |
| Documentation site: install, privacy model, troubleshooting | 8 |

## 2. Andean languages: offline Quechua and Aymara dictation (230 h)

Starting point, measured on 2026-12-12 (Apple M4, 24 GiB, CPU only, see
[`benchmark/andean/`](benchmark/andean/README.md)). Parakeet v3 does not cover
Quechua: on the same clips it scores 96.5 % WER / 68.9 % CER. The optional
engine added here, Meta Omnilingual ASR CTC 300M v2 (ONNX, `--language quz`):

| Set | Clips | Audio | WER | CER | Median latency | RTF |
| --- | --- | --- | --- | --- | --- | --- |
| Chimborazo Quichua `qug` (Meta corpus, test split) | 10 | 851 s | 61.4 % | 18.1 % | 9.24 s per ~85 s take | 0.113 |
| Southern Quechua `que` (Lingua Libre, read phrases) | 10 | 28 s | 59.1 % | 9.6 % | 0.24 s | 0.089 |
| Spanish `es` (FLEURS), control | 5 | 63 s | 6.1 % | 1.0 % | 0.94 s | 0.092 |

Memory: 1.87 GB resident after load, 2.68 GB peak. It runs, offline, but word
accuracy is far from usable dictation, the test sets are small, and no Aymara
or Puno (`qxp`) clip was measured yet. These are the tasks that close the gap.

| Task | Hours |
| --- | --- |
| Open benchmark per variety, rebuilt by script from openly licensed audio: Collao (`quz`, Puno `qxp` from the CC0 QuechuaBase / Common Voice release, downloaded by each user with a Mozilla Data Collective account since the agreement forbids redistribution), Chanka (`quy`), Ecuadorian Kichwa (`qug`) and Aymara (`ayr`); at least 30 min and 10 speakers each, no personal recording | 40 |
| Orthography normalisation agreed with native speakers (unified alphabet, 3 or 5 vowels, word segmentation of suffixes), CER as the primary metric and WER after normalisation | 24 |
| Native-speaker review of references and of a sample of outputs, per variety | 30 |
| Compare on the same benchmark: CTC 300M, 1B and 3B v2, LLM 300M v2 with language conditioning, int8 quantisation; accuracy, latency, memory on 16 and 8 GB Macs | 40 |
| Convert the QuechuaBase XLS-R 300M Puno Quechua checkpoint (Apache-2.0, 11.6 % WER reported against 43.3 % for the CTC 300M we ship) from fairseq to a pinned ONNX or MLX file and wire it as the `qxp` model; same path for any other variety with an open fine-tuned model | 20 |
| Move inference off the CPU (Core ML or MLX port, pinned and hash-checked) to bring an 85 s take from 9 s to about 1 s | 40 |
| Andean mode in push-to-talk: language picked once, Spanish kept on Parakeet, code-switching Quechua and Spanish measured | 20 |
| Publish per-variety results, negative ones included, and send fixes upstream (sherpa-onnx, model cards) | 16 |

## 3. Security and privacy audit (60 h)

| Task | Hours |
| --- | --- |
| Network isolation test at the OS level (not only Python sockets), native code and subprocesses included | 16 |
| Review of model loading: no hub resolution, no pickle, strict safetensors | 12 |
| Audio lifecycle: temporary files, memory, logs never containing text or audio | 12 |
| Fix findings from an external audit (e.g. NLnet partner organisations) | 20 |

## 4. Reproducible package (50 h)

| Task | Hours |
| --- | --- |
| Lock file with hashes for every Python dependency, CI check that it installs offline | 12 |
| Reproducible build of the release artefacts, verified on two machines | 20 |
| Signed release manifest: code, dependency hashes, model revisions and SHA-256 | 10 |
| Re-run the full benchmark in CI on Apple Silicon for every release | 8 |

## Total

| Work package | Hours |
| --- | --- |
| 1. Standalone package | 80 |
| 2. Andean languages | 230 |
| 3. Audit | 60 |
| 4. Reproducible package | 50 |
| **Total** | **420** |
