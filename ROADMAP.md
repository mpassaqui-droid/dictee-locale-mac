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

## 2. More languages, Quechua to evaluate (150 h)

| Task | Hours |
| --- | --- |
| Extend the benchmark to the other European languages Parakeet v3 supports (FLEURS, same protocol) | 24 |
| Build a public Quechua test set from openly licensed recordings, with native-speaker review | 40 |
| Evaluate Quechua on Parakeet v3 and on open multilingual alternatives (Whisper family, MMS) | 30 |
| If one is usable: integrate it as a second engine with pinned weights and the same offline guarantees | 40 |
| Publish results, including negative ones | 16 |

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
| 2. Languages, Quechua | 150 |
| 3. Audit | 60 |
| 4. Reproducible package | 50 |
| **Total** | **340** |
