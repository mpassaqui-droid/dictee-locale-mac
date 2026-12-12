# State of the art: offline dictation on the Mac, and Andean languages

Checked on 12 December 2026 from the official pages linked below. Where a page
did not say something, this document says "not stated" rather than guessing.

## Offline dictation apps for the Mac

| Project | Licence | Engines | Quechua or Aymara |
| --- | --- | --- | --- |
| [Handy](https://github.com/cjpais/Handy) | MIT | Whisper, Parakeet v3, other GGUF models via transcribe.cpp; custom Whisper GGML / GGUF files are auto-discovered | Not supported, no Omnilingual or MMS path |
| [MacParakeet](https://github.com/moona3k/macparakeet) | GPL-3.0 | Parakeet v3 (default), v2, Nemotron, Cohere Transcribe, WhisperKit; Apple Silicon only | Not supported |
| [VoiceInk](https://github.com/Beingpax/VoiceInk) | GPL-3.0 (paid binaries) | whisper.cpp, Parakeet via FluidAudio, transcribe.cpp GGUF, SenseVoice; also optional cloud engines | Not supported |
| this project | Apache-2.0 | Parakeet v3 on MLX; optional Omnilingual CTC 300M v2 (ONNX) with `--language` | Yes, measured below |

These apps are good and actively maintained (releases in October to December
2026). For French, English, Spanish and the other European languages that
Parakeet v3 covers, this project adds no new capability; its value there is a
small, auditable engine with pinned, hash-checked models and published
measurements.

None of the three ships a Quechua or Aymara model, and none documents a way to
load Omnilingual ASR or MMS. Whisper, which they all use, has no Quechua or
Aymara in its published language list. A web search for an offline Quechua
dictation app or keyboard found none (general on-device dictation apps list
90+ languages without Quechua).

## Models that cover Andean languages

**Meta Omnilingual ASR** ([GitHub](https://github.com/facebookresearch/omnilingual-asr),
[blog](https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition/),
[paper](https://arxiv.org/abs/2511.09690)). Code and weights Apache-2.0.
CTC models of 300M, 1B, 3B and 7B parameters and LLM-decoder models of the
same sizes, in v1 and v2. 38 Quechua codes (`quz`, `quy`, `qxp`, `qug`... all
`_Latn`) and Aymara `ayr_Latn` are in its language list. Audio must be under
40 s per call except for the "Unlimited" LLM variants. The reference
implementation uses fairseq2 and quotes VRAM on an A100 (about 2 GiB for CTC
300M); it does not target the Mac. An ONNX export by the
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) project
([model](https://huggingface.co/csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05),
Apache-2.0) runs on the Mac CPU; that is what this project uses. Third-party
MLX ports exist on Hugging Face (account `aufklarer`); they were not reviewed.

**Meta MMS** ([fairseq](https://github.com/facebookresearch/fairseq/tree/main/examples/mms),
[mms-1b-all](https://huggingface.co/facebook/mms-1b-all)). Adapters for `quy`,
`quz`, `ayr` and about 20 other Quechua codes, but no `qxp`. Code and weights
are **CC-BY-NC 4.0**, so they cannot ship in an Apache-2.0 tool that anyone may
use commercially. The fairseq repository was archived in March 2026.

**Puno Quechua, QuechuaBase** ([paper, arXiv 2605.28253](https://arxiv.org/abs/2605.28253),
[code](https://github.com/QuechuaBase/asr-puno-quechua),
[models](https://huggingface.co/QuechuaBase)). About 66 h of Puno Quechua
(`qxp`) in Common Voice (scripted and spontaneous), data CC0-1.0. Download goes
through a [Mozilla Data Collective](https://mozilladatacollective.com) account
whose agreement forbids redistribution. Released XLS-R 300M checkpoints
fine-tuned on `qxp` (fairseq `.pt`, Apache-2.0). Reported on the scripted test
set: 11.6 % WER / 2.5 % CER fine-tuned, against 22.4 % / 4.0 % for omniASR LLM
300M and 43.3 % / 8.1 % for omniASR CTC 300M, both zero-shot. No ONNX, MLX or
Core ML build, and no on-device application.

**Other work.** [Huqariq](https://arxiv.org/abs/2207.05498), a 220 h corpus of
native languages of Peru including Quechua and Aymara (licence to verify).
[arXiv 2404.08368](https://arxiv.org/abs/2404.08368v2) fine-tunes models for
Quechua, Guarani, Bribri and others; no Aymara.

## What we measured on a Mac

Apple M4, CPU only, Omnilingual CTC 300M v2 through this project's production
path ([details](../benchmark/andean/README.md)):

| Set | WER | CER | RTF |
| --- | --- | --- | --- |
| Chimborazo Kichwa `qug`, 10 clips, 851 s | 61.4 % | 18.1 % | 0.113 |
| Southern Quechua `que`, 10 short read phrases | 59.1 % | 9.6 % | 0.089 |
| Parakeet v3 on the same `qug` clips | 96.5 % | 68.9 % | 0.050 |

1.87 GB resident after load. It runs fully offline, it is far better than the
default engine, and it is not yet good enough for comfortable dictation.

## What is actually missing

The models exist. What is missing is engineering and evaluation, not research:

1. **No Mac dictation tool speaks Quechua or Aymara.** The models that do
   are research releases for a GPU (Omnilingual, QuechuaBase) or carry a
   non-commercial licence (MMS).
2. **The best open models are not packaged for a laptop.** The fine-tuned
   Puno Quechua checkpoint that reaches 11.6 % WER is a fairseq file; nobody
   publishes it as a pinned ONNX, MLX or Core ML model with a dictation path.
3. **No open benchmark per variety on consumer hardware.** Published figures
   are per paper, on a GPU, for one variety at a time. Nothing compares Collao,
   Chanka, Kichwa and Aymara with the same protocol, latency and memory on a
   Mac, rebuilt by a script from openly licensed audio.
4. **Orthography is unsettled in the metrics.** WER around 60 % with CER
   around 10 to 18 % shows that spelling and word segmentation dominate the
   errors. A normalisation agreed with native speakers is needed before WER
   means anything.
5. **Aymara is the thinnest.** It is in Omnilingual's list, but we found no
   open fine-tuned Aymara model and measured no Aymara clip.

If a reader knows of an offline Quechua or Aymara dictation tool we missed,
this document should be corrected.
