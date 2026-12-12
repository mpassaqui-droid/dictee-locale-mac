# Andean benchmark (12 December 2026)

A feasibility check, not a full evaluation: can Quechua be dictated offline
on a Mac at all? It compares the optional Andean engine (Meta Omnilingual ASR
CTC 300M v2, ONNX, through `sherpa-onnx` on the CPU) with the default engine
(Parakeet TDT 0.6B v3 on MLX) on the same openly licensed clips, through the
production path: Silero VAD, then the recogniser.

```sh
.venv/bin/pip install -e '.[andean]' pyarrow
.venv/bin/dictee-locale setup --andean
python benchmark/prepare.py benchmark/cache           # the FLEURS inputs, for the Spanish control
python benchmark/andean/prepare.py benchmark/cache/andean
python benchmark/andean/run.py benchmark/cache/andean omnilingual
python benchmark/andean/run.py benchmark/cache/andean parakeet
python benchmark/andean/score.py benchmark/cache/andean
```

Audio, references and transcripts stay in `benchmark/cache/` (ignored by git).
`evidence/manifest.json` lists every clip with its licence and SHA-256, and
`evidence/summary.json` holds the scores; neither contains any text.

## Inputs

Selection rules were fixed before any inference (see `prepare.py`).

| Set | Source | Licence | Clips | Audio | Words |
| --- | --- | --- | --- | --- | --- |
| `qug` Chimborazo Highland Quichua, Ecuador | [Omnilingual ASR corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus), `test` split, spontaneous speech, 5 speakers | CC-BY-4.0 | 10 | 851 s | 938 |
| `que` Southern Quechua, Peru | [Lingua Libre](https://commons.wikimedia.org/wiki/Category:Lingua_Libre_pronunciation-que) on Wikimedia Commons, read phrases of 4 words or more, at most 2 per speaker | CC BY 4.0, CC BY-SA 4.0 | 10 | 28 s | 44 |
| `es` Latin American Spanish, control | FLEURS, first 5 clips of the main benchmark | CC-BY-4.0 | 5 | 63 s | 131 |

## Results

Apple M4, 24 GiB, macOS 26. sherpa-onnx 2.0.4, 4 CPU threads, fp32 model.
WER and CER after NFC, lower case and punctuation removal, accents kept.
Latency is per clip, VAD included, after one warm-up.

| Engine | Set | WER | CER | Median | p95 | RTF |
| --- | --- | --- | --- | --- | --- | --- |
| Omnilingual CTC 300M v2 | `qug` | 61.4 % | 18.1 % | 9.24 s | 13.36 s | 0.113 |
| Omnilingual CTC 300M v2 | `que` | 59.1 % | 9.6 % | 0.24 s | 0.42 s | 0.089 |
| Omnilingual CTC 300M v2 | `es` | 6.1 % | 1.0 % | 0.94 s | 2.13 s | 0.092 |
| Parakeet TDT 0.6B v3 | `qug` | 96.5 % | 68.9 % | 4.80 s | 6.23 s | 0.050 |
| Parakeet TDT 0.6B v3 | `que` | 104.5 % | 36.5 % | 0.15 s | 0.22 s | 0.057 |
| Parakeet TDT 0.6B v3 | `es` | 3.1 % | 0.5 % | 0.33 s | 0.75 s | 0.032 |

Memory (process resident set): Omnilingual 1.87 GB after load, 2.68 GB peak;
Parakeet 2.49 GB after load, 2.55 GB peak. Load time after the warm cache:
2.8 s and 3.1 s. A cold one-shot `dictee-locale transcribe --language quz`
took 6.2 s to load. Parakeet returned no text at all for 1 of the 10 `qug`
clips. No engine error otherwise, 25/25 clips each.

## How to read this

- **It works offline on a Mac, and it is much better than nothing.** CER drops
  from 68.9 % to 18.1 % on Kichwa and from 36.5 % to 9.6 % on Southern Quechua.
- **It is not yet good dictation.** Around 60 % of words differ. Many errors
  are spelling and word boundaries in an agglutinative language
  (`shutimikan` against `shutimi kan`, `Guamote` against `wamuti`), which is
  why CER is the more honest figure, but a user would still correct most lines.
- **Spanish stays on Parakeet.** The Andean engine is only used when a Quechua
  or Aymara code is given; on Spanish it is worse (6.1 % against 3.1 % WER).
- **Optimistic in one place.** The `qug` clips come from Meta's own corpus.
  They are its held-out test split, but the same recording campaign as the
  training data.
- **Small.** 44 words of read Southern Quechua are a smoke test. No Aymara
  and no Puno (`qxp`) clip was measured. For `qxp`, the
  [QuechuaBase README](https://github.com/QuechuaBase/asr-puno-quechua)
  reports, on its scripted test set, 43.3 % WER / 8.1 % CER for
  omniASR CTC 300M zero-shot, 22.4 % / 4.0 % for omniASR LLM 300M zero-shot,
  and 11.6 % / 2.5 % for an XLS-R 300M model fine-tuned on Puno Quechua
  (Apache-2.0 checkpoint). Fine-tuning per variety, not a bigger model, is
  where most of the gain is.
- **Slow on long takes.** 9 s for an 85 s take on CPU. Fine for files, too slow
  for push-to-talk of long takes; short takes stay under half a second.
