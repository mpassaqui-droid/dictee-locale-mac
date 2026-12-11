# Benchmark

Reproducible measurement of the production path (Silero VAD gate, then
Parakeet TDT 0.6B v3 on MLX) on public speech. No personal audio, no remote
service. No audio and no model weights are stored in this repository.

```sh
python benchmark/prepare.py benchmark/cache     # streams FLEURS, writes 36 WAV files
python benchmark/benchmark.py benchmark/cache   # refuses to overwrite earlier results
python benchmark/score.py benchmark/cache       # writes summary.json
python benchmark/score.py benchmark/evidence    # recompute the 2026-09-24 scores
```

`prepare.py` checks every source file against `audioSHA256` and every output
against the SHA-256 recorded on 2026-09-24 in `evidence/fixtures.json`, and
reports how many are byte-identical.

## Protocol (fixed before any inference, 2026-09-24)

Data:

- Google FLEURS, CC BY 4.0, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- The first 10 WAV members of each test archive `fr_fr`, `en_us`, `es_419`, in
  archive order. References joined from the TSV by file name. Nothing chosen
  after listening or after seeing results.
- 30 recordings, 312.74 s. One conversion from float32 to PCM16 mono 16 kHz.
- 3 concatenations of the first clips of two languages with a 0.5 s pause:
  FR+EN, ES+FR, EN+ES. These are language switches between two speakers, not
  natural code-switching within a sentence.
- 1 s and 5 s of silence, 5 s of Gaussian noise (standard deviation 0.003,
  seed 20260924).

Execution: model loaded once; one warm-up on the first French clip precedes
the 36 measured takes. Timings cover transcription of the whole file after
capture, not live streaming. Peak memory is the MLX allocator peak, not the
total physical memory of the Mac.

Score: aggregated word error per language, word edit distance divided by the
number of reference words. Unicode NFC, lower case, punctuation as
separators, accents kept. No phonetic fix and no number rewriting, so digits
versus words can be penalised. Concatenations and no-speech inputs are scored
separately.

Limits: only 10 read clips per language, not representative of every accent
or of spontaneous speech. No measurement of insertion into applications,
shortcuts or microphone permissions.

## Evidence

`evidence/` holds the inputs manifest (`fleurs-manifest.json`,
`fixtures.json`), the model revisions (`models.json`), and the raw outputs of
the 2026-09-24 comparison between four local engines run with the same 36
inputs: Parakeet TDT 0.6B v3 (chosen), Qwen3-ASR 1.7B 8-bit, Nemotron ASR 0.6B
8-bit and Whisper large-v3-turbo (whisper.cpp q5_0). That comparison ran the
models directly, without the VAD gate. Only Parakeet is wired in this project's
`benchmark.py`.
