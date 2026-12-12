#!/usr/bin/env python3
"""WER and CER for the Andean benchmark, per engine and language.

    python benchmark/andean/score.py CACHE_DIR

Same normalisation as benchmark/score.py (NFC, lower case, punctuation as
separators, accents kept). CER is on the normalised words joined by one space.
Writes summary.json into the cache and a copy without any text into
benchmark/andean/evidence/.
"""
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import distance, words  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    root = Path(sys.argv[1])
    fixtures = {x["id"]: x for x in json.loads((root / "fixtures.json").read_text())}
    report = {}
    for engine in ["omnilingual", "parakeet"]:
        path = root / f"results-{engine}.jsonl"
        if not path.exists():
            continue
        events = [json.loads(s) for s in path.read_text().splitlines()]
        rows = [x for x in events if x["event"] == "result"]
        loaded = next(x for x in events if x["event"] == "loaded")
        langs = {}
        for lang in ["qug", "que", "es"]:
            sel = [x for x in rows if x["lang"] == lang]
            if not sel:
                continue
            we = wn = ce = cn = 0
            for x in sel:
                ref, hyp = words(fixtures[x["id"]]["reference"]), words(x["text"])
                we += distance(ref, hyp)
                wn += len(ref)
                ce += distance(list(" ".join(ref)), list(" ".join(hyp)))
                cn += len(" ".join(ref))
            lat = sorted(x["seconds"] for x in sel)
            audio = sum(fixtures[x["id"]]["duration"] for x in sel)
            langs[lang] = {
                "clips": len(sel), "audio_seconds": round(audio, 1), "words": wn,
                "wer_pct": round(100 * we / wn, 1), "cer_pct": round(100 * ce / cn, 1),
                "latency_median_s": round(statistics.median(lat), 3),
                "latency_p95_s": round(lat[math.ceil(len(lat) * 0.95) - 1], 3),
                "rtf": round(sum(lat) / audio, 3),
                "errors": sum(bool(x.get("error")) for x in sel),
            }
        report[engine] = {
            "clips": len(rows), "load_seconds": round(loaded["seconds"], 2),
            "rss_after_load_mb": round(loaded["rss_after_load_bytes"] / 2**20),
            "peak_rss_mb": round(max(x["process_peak_rss_bytes"] for x in rows) / 2**20),
            "by_language": langs,
        }
    text = json.dumps(report, indent=2) + "\n"
    (root / "summary.json").write_text(text)
    (HERE / "evidence").mkdir(exist_ok=True)
    (HERE / "evidence" / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
