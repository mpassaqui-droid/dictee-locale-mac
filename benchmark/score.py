#!/usr/bin/env python3
"""Reproducible word error scores for the benchmark JSONL files.

    python benchmark/score.py DIR   # DIR holds fixtures.json and results-*.jsonl

NFC, lower case, punctuation as separators, accents kept, no number rewriting.
"""
import json
import math
import re
import statistics
import sys
import unicodedata
from pathlib import Path


def words(text):
    text = unicodedata.normalize("NFC", text).lower()
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        new = [i]
        for j, other in enumerate(hypothesis, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (token != other)))
        row = new
    return row[-1]


def main():
    assert distance(["un", "deux"], ["un", "trois", "quatre"]) == 2
    assert distance([], ["un"]) == 1
    assert words("L’accident, été! 24.") == ["l", "accident", "été", "24"]
    root = Path(sys.argv[1])
    fixtures = {x["id"]: x for x in json.loads((root / "fixtures.json").read_text())}
    report = {}
    for engine in ["nemotron", "qwen", "whisper", "parakeet"]:
        path = root / f"results-{engine}.jsonl"
        if not path.exists():
            continue
        events = [json.loads(s) for s in path.read_text().splitlines()]
        rows = [x for x in events if x["event"] == "result"]
        assert len({x["id"] for x in rows}) == len(rows)
        scores = {}
        for lang in ["fr_fr", "en_us", "es_419", "mixed"]:
            selected = [x for x in rows if x["lang"] == lang]
            edits = sum(distance(words(fixtures[x["id"]]["reference"]), words(x["text"])) for x in selected)
            count = sum(len(words(fixtures[x["id"]]["reference"])) for x in selected)
            scores[lang] = {"clips": len(selected), "errors": edits, "words": count,
                            "wer_pct": round(100 * edits / count, 2) if count else None}
        speech = [x for x in rows if fixtures[x["id"]]["kind"] == "fleurs"]
        latencies = sorted(x["seconds"] for x in speech)
        if not latencies:
            continue
        report[engine] = {
            "complete": len(rows) == len(fixtures), "clips": len(rows), "scores": scores,
            "load_seconds": next(x["seconds"] for x in events if x["event"] == "loaded"),
            "warmup_seconds": next(x["seconds"] for x in events if x["event"] == "warmup"),
            "speech_median_seconds": statistics.median(latencies),
            "speech_p95_seconds": latencies[math.ceil(len(latencies) * 0.95) - 1],
            "speech_rtf": sum(latencies) / sum(fixtures[x["id"]]["duration"] for x in speech),
            "mlx_peak_bytes": max((x.get("mlx_peak_bytes", 0) for x in rows), default=0) or None,
            "no_speech_outputs": [{"id": x["id"], "text": x["text"]} for x in rows if x["lang"] == "none"],
            "token_limits": sum(x.get("token_limit_reached", False) for x in rows),
        }
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (root / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
