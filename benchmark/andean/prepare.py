#!/usr/bin/env python3
"""Builds the Andean benchmark inputs from openly licensed public speech.

    python benchmark/andean/prepare.py benchmark/cache/andean --models DIR

Needs network once, `pyarrow` to read the parquet file, and the Silero VAD
installed by `dictee-locale setup`. Writes WAV files and fixtures.json into the
cache directory (ignored by git) and manifest.json, without any transcript
text or speaker name, into benchmark/andean/evidence/.

Selection rules, fixed on 2026-12-12 before any inference:

- qug: Meta Omnilingual ASR corpus (CC-BY-4.0), Chimborazo Highland Quichua
  (Ecuador), held-out `test` split, pinned revision. Speakers sorted by id, the
  first 2 rows of each in file order: 10 spontaneous recordings of 32 to 92 s.
  Reference: `raw_text` with <tags> removed.
- que: Lingua Libre recordings on Wikimedia Commons in the category
  "Lingua Libre pronunciation-que" (Southern Quechua, Peru), transcript taken
  from the file name, 4 words or more. Speakers sorted by name, the first 2
  files of each in category order. License read per file from Commons.
- es: the first 5 `es_419` FLEURS clips of the main benchmark (CC-BY-4.0),
  to check the Spanish path.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from dictee_locale.audio import plain_pcm_header  # noqa: E402

UA = "dictee-locale-benchmark/0.1 (https://github.com/mpassaqui-droid/dictee-locale-mac)"
QUG_REV = "8648ba8946377697b427ae952076e49fc0e5e44d"
QUG_URL = (f"https://huggingface.co/datasets/facebook/omnilingual-asr-corpus/resolve/{QUG_REV}"
           "/data/qug_Latn/test-00000-of-00001.parquet")
QUG_SHA256 = "14328770f05ad43713e8341fdb95b1e20f80730c5eb3f85dde969684a5c91a75"
LL_CATEGORY = "Category:Lingua_Libre_pronunciation-que"
LL_NAME = re.compile(r"^File:LL-Q\d+ \((\w+)\)-(.+?)-(.+)\.wav$")
PER_SPEAKER = 2


def get(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def commons(**params) -> dict:
    time.sleep(1)
    return json.loads(get("https://commons.wikimedia.org/w/api.php?"
                          + urllib.parse.urlencode({"format": "json", **params})))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_wav(src: Path, dst: Path) -> float:
    subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(src), str(dst)],
                   check=True, capture_output=True)
    plain_pcm_header(dst)
    with wave.open(str(dst)) as w:
        return w.getnframes() / w.getframerate()


def clean(text: str) -> str:
    text = re.sub(r"<[^>]*>", " ", text.replace("\xa0", " "))
    return re.sub(r"\s+", " ", text).strip()


def qug(root: Path) -> list[dict]:
    import pyarrow.parquet as pq
    src = root / "src" / "qug_test.parquet"
    src.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        src.write_bytes(get(QUG_URL))
    assert sha256(src) == QUG_SHA256, "qug parquet changed"
    rows = pq.read_table(src).to_pylist()
    out = []
    for spk in sorted({r["speaker_id"] for r in rows}):
        for r in [r for r in rows if r["speaker_id"] == spk][:PER_SPEAKER]:
            cid = f"qug-{r['speaker_id']}-{r['prompt_id']}-{r['segment_id']}"
            flac = root / "src" / f"{cid}.flac"
            flac.write_bytes(r["audio"]["bytes"])
            wav = root / "wav" / f"{cid}.wav"
            wav.parent.mkdir(exist_ok=True)
            dur = to_wav(flac, wav)
            out.append(dict(id=cid, lang="qug", source="omnilingual-asr-corpus", license="CC-BY-4.0",
                            path=f"wav/{cid}.wav", duration=dur, reference=clean(r["raw_text"]),
                            source_sha256=hashlib.sha256(r["audio"]["bytes"]).hexdigest()))
    return out


def lingua_libre(root: Path) -> list[dict]:
    titles, cont = [], {}
    while True:
        r = commons(action="query", list="categorymembers", cmtitle=LL_CATEGORY, cmlimit="500",
                    cmtype="file", **cont)
        titles += [(m["title"], m["pageid"]) for m in r["query"]["categorymembers"]]
        if "continue" not in r:
            break
        cont = r["continue"]
    by_speaker: dict[str, list] = {}
    for title, pageid in titles:
        m = LL_NAME.match(title)
        if m and m.group(1) == "que" and len(m.group(3).split()) >= 4:
            by_speaker.setdefault(m.group(2), []).append((title, pageid, m.group(3)))
    chosen = [x for spk in sorted(by_speaker) for x in by_speaker[spk][:PER_SPEAKER]]
    info = commons(action="query", prop="imageinfo", iiprop="url|sha1|extmetadata",
                   iiextmetadatafilter="LicenseShortName", titles="|".join(t for t, _, _ in chosen))
    pages = {p["title"]: p for p in info["query"]["pages"].values()}
    out = []
    for title, pageid, text in chosen:
        ii = pages[title]["imageinfo"][0]
        src = root / "src" / f"ll-{pageid}.wav"
        if not src.exists():
            time.sleep(1)
            src.write_bytes(get(ii["url"]))
        assert hashlib.sha1(src.read_bytes()).hexdigest() == ii["sha1"], title
        wav = root / "wav" / f"ll-{pageid}.wav"
        wav.parent.mkdir(exist_ok=True)
        dur = to_wav(src, wav)
        out.append(dict(id=f"ll-{pageid}", lang="que", source="lingua-libre",
                        license=ii["extmetadata"]["LicenseShortName"]["value"],
                        url=f"https://commons.wikimedia.org/?curid={pageid}", path=f"wav/ll-{pageid}.wav",
                        duration=dur, reference=text, source_sha1=ii["sha1"]))
    return out


def spanish(root: Path) -> list[dict]:
    main = root.parent
    fixtures = [x for x in json.loads((main / "fixtures.json").read_text()) if x["lang"] == "es_419"][:5]
    out = []
    for x in fixtures:
        src = main / x["path"]
        assert sha256(src) == x["sha256"], x["id"]
        out.append(dict(id=x["id"], lang="es", source="fleurs", license="CC-BY-4.0",
                        path=str(Path("..") / x["path"]), duration=x["duration"], reference=x["reference"]))
    return out


def add_chunks(root: Path, fixtures: list[dict], models_root: Path | None) -> None:
    """Chunks the production engine would send to the model, for engines run outside it."""
    from dictee_locale.engine import Engine, read_wav
    from dictee_locale.omnilingual import plan_chunks
    eng = Engine(models_root)
    eng._prepare(vad_only=True)
    for f in fixtures:
        audio = read_wav(root / f["path"])
        f["chunks"] = plan_chunks(eng._speech_segments(audio), len(audio))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--models", type=Path)
    a = p.parse_args()
    root = a.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fixtures = qug(root) + lingua_libre(root) + spanish(root)
    add_chunks(root, fixtures, a.models)
    for f in fixtures:
        f["sha256"] = sha256(root / f["path"])
    (root / "fixtures.json").write_text(json.dumps(fixtures, ensure_ascii=False, indent=1) + "\n")
    keep = ("id", "lang", "source", "license", "url", "duration", "sha256", "source_sha256", "source_sha1")
    manifest = [{k: f[k] for k in keep if k in f} | {"reference_words": len(f["reference"].split()),
                                                     "chunks": len(f["chunks"])} for f in fixtures]
    ev = HERE / "evidence"
    ev.mkdir(exist_ok=True)
    (ev / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for lang in ("qug", "que", "es"):
        sel = [f for f in fixtures if f["lang"] == lang]
        print(lang, len(sel), "clips", round(sum(f["duration"] for f in sel), 1), "s",
              sorted({f["license"] for f in sel}))


if __name__ == "__main__":
    main()
