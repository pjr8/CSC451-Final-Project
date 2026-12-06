"""Verify the frozen NOAA source files and restore missing archives by SHA-256."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


RAW_DIR = Path(__file__).resolve().parent / "raw"
SNAPSHOT_URL = (
    "https://raw.githubusercontent.com/pjr8/CSC451-Final-Project/"
    "5aa89cac5a89bb92142c1316175e1a70037c32cc/data/raw/"
)


def verify_archive(compressed, entry):
    if hashlib.sha256(compressed).hexdigest() != entry["gzip_sha256"]:
        raise ValueError(f"Archive checksum mismatch: {entry['file']}")
    raw = gzip.decompress(compressed)
    if len(raw) != entry["raw_bytes"] or hashlib.sha256(raw).hexdigest() != entry["raw_sha256"]:
        raise ValueError(f"NOAA source checksum mismatch: {entry['file']}")


def restore(raw_dir):
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        path = raw_dir / entry["file"]
        if path.exists():
            verify_archive(path.read_bytes(), entry)
            print(f"Verified {path.name}")
            continue
        # The live NOAA endpoint can revise previous years. Restore the exact project snapshot.
        with urlopen(SNAPSHOT_URL + entry["file"], timeout=45) as response:
            compressed = response.read()
        verify_archive(compressed, entry)
        with path.open("xb") as archive:
            archive.write(compressed)
        print(f"Restored and verified {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    restore(parser.parse_args().raw_dir)
