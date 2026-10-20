#!/usr/bin/env python3
"""
Download and extract the UCI Heart Disease dataset.
Source: https://archive.ics.uci.edu/dataset/45/heart+disease
"""

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen, Request

DATASET_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
OUT_DIR = Path("data/heart_disease")


def download(url: str) -> bytes:
    print(f"Downloading {url} ...")
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=60) as resp:
        data = resp.read()
    print(f"Downloaded {len(data) / 1024:.1f} KB")
    return data


def extract(zip_bytes: bytes, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(out_dir)

    # The UCI archive can contain nested zip files; extract those too.
    for nested in out_dir.rglob("*.zip"):
        with zipfile.ZipFile(nested) as zf:
            zf.extractall(nested.parent)
        nested.unlink()


def main() -> int:
    try:
        data = download(DATASET_URL)
        extract(data, OUT_DIR)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("If the download is blocked, get the zip manually from "
              "https://archive.ics.uci.edu/dataset/45/heart+disease", file=sys.stderr)
        return 1

    print(f"\nFiles extracted to: {OUT_DIR.resolve()}")
    for path in sorted(OUT_DIR.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(OUT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
