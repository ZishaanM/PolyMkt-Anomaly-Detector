"""Download and extract the geopolitics-data GitHub Release into ./data/geopolitics."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
TAG = "geopolitics-data-v1"
REPO = "ZishaanM/PolyMkt-Anomaly-Detector"


def main() -> None:
    dest = ROOT / "dist" / "geopolitics-download"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Fetching release {TAG} assets...", flush=True)
    subprocess.check_call(
        ["gh", "release", "download", TAG, "--repo", REPO, "--dir", str(dest), "--clobber"],
    )
    sums = dest / "SHA256SUMS.txt"
    expected = {}
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split()
            expected[name] = digest

    parts = sorted(dest.glob("geopolitics-data.tar.*"))
    if not parts:
        raise SystemExit("No geopolitics-data.tar.* assets downloaded")

    for part in parts:
        if part.name in expected:
            h = hashlib.sha256()
            with part.open("rb") as handle:
                while True:
                    chunk = handle.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            if h.hexdigest() != expected[part.name]:
                raise SystemExit(f"Checksum mismatch for {part.name}")
            print(f"OK {part.name}", flush=True)

    print("Extracting...", flush=True)
    for part in parts:
        with tarfile.open(part, "r") as tar:
            tar.extractall(ROOT)

    print("Assembling oversized market DBs...", flush=True)
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "assemble_geopolitics_parts.py")])
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
