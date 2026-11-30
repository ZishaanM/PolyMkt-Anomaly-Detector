"""Reassemble geopolitics *.sqlite3.partNNN files into full market DBs."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ROOT / "data" / "geopolitics" / "markets"
MANIFEST = ROOT / "data" / "geopolitics" / "PARTS_MANIFEST.txt"
PART_RE = re.compile(r"^(?P<name>.+\.sqlite3)\.part(?P<idx>\d+)$")


def main() -> None:
    if not MARKETS.is_dir():
        raise SystemExit(f"Missing {MARKETS}")

    expected: dict[str, tuple[str, int, int]] = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            sha, size_s, parts_s, rel = line.split()
            expected[Path(rel).name] = (sha, int(size_s), int(parts_s))

    groups: dict[str, list[Path]] = {}
    for path in MARKETS.iterdir():
        match = PART_RE.match(path.name)
        if not match:
            continue
        groups.setdefault(match.group("name"), []).append(path)

    if not groups:
        print("No .part files found.", flush=True)
        return

    for name, parts in sorted(groups.items()):
        parts = sorted(parts, key=lambda p: p.name)
        target = MARKETS / name
        print(f"Assembling {name} from {len(parts)} parts...", flush=True)
        digest = hashlib.sha256()
        size = 0
        with target.open("wb") as out:
            for part in parts:
                blob = part.read_bytes()
                out.write(blob)
                digest.update(blob)
                size += len(blob)
        sha = digest.hexdigest()
        if name in expected:
            want_sha, want_size, want_parts = expected[name]
            if len(parts) != want_parts or size != want_size or sha != want_sha:
                raise SystemExit(
                    f"Checksum mismatch for {name}: got parts={len(parts)} "
                    f"bytes={size} sha={sha}; expected parts={want_parts} "
                    f"bytes={want_size} sha={want_sha}"
                )
        print(f"  OK {size / (1024*1024):.1f} MB sha256={sha[:12]}...", flush=True)

    print("Done. Oversized DBs are local-only (see markets/.gitignore).", flush=True)


if __name__ == "__main__":
    main()
