"""Pack data/geopolitics into ~1.8GiB tar volume parts for a GitHub Release.

Skips reassembled oversized *.sqlite3 that have matching *.part000 siblings
(those are rebuilt client-side by assemble_geopolitics_parts.py).
"""

from __future__ import annotations

import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "geopolitics"
OUT = ROOT / "dist" / "geopolitics-release"
# Stay under GitHub Releases' 2GB asset limit with headroom.
VOLUME = 1800 * 1024 * 1024


def should_include(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name.endswith(".sqlite3") and path.with_name(f"{path.name}.part000").exists():
        return False
    return True


def main() -> None:
    if not SRC.is_dir():
        raise SystemExit(f"Missing {SRC}")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("geopolitics-data.tar.*"):
        old.unlink()

    files = sorted(p for p in SRC.rglob("*") if should_include(p))
    print(f"Packing {len(files)} files from {SRC} -> {OUT}", flush=True)

    volume_idx = 0
    current_size = 0
    tar: tarfile.TarFile | None = None
    volume_path: Path | None = None

    def open_volume(idx: int) -> tuple[Path, tarfile.TarFile]:
        path = OUT / f"geopolitics-data.tar.{idx:03d}"
        print(f"Opening {path.name}", flush=True)
        return path, tarfile.open(path, "w")

    try:
        volume_path, tar = open_volume(volume_idx)
        for path in files:
            size = path.stat().st_size
            if current_size > 0 and current_size + size > VOLUME:
                tar.close()
                print(f"  closed {volume_path.name} ({current_size / (1024**3):.2f} GiB)", flush=True)
                volume_idx += 1
                current_size = 0
                volume_path, tar = open_volume(volume_idx)
            arcname = path.relative_to(ROOT).as_posix()
            tar.add(path, arcname=arcname)
            current_size += size
    finally:
        if tar is not None:
            tar.close()
            if volume_path is not None:
                print(
                    f"  closed {volume_path.name} ({current_size / (1024**3):.2f} GiB)",
                    flush=True,
                )

    parts = sorted(OUT.glob("geopolitics-data.tar.*"))
    listing = OUT / "SHA256SUMS.txt"
    import hashlib

    lines = []
    for part in parts:
        h = hashlib.sha256()
        with part.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {part.name}")
        print(f"{part.name}: {part.stat().st_size / (1024**3):.2f} GiB sha={h.hexdigest()[:12]}...", flush=True)
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {listing} ({len(parts)} volumes)", flush=True)


if __name__ == "__main__":
    main()
