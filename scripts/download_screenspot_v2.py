"""Fetch ScreenSpot-v2 into data/screenspot_v2/ and unpack the screenshots.

    ~/vscode/jupyter/.jupi/bin/python scripts/download_screenspot_v2.py

Idempotent: re-running resumes a partial download and skips extraction when the
image directory is already populated. ~1.33 GB, kept out of git by .gitignore.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REPO_ID = "OS-Copilot/ScreenSpot-v2"
DEST = Path(__file__).resolve().parent.parent / "data" / "screenspot_v2"
IMAGE_ZIP = "screenspotv2_image.zip"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def count_images(directory: Path) -> int:
    return sum(1 for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def main() -> int:
    from huggingface_hub import snapshot_download

    DEST.mkdir(parents=True, exist_ok=True)
    print(f"downloading {REPO_ID} -> {DEST}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DEST),
        max_workers=4,
    )

    archive = DEST / IMAGE_ZIP
    images = DEST / "images"
    if not archive.exists():
        print(f"ERROR: {IMAGE_ZIP} missing after download", file=sys.stderr)
        return 1

    existing = count_images(images) if images.is_dir() else 0
    if existing:
        print(f"images/ already holds {existing} images, skipping extraction")
    else:
        images.mkdir(exist_ok=True)
        print(f"extracting {IMAGE_ZIP} -> images/")
        with zipfile.ZipFile(archive) as zf:
            # Flatten: the archive nests everything under screenspotv2_image/.
            # It also ships an unreferenced 597 MB screenspot_imgs.tar (v1 images);
            # only image members are unpacked, so that one is left inside the zip.
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                if not name or name.startswith("."):
                    continue
                if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    print(f"  skipping non-image member: {member.filename}")
                    continue
                (images / name).write_bytes(zf.read(member))

    jsons = sorted(DEST.glob("*.json"))
    print(f"\nready: {count_images(images)} screenshots, {len(jsons)} annotation files")
    for j in jsons:
        print(f"  {j.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
