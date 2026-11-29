"""Download and extract nuScenes v1.0-mini (~4.17 GB) with resume support."""

from __future__ import annotations

import argparse
import tarfile
import time
import urllib.request
from pathlib import Path

NUSCENES_MINI_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-mini.tgz"


def download_with_resume(url: str, dst: Path, chunk_size: int = 4 * 1024 * 1024) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    existing = dst.stat().st_size if dst.exists() else 0

    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers.get("Content-Length", "0"))

    if total > 0 and existing == total:
        print(f"[download] Archive already complete: {dst} ({total / 1e9:.2f} GB)")
        return

    headers = {}
    mode = "wb"
    if 0 < existing < total:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"[download] Resuming from {existing / 1e9:.2f} / {total / 1e9:.2f} GB")
    else:
        existing = 0
        print(f"[download] Downloading {url} ({total / 1e9:.2f} GB) -> {dst}")

    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    downloaded = existing
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, mode) as f:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            elapsed = max(time.time() - t0, 1e-3)
            speed_mb = (downloaded - existing) / 1e6 / elapsed
            pct = 100.0 * downloaded / total if total > 0 else 0.0
            print(
                f"\r[download] {downloaded / 1e9:.2f}/{total / 1e9:.2f} GB ({pct:5.1f}%) | {speed_mb:5.1f} MB/s",
                end="",
                flush=True,
            )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract nuScenes v1.0-mini")
    parser.add_argument("--output-dir", type=str, default="data/nuscenes-mini")
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if (out_dir / "v1.0-mini" / "scene.json").exists():
        print(f"[download] nuScenes v1.0-mini already extracted at {out_dir}")
        return

    archive = out_dir / "v1.0-mini.tgz"
    download_with_resume(NUSCENES_MINI_URL, archive)

    print(f"[extract] Extracting {archive} -> {out_dir} ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=out_dir)

    if not args.keep_archive and archive.exists():
        archive.unlink()
    print(f"[done] Ready at {out_dir}")


if __name__ == "__main__":
    main()
