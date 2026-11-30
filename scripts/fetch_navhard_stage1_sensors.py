"""Surgically fetch and persist only the Stage-1 front-camera JPEGs needed for NAVSIM navhard_two_stage."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

SPLIT_MAP_URL = (
    "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
    "openscene-v1.1/openscene_sensor_test_0-31.json"
)
CAMERA_SPLIT_URL_TEMPLATE = (
    "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
    "openscene-v1.1/openscene_sensor_test_camera/{archive_name}.tgz"
)


def camera_split_url(split_name: str) -> str:
    """Convert JSON key `openscene_sensor_test_{i}` into `openscene_sensor_test_camera_{i}.tgz` URL."""
    if split_name.startswith("openscene_sensor_test_camera_"):
        archive_name = split_name
    elif split_name.startswith("openscene_sensor_test_"):
        archive_name = split_name.replace("openscene_sensor_test_", "openscene_sensor_test_camera_", 1)
    else:
        archive_name = split_name
    return CAMERA_SPLIT_URL_TEMPLATE.format(archive_name=archive_name)


def select_needed_camera_splits(
    missing_logs: Iterable[str],
    split_map: Dict[str, List[str]],
) -> List[Tuple[str, List[str]]]:
    """Map missing Stage-1 log names to the minimal list of `(split_name, matched_logs)` pairs."""
    missing_set = set(missing_logs)
    if not missing_set:
        return []
    selected: List[Tuple[str, List[str]]] = []
    for split_name in sorted(
        split_map.keys(),
        key=lambda k: int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 9999,
    ):
        logs_in_split = split_map[split_name]
        matched = [log for log in logs_in_split if log in missing_set]
        if matched:
            selected.append((split_name, matched))
    return selected


def collect_stage1_required_files(
    dataset_dir: Path,
    devkit_root: Path,
    split: str = "navhard_two_stage",
    cameras: Sequence[str] = ("CAM_F0", "CAM_L0", "CAM_R0"),
) -> Dict[str, Set[str]]:
    """Collect exact relative JPEG paths grouped by log_name for Stage-1 history frames."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from navsim.common.dataloader import filter_scenes

    cfg_dir = str(devkit_root / "navsim" / "planning" / "script" / "config" / "common" / "train_test_split")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        split_cfg = compose(config_name=split)

    scene_filter = instantiate(split_cfg.scene_filter)
    scene_filter.include_synthetic_scenes = False
    logs_dir = dataset_dir / "navsim_logs" / str(split_cfg.data_split)
    if not logs_dir.exists():
        raise FileNotFoundError(
            f"Stage-1 logs directory not found: {logs_dir}. Extract openscene_metadata_test.tgz first."
        )

    scene_frames_dicts, _ = filter_scenes(logs_dir, scene_filter)
    needed_by_log: Dict[str, Set[str]] = {}
    num_hist = int(scene_filter.num_history_frames)
    cam_set = set(cameras)
    for frame_list in scene_frames_dicts.values():
        for frame in frame_list[:num_hist]:
            log_name = frame["log_name"]
            cams = frame.get("cams", {})
            for cam_key, cam_meta in cams.items():
                if cam_key in cam_set and isinstance(cam_meta, dict) and cam_meta.get("data_path"):
                    rel = Path(cam_meta["data_path"]).as_posix().lstrip("/")
                    needed_by_log.setdefault(log_name, set()).add(rel)
    return needed_by_log


def _find_missing_by_log(
    needed_by_log: Dict[str, Set[str]],
    dst_root: Path,
) -> Dict[str, Set[str]]:
    missing: Dict[str, Set[str]] = {}
    for log_name, rels in needed_by_log.items():
        miss = {rel for rel in rels if not (dst_root / rel).is_file()}
        if miss:
            missing[log_name] = miss
    return missing


def _find_extracted_sensor_root(
    extract_dir: Path,
    matched_logs: Optional[Sequence[str]] = None,
) -> Optional[Path]:
    logs = list(matched_logs) if matched_logs else []
    candidates = (
        extract_dir / "openscene-v1.1" / "sensor_blobs" / "test",
        extract_dir / "sensor_blobs" / "test",
        extract_dir / "openscene-v1.1" / "sensor_blobs",
        extract_dir / "sensor_blobs",
        extract_dir,
    )
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        if logs and any((candidate / log).is_dir() for log in logs):
            return candidate
    if logs:
        log_set = set(logs)
        for p in extract_dir.rglob("*"):
            if p.is_dir() and p.name in log_set:
                return p.parent
    for candidate in candidates:
        if candidate.is_dir() and any(p.is_dir() for p in candidate.iterdir()):
            if candidate == extract_dir and (extract_dir / "openscene-v1.1").is_dir():
                continue
            return candidate
    return None


def _download_with_retries(url: str, dst: Path, retries: int = 3) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.check_call(["wget", "-q", "-c", "-O", str(dst), url])
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            print(f"[warn] wget attempt {attempt}/{retries} failed for {url}: {exc}", flush=True)
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts") from last_err


def _process_single_split(
    split_name: str,
    matched_logs: List[str],
    missing_by_log: Dict[str, Set[str]],
    cameras: Sequence[str],
    tmp_root: Path,
    dst_root: Path,
) -> Tuple[str, int]:
    work_dir = tmp_root / split_name
    extract_dir = work_dir / "extract"
    tgz_path = work_dir / f"{split_name}.tgz"
    work_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    try:
        url = camera_split_url(split_name)
        _download_with_retries(url, tgz_path, retries=3)

        wildcards = [f"*{cam}*" for cam in cameras]
        tar_cmd = ["tar", "-xzf", str(tgz_path), "-C", str(extract_dir), "--wildcards", *wildcards]
        rc = subprocess.run(tar_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        if rc != 0:
            # Fallback to full extraction if wildcard pattern returned non-zero
            subprocess.check_call(["tar", "-xzf", str(tgz_path), "-C", str(extract_dir)])

        src_root = _find_extracted_sensor_root(extract_dir, matched_logs)
        if src_root is None:
            raise RuntimeError(f"Could not locate extracted sensor_blobs directory inside {extract_dir}")

        for log_name in matched_logs:
            for rel in missing_by_log.get(log_name, ()):
                src = src_root / rel
                if src.is_file():
                    dst = dst_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
                    copied += 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return split_name, copied


def _load_or_fetch_split_map(cache_path: Path) -> Dict[str, List[str]]:
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SPLIT_MAP_URL, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(cache_path)
    return data


def _save_persist_archive(dst_root: Path, persist_archive: Path) -> None:
    persist_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = persist_archive.with_suffix(".tar.gz.tmp")
    if tmp_tar.exists():
        tmp_tar.unlink()
    subprocess.check_call(["tar", "-czf", str(tmp_tar), "-C", str(dst_root), "."])
    tmp_tar.replace(persist_archive)
    print(f"[stage1] Persisted front-camera archive -> {persist_archive}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Stage-1 front-camera JPEGs for navhard_two_stage")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--devkit-root", type=str, required=True)
    parser.add_argument("--persist-archive", type=str, default=None)
    parser.add_argument("--split", type=str, default="navhard_two_stage")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cameras", nargs="+", default=["CAM_F0", "CAM_L0", "CAM_R0"])
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    devkit_root = Path(args.devkit_root)
    dst_root = dataset_dir / "sensor_blobs" / "test"
    persist_archive = Path(args.persist_archive) if args.persist_archive else None

    # Replace stale symlink left by older setup scripts
    if dst_root.is_symlink():
        dst_root.unlink()
    dst_root.mkdir(parents=True, exist_ok=True)

    needed_by_log = collect_stage1_required_files(
        dataset_dir=dataset_dir,
        devkit_root=devkit_root,
        split=args.split,
        cameras=args.cameras,
    )
    total_needed = sum(len(v) for v in needed_by_log.values())
    missing_by_log = _find_missing_by_log(needed_by_log, dst_root)

    if missing_by_log and persist_archive is not None and persist_archive.is_file():
        print(f"[drive-hit] Restoring persisted Stage-1 cameras from {persist_archive} ...", flush=True)
        subprocess.check_call(["tar", "-xzf", str(persist_archive), "-C", str(dst_root)])
        missing_by_log = _find_missing_by_log(needed_by_log, dst_root)

    # Reuse any matching Stage-1 files already present under navhard_two_stage/sensor_blobs
    navhard_blobs = dataset_dir / "navhard_two_stage" / "sensor_blobs"
    if missing_by_log and navhard_blobs.is_dir():
        reused = 0
        for log_name, rels in list(missing_by_log.items()):
            for rel in list(rels):
                cand = navhard_blobs / rel
                if cand.is_file():
                    dst = dst_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(cand, dst)
                    except OSError:
                        shutil.copy2(cand, dst)
                    reused += 1
        if reused:
            print(f"[stage1] Reused {reused} Stage-1 JPEGs from navhard_two_stage/sensor_blobs", flush=True)
            missing_by_log = _find_missing_by_log(needed_by_log, dst_root)

    if not missing_by_log:
        print(f"[stage1] All {total_needed}/{total_needed} Stage-1 front-camera JPEGs ready in {dst_root}", flush=True)
        if persist_archive is not None and not persist_archive.is_file():
            _save_persist_archive(dst_root, persist_archive)
        return

    missing_count = sum(len(v) for v in missing_by_log.values())
    print(
        f"[stage1] Need {missing_count}/{total_needed} Stage-1 front-camera JPEGs across {len(missing_by_log)} logs",
        flush=True,
    )

    map_cache = (
        persist_archive.parent / "openscene_sensor_test_0-31.json"
        if persist_archive is not None
        else dataset_dir / "_tmp_stage1" / "openscene_sensor_test_0-31.json"
    )
    split_map = _load_or_fetch_split_map(map_cache)
    splits_to_fetch = select_needed_camera_splits(missing_by_log.keys(), split_map)
    print(f"[stage1] Fetching {len(splits_to_fetch)} camera splits with {args.workers} workers ...", flush=True)

    tmp_root = dataset_dir / "_tmp_stage1"
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(
                    _process_single_split,
                    split_name,
                    matched_logs,
                    missing_by_log,
                    args.cameras,
                    tmp_root,
                    dst_root,
                ): split_name
                for split_name, matched_logs in splits_to_fetch
            }
            done_splits = 0
            for fut in as_completed(futs):
                split_name, copied = fut.result()
                done_splits += 1
                remaining = sum(len(v) for v in _find_missing_by_log(needed_by_log, dst_root).values())
                present = total_needed - remaining
                print(
                    f"[stage1] ({done_splits}/{len(splits_to_fetch)}) {split_name}: "
                    f"+{copied} files ({present}/{total_needed} ready)",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    still_missing = _find_missing_by_log(needed_by_log, dst_root)
    remaining = sum(len(v) for v in still_missing.values())
    if persist_archive is not None and total_needed - remaining > 0:
        _save_persist_archive(dst_root, persist_archive)
    if remaining > 0:
        sample = next(iter(next(iter(still_missing.values()))))
        raise RuntimeError(f"Still missing {remaining}/{total_needed} Stage-1 JPEGs (e.g. {sample})")
    print(f"[stage1] Successfully prepared all {total_needed} Stage-1 JPEGs!", flush=True)


if __name__ == "__main__":
    main()
