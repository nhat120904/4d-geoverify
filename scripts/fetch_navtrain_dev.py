"""Fetch a strictly zero-leakage navtrain dev subset (~37 logs, consecutive 2Hz frames) for Colab/Linux."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

TRAINVAL_SPLIT_MAP_URL = (
    "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
    "openscene-v1.1/openscene_sensor_trainval_0-199.json"
)
TRAINVAL_META_URL = (
    "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
    "openscene-v1.1/openscene_metadata_trainval.tgz"
)
TRAINVAL_CAMERA_URL_TEMPLATE = (
    "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
    "openscene-v1.1/openscene_sensor_trainval_camera/{shard_name}.tgz"
)


def select_disjoint_navtrain_logs(
    split_map: Dict[str, List[str]],
    navtrain_logs: Set[str],
    navhard_logs: Set[str],
    navtest_logs: Set[str],
    shard_indices: Sequence[int] = (0, 1, 2, 3, 4, 5),
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Select clean navtrain logs from chosen trainval shards and assert 0 overlap with navhard/navtest."""
    overlap_hard = navtrain_logs & navhard_logs
    overlap_test = navtrain_logs & navtest_logs
    if overlap_hard or overlap_test:
        raise AssertionError(
            f"navtrain is not disjoint from eval sets: navhard={len(overlap_hard)}, navtest={len(overlap_test)}"
        )

    selected_logs: List[str] = []
    by_shard: Dict[str, List[str]] = {}
    seen: Set[str] = set()
    for idx in shard_indices:
        shard_key = f"openscene_sensor_trainval_{int(idx)}"
        raw_logs = split_map.get(shard_key, [])
        clean = [l for l in raw_logs if l in navtrain_logs and l not in seen]
        if clean:
            archive_key = f"openscene_sensor_trainval_camera_{int(idx)}"
            by_shard[archive_key] = clean
            for l in clean:
                selected_logs.append(l)
                seen.add(l)

    selected_set = set(selected_logs)
    if selected_set & navhard_logs:
        raise AssertionError("Leakage detected: selected dev logs intersect navhard!")
    if selected_set & navtest_logs:
        raise AssertionError("Leakage detected: selected dev logs intersect navtest!")
    if not selected_logs:
        raise RuntimeError(f"No navtrain logs found in shards {list(shard_indices)}")
    return selected_logs, by_shard


def extract_consecutive_dev_tokens(
    scene_dict_list: List[Dict[str, Any]],
    num_history_frames: int = 4,
    num_future_frames: int = 10,
    max_eval_tokens_per_log: int = 30,
) -> Tuple[List[str], Dict[str, str], Dict[str, Set[str]]]:
    """Select a contiguous run of valid 2Hz frames in one log so every eval token has a t-0.5s predecessor.

    Returns:
        all_tokens:  list of tokens needed (includes seed `prev_token` at index 0 + `eval_tokens`).
        token_to_prev: mapping `eval_token -> prev_token` (consecutive valid frame ~0.5s earlier).
        needed_rel_paths_by_cam_set: {"files": set of relative JPEG paths across CAM_F0/L0/R0 history frames}.
    """
    num_frames = num_history_frames + num_future_frames
    valid_windows: List[Tuple[int, str, float, List[Dict[str, Any]]]] = []
    for i in range(0, len(scene_dict_list) - num_frames + 1):
        fl = scene_dict_list[i : i + num_frames]
        curr = fl[num_history_frames - 1]
        if not curr.get("roadblock_ids"):
            continue
        ts_sec = float(curr.get("timestamp", i * 500_000)) * 1e-6
        valid_windows.append((i, str(curr["token"]), ts_sec, fl))

    if len(valid_windows) < 2:
        return [], {}, {"files": set()}

    # Find longest contiguous run where frame_idx increases by 1 and timestamp diff is ~0.5s
    runs: List[List[Tuple[int, str, float, List[Dict[str, Any]]]]] = [[valid_windows[0]]]
    for item in valid_windows[1:]:
        prev_i, _, prev_t, _ = runs[-1][-1]
        if item[0] == prev_i + 1 and abs((item[2] - prev_t) - 0.5) <= 0.15:
            runs[-1].append(item)
        else:
            runs.append([item])

    best_run = max(runs, key=len)
    if len(best_run) < 2:
        return [], {}, {"files": set()}

    chosen = best_run[: max_eval_tokens_per_log + 1]
    all_tokens: List[str] = [chosen[0][1]]
    token_to_prev: Dict[str, str] = {}
    needed_files: Set[str] = set()

    def _add_cam_files(fl: List[Dict[str, Any]]) -> None:
        for fr in fl[:num_history_frames]:
            cams = fr.get("cams", {})
            for cam_key in ("CAM_F0", "CAM_L0", "CAM_R0"):
                meta = cams.get(cam_key)
                if isinstance(meta, dict) and meta.get("data_path"):
                    needed_files.add(Path(meta["data_path"]).as_posix().lstrip("/"))

    _add_cam_files(chosen[0][3])
    for k in range(1, len(chosen)):
        tok = chosen[k][1]
        prev_tok = chosen[k - 1][1]
        all_tokens.append(tok)
        token_to_prev[tok] = prev_tok
        _add_cam_files(chosen[k][3])

    return all_tokens, token_to_prev, {"files": needed_files}


def _load_split_logs(devkit_root: Path, split_name: str) -> Set[str]:
    p = (
        devkit_root
        / "navsim"
        / "planning"
        / "script"
        / "config"
        / "common"
        / "train_test_split"
        / "scene_filter"
        / f"{split_name}.yaml"
    )
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return set(data.get("log_names") or [])


def _load_or_fetch_json(url: str, cache_path: Path) -> dict:
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(cache_path)
    return data


def _extract_selected_logs_from_meta(
    meta_tgz: Path,
    logs_dir: Path,
    selected_logs: Sequence[str],
) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    missing = {l for l in selected_logs if not (logs_dir / f"{l}.pkl").is_file()}
    if not missing:
        return

    print(f"[navtrain-dev] Indexing {meta_tgz} for {len(missing)} selected log pickles ...", flush=True)
    listing = subprocess.check_output(["tar", "-tzf", str(meta_tgz)], text=True)
    wanted_members = [
        m for m in listing.splitlines()
        if m.endswith(".pkl") and Path(m).stem in missing
    ]
    if not wanted_members:
        raise RuntimeError(f"Could not match any of {sorted(missing)[:3]} inside {meta_tgz}")

    tmp_dir = logs_dir.parent / "_tmp_navtrain_meta"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    members_file = tmp_dir / "members.txt"
    members_file.write_text("\n".join(wanted_members) + "\n", encoding="utf-8")
    try:
        subprocess.check_call(["tar", "-xzf", str(meta_tgz), "-T", str(members_file), "-C", str(tmp_dir)])
        for pkl_p in tmp_dir.rglob("*.pkl"):
            if pkl_p.stem in missing:
                shutil.move(str(pkl_p), str(logs_dir / f"{pkl_p.stem}.pkl"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _extract_needed_jpegs_from_shard(
    shard_url: str,
    shard_tgz: Path,
    needed_rels: Set[str],
    dst_root: Path,
    keep_archive: bool = False,
) -> int:
    remaining = {r for r in needed_rels if not (dst_root / r).is_file()}
    if not remaining:
        return 0

    if not shard_tgz.is_file():
        print(f"[navtrain-dev] Downloading {shard_url} ...", flush=True)
        subprocess.check_call(["wget", "-c", "-q", "--show-progress", "-O", str(shard_tgz), shard_url])

    listing = subprocess.check_output(["tar", "-tzf", str(shard_tgz)], text=True)
    rel_lookup: Dict[str, str] = {}
    for member in listing.splitlines():
        if not member.endswith(".jpg"):
            continue
        # Match suffix "<log_name>/<CAM_XX>/<filename>.jpg"
        parts = Path(member).parts
        if len(parts) >= 3:
            rel = "/".join(parts[-3:])
            if rel in remaining:
                rel_lookup[member] = rel

    if not rel_lookup:
        return 0

    tmp_dir = dst_root.parent / f"_tmp_{shard_tgz.stem}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    members_file = tmp_dir / "members.txt"
    members_file.write_text("\n".join(rel_lookup.keys()) + "\n", encoding="utf-8")
    copied = 0
    try:
        subprocess.check_call(["tar", "-xzf", str(shard_tgz), "-T", str(members_file), "-C", str(tmp_dir)])
        for member, rel in rel_lookup.items():
            src = tmp_dir / member
            if src.is_file():
                dst = dst_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                copied += 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if not keep_archive and shard_tgz.is_file():
            shard_tgz.unlink()
    return copied


def write_devkit_split_yaml(
    devkit_root: Path,
    split_name: str,
    log_names: Sequence[str],
    all_tokens: Sequence[str],
) -> None:
    """Install Hydra train_test_split YAML inside NAVSIM devkit so run_metric_caching.py works directly."""
    split_dir = devkit_root / "navsim" / "planning" / "script" / "config" / "common" / "train_test_split"
    sf_dir = split_dir / "scene_filter"
    split_dir.mkdir(parents=True, exist_ok=True)
    sf_dir.mkdir(parents=True, exist_ok=True)

    (split_dir / f"{split_name}.yaml").write_text(
        yaml.safe_dump({"defaults": [{"scene_filter": split_name}], "data_split": "trainval"}, sort_keys=False),
        encoding="utf-8",
    )
    (sf_dir / f"{split_name}.yaml").write_text(
        yaml.safe_dump(
            {
                "_target_": "navsim.common.dataclasses.SceneFilter",
                "_convert_": "all",
                "num_history_frames": 4,
                "num_future_frames": 10,
                "frame_interval": 1,
                "has_route": True,
                "max_scenes": None,
                "log_names": list(log_names),
                "tokens": list(all_tokens),
                "include_synthetic_scenes": False,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean zero-leakage navtrain_dev split")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--devkit-root", type=str, required=True)
    parser.add_argument("--persist-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/navtrain_dev")
    parser.add_argument("--shards", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--max-eval-tokens-per-log", type=int, default=30)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    devkit_root = Path(args.devkit_root)
    persist_dir = Path(args.persist_dir)
    out_dir = Path(args.output_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    navtrain_logs = _load_split_logs(devkit_root, "navtrain")
    navhard_logs = _load_split_logs(devkit_root, "navhard_two_stage")
    navtest_logs = _load_split_logs(devkit_root, "navtest")

    split_map = _load_or_fetch_json(
        TRAINVAL_SPLIT_MAP_URL, persist_dir / "openscene_sensor_trainval_0-199.json"
    )
    selected_logs, by_shard = select_disjoint_navtrain_logs(
        split_map=split_map,
        navtrain_logs=navtrain_logs,
        navhard_logs=navhard_logs,
        navtest_logs=navtest_logs,
        shard_indices=args.shards,
    )
    print(
        f"[navtrain-dev] Selected {len(selected_logs)} clean navtrain logs "
        f"(0 overlap with navhard/navtest) across {len(by_shard)} shards.",
        flush=True,
    )

    logs_dir = dataset_dir / "navsim_logs" / "trainval"
    meta_compact = persist_dir / "navtrain_dev_metadata.tar.gz"
    missing_pkls = [l for l in selected_logs if not (logs_dir / f"{l}.pkl").is_file()]
    if missing_pkls and meta_compact.is_file():
        print(f"[drive-hit] Restoring compact dev metadata from {meta_compact}", flush=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["tar", "-xzf", str(meta_compact), "-C", str(logs_dir)])

    missing_pkls = [l for l in selected_logs if not (logs_dir / f"{l}.pkl").is_file()]
    if missing_pkls:
        meta_tgz = persist_dir / "openscene_metadata_trainval.tgz"
        if not meta_tgz.is_file():
            print(f"[navtrain-dev] Downloading openscene_metadata_trainval.tgz (7.05 GB) -> {meta_tgz} ...", flush=True)
            subprocess.check_call(["wget", "-c", "-q", "--show-progress", "-O", str(meta_tgz), TRAINVAL_META_URL])
        _extract_selected_logs_from_meta(meta_tgz, logs_dir, selected_logs)
        tmp_tar = meta_compact.with_suffix(".tar.gz.tmp")
        subprocess.check_call(["tar", "-czf", str(tmp_tar), "-C", str(logs_dir)] + [f"{l}.pkl" for l in selected_logs])
        tmp_tar.replace(meta_compact)
        print(f"[navtrain-dev] Persisted compact metadata archive -> {meta_compact}", flush=True)

    all_tokens: List[str] = []
    eval_tokens: List[str] = []
    token_to_log: Dict[str, str] = {}
    token_to_prev: Dict[str, str] = {}
    needed_by_log: Dict[str, Set[str]] = {}

    for log_name in selected_logs:
        scene_dicts = pickle.loads((logs_dir / f"{log_name}.pkl").read_bytes())
        toks, t2p, files_rec = extract_consecutive_dev_tokens(
            scene_dicts,
            num_history_frames=4,
            num_future_frames=10,
            max_eval_tokens_per_log=args.max_eval_tokens_per_log,
        )
        if not toks:
            continue
        all_tokens.extend(toks)
        eval_tokens.extend(t2p.keys())
        for t in toks:
            token_to_log[t] = log_name
        token_to_prev.update(t2p)
        needed_by_log[log_name] = files_rec["files"]

    dst_blobs = dataset_dir / "sensor_blobs" / "trainval"
    dst_blobs.mkdir(parents=True, exist_ok=True)
    cam_compact = persist_dir / "navtrain_dev_front_cameras.tar.gz"
    all_needed = {rel for rels in needed_by_log.values() for rel in rels}
    missing_cams = {rel for rel in all_needed if not (dst_blobs / rel).is_file()}

    if missing_cams and cam_compact.is_file():
        print(f"[drive-hit] Restoring front cameras from {cam_compact}", flush=True)
        subprocess.check_call(["tar", "-xzf", str(cam_compact), "-C", str(dst_blobs)])
        missing_cams = {rel for rel in all_needed if not (dst_blobs / rel).is_file()}

    if missing_cams:
        tmp_cam_dir = dataset_dir / "_tmp_cam_shards"
        tmp_cam_dir.mkdir(parents=True, exist_ok=True)
        try:
            for shard_name, logs in by_shard.items():
                shard_needed = {rel for l in logs for rel in needed_by_log.get(l, set())}
                if not shard_needed:
                    continue
                shard_url = TRAINVAL_CAMERA_URL_TEMPLATE.format(shard_name=shard_name)
                _extract_needed_jpegs_from_shard(
                    shard_url=shard_url,
                    shard_tgz=tmp_cam_dir / f"{shard_name}.tgz",
                    needed_rels=shard_needed,
                    dst_root=dst_blobs,
                    keep_archive=False,
                )
        finally:
            shutil.rmtree(tmp_cam_dir, ignore_errors=True)

        missing_after = [rel for rel in all_needed if not (dst_blobs / rel).is_file()]
        if missing_after:
            raise RuntimeError(
                f"Missing {len(missing_after)} navtrain_dev camera JPEGs after shard extraction (e.g. {missing_after[:3]})"
            )
        tmp_tar = cam_compact.with_suffix(".tar.gz.tmp")
        subprocess.check_call(["tar", "-czf", str(tmp_tar), "-C", str(dst_blobs), "."])
        tmp_tar.replace(cam_compact)
        print(f"[navtrain-dev] Persisted compact camera archive -> {cam_compact}", flush=True)

    write_devkit_split_yaml(devkit_root, "navtrain_dev", selected_logs, all_tokens)
    split_payload = {
        "split_name": "navtrain_dev",
        "log_names": selected_logs,
        "all_tokens": all_tokens,
        "eval_tokens": eval_tokens,
        "token_to_log": token_to_log,
        "token_to_prev": token_to_prev,
        "data_path": str(logs_dir),
        "sensor_blobs_path": str(dst_blobs),
    }
    split_json_p = out_dir / "navtrain_dev_split.json"
    split_json_p.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    print(
        f"[navtrain-dev] Ready: {len(selected_logs)} logs, {len(all_tokens)} cached tokens "
        f"({len(eval_tokens)} consecutive eval tokens with prev_token) -> {split_json_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
