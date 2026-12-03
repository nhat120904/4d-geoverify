"""Bridge to valeoai/TOAD portable DrivoR scorer and kinematic-bicycle CEM optimizer."""

from __future__ import annotations

import json
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from geoverify4d.config import BEVConfig
from geoverify4d.models.recovery_cem import compute_trust_weight
from geoverify4d.models.verifier import compute_semantic_bev_energies

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DrivoRCEMConfig:
    """Parameters for real DrivoR + Semantic-3D kinematic-bicycle CEM comparison."""

    dt: float = 0.5
    num_iterations: int = 5
    num_samples: int = 64
    num_elites: int = 8
    comfort_weight: float = 0.05
    anchor_weight: float = 0.50

    # Trust modulation attenuating learned DrivoR log-score under high planner OOD uncertainty
    trust_u0: float = 0.15
    trust_gamma: float = 1.5
    trust_w_min: float = 0.25

    # Semantic-3D physical penalties calibrated to DrivoR log-score units (noc=10, dac=13, ddc=6).
    # Keep offroad and obstacle dominant; keep road_deficit/lane mild to prevent braking (EP) and LK drift on clean roads.
    w_offroad: float = 6.0
    w_road_deficit: float = 0.25
    w_obs: float = 6.0
    w_lane: float = 0.10

    # Comfort-feasible & progress-preserving recovery controls (v3 fixes for HC & EP regressions)
    ours_comfort_weight: float = 0.50
    comfort_non_regression_tol: float = 1e-3
    min_phys_improvement: float = 0.05
    w_prog_no_obs: float = 8.0
    w_prog_with_obs: float = 1.5
    obs_braking_thresh: float = 0.15

    phys_non_regression_tol: float = 0.05
    vote: bool = True
    use_bf16: bool = True


def _install_timm_compat_shim() -> None:
    """Allow timm >= 1.0.22 to resolve TOAD's 'timm/vit_*' model names with local safetensors."""
    import timm

    if getattr(timm.create_model, "_geoverify_timm_compat", False):
        return
    orig_create = timm.create_model

    def _compat_create_model(model_name: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(model_name, str) and model_name.startswith("timm/"):
            bare = model_name[len("timm/") :]
            model_name = bare if timm.is_model(bare) else f"hf-hub:{model_name}"
        return orig_create(model_name, *args, **kwargs)

    _compat_create_model._geoverify_timm_compat = True  # type: ignore[attr-defined]
    timm.create_model = _compat_create_model


def load_portable_drivor(
    toad_root: Path,
    ckpt_dir: Path,
    device: str = "auto",
) -> Tuple[torch.nn.Module, Any, Any, Any]:
    """Load frozen DrivoR scorer and TOAD's cem_utils from TOAD/drivor_cem_portable."""
    portable_root = (Path(toad_root) / "drivor_cem_portable").resolve()
    if not portable_root.is_dir():
        raise FileNotFoundError(f"Missing drivor_cem_portable directory under {toad_root}")

    ckpt_p = (Path(ckpt_dir) / "nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth").resolve()
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Missing DrivoR checkpoint: {ckpt_p}")

    dino_dir = (Path(ckpt_dir) / "vit_small_patch14_reg4_dinov2.lvd142m").resolve()
    dino_weights = ""
    if (dino_dir / "model.safetensors").is_file():
        dino_weights = str(dino_dir / "model.safetensors")
    elif (dino_dir / "pytorch_model.bin").is_file():
        dino_weights = str(dino_dir / "pytorch_model.bin")
    else:
        raise FileNotFoundError(f"Missing DINOv2 weights under {dino_dir}")

    os.environ["DRIVOR_CEM_ROOT"] = str(portable_root)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    # Prevent TOAD/navsim or another navsim checkout from shadowing drivor_cem_portable/navsim
    toad_str = str(Path(toad_root).resolve())
    portable_str = str(portable_root)
    sys.path = [p for p in sys.path if p != toad_str and p != portable_str]
    sys.path.insert(0, portable_str)
    for mod_key in list(sys.modules.keys()):
        if mod_key == "navsim" or mod_key.startswith("navsim."):
            mod = sys.modules.get(mod_key)
            mod_file = getattr(mod, "__file__", "") or ""
            if portable_str not in mod_file:
                del sys.modules[mod_key]

    _install_timm_compat_shim()

    from navsim.agents.utils import cem_utils  # type: ignore[import-not-found]
    from navsim.agents.utils import drivor_cem_standalone as dcs  # type: ignore[import-not-found]
    from navsim.agents.utils import drivor_mpc  # type: ignore[import-not-found]

    overrides = dict(dcs.DEFAULT_DRIVOR_OVERRIDES)
    ib = dict(overrides.get("image_backbone", {}) or {})
    ib["model_weights"] = dino_weights
    overrides["image_backbone"] = ib

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model = dcs.load_drivor(ckpt_path=str(ckpt_p), overrides=overrides, device=dev_str)
    drivor_cfg = drivor_mpc.load_drivor_cfg(dcs.DEFAULT_DRIVOR_CONFIG_PATH, overrides=overrides)
    return model, dcs, cem_utils, drivor_cfg


def build_drivor_ego_status_from_kin(
    ego_kin: np.ndarray,
    command: int,
    dt: float = 0.5,
) -> torch.Tensor:
    """Construct DrivoR's (1, T_hist, 11) ego_status tensor from manifest ego_kin (T, 5) + command.

    DrivoR layout per timestep: [x, y, heading, vx, vy, ax, ay, cmd0, cmd1, cmd2, cmd3].
    Heading at t=-dt is set to -yaw_rate[-1] * dt so `past_boundary_from_history` recovers exact yaw_rate.
    """
    kin = np.asarray(ego_kin, dtype=np.float32)
    if kin.ndim == 1:
        kin = kin[None, :]
    T = kin.shape[0]
    out = np.zeros((T, 11), dtype=np.float32)
    # vx, vy, ax, ay
    out[:, 3:7] = kin[:, 0:4]
    if T >= 2 and kin.shape[1] >= 5:
        out[-1, 2] = 0.0
        out[-2, 2] = -float(kin[-1, 4]) * float(dt)

    # Match NAVSIM driving_command one-hot convention ([left, straight, right, unknown])
    cmd_idx = {1: 0, 0: 1, 2: 2}.get(int(command), 3)
    out[:, 7 + cmd_idx] = 1.0
    return torch.from_numpy(out).unsqueeze(0)  # (1, T, 11)


def remap_manifest_path(orig_path: str, dataset_root: Optional[Path]) -> Path:
    """Resolve stored Colab manifest image path against an active dataset_root."""
    p = Path(orig_path)
    if p.is_file() or dataset_root is None:
        return p
    marker = "/content/navsim_workspace/dataset/"
    if marker in orig_path:
        return dataset_root / orig_path.split(marker, 1)[1]
    return p


def extract_log_name_from_item(item: Dict[str, Any]) -> str:
    """Extract canonical nuPlan log_name from a manifest entry's camera path."""
    if item.get("log_name"):
        return str(item["log_name"])
    cam_paths = item.get("cam_paths", {})
    for key in ("cam_f0", "cam_l0", "cam_r0"):
        paths = cam_paths.get(key)
        if paths:
            p = Path(str(paths[-1]))
            # .../<log_name>/CAM_F0/<frame>.jpg -> parents[1].name
            if len(p.parents) >= 2:
                return str(p.parents[1].name)
    return "unknown_log"


class _DummyUnpickled:
    """Placeholder class for external types (e.g. nuplan) when reading Stage-2 metadata pickles."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass


class _SafeMetaUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except Exception:
            return _DummyUnpickled


def _safe_pickle_load(path: Path) -> Any:
    with open(path, "rb") as f:
        return _SafeMetaUnpickler(f).load()


def build_stage2_cam_b0_map(
    scene_pickles_dir: Optional[Path],
    sensor_blobs_dir: Optional[Path],
    cache_json: Optional[Path] = None,
) -> Dict[str, str]:
    """Scan NAVSIM Stage-2 synthetic_scene_pickles for real CAM_B0 JPEG paths (token -> abs path).

    Handles NAVSIM v2 Scene pickle format (`scene_metadata.initial_token` + `frames[num_history-1]["camera_dict"]`)
    as well as legacy list-of-frames (`frames[-1]["cams"]`) fixtures, even when nuplan is not installed.
    """
    if cache_json is not None and cache_json.is_file():
        loaded = json.loads(cache_json.read_text(encoding="utf-8"))
        if loaded and any(Path(v).is_file() for v in list(loaded.values())[:10]):
            return loaded

    if scene_pickles_dir is None or not scene_pickles_dir.is_dir():
        return {}

    out: Dict[str, str] = {}
    cand_files = sorted(p for p in scene_pickles_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    for pkl_path in cand_files:
        tok = pkl_path.stem
        try:
            raw = _safe_pickle_load(pkl_path)
        except Exception:
            continue

        frame = None
        if isinstance(raw, list) and raw:
            frame = raw[-1]
        elif isinstance(raw, dict):
            meta = raw.get("scene_metadata")
            if isinstance(meta, dict) and meta.get("initial_token"):
                tok = str(meta["initial_token"])
            frames = raw.get("frames") or raw.get("scene_frames")
            if isinstance(frames, list) and frames:
                nh = int(meta.get("num_history_frames", 4)) if isinstance(meta, dict) else len(frames)
                idx = min(max(0, nh - 1), len(frames) - 1)
                frame = frames[idx]
            else:
                frame = raw
        if not isinstance(frame, dict):
            continue

        cam_container = frame.get("camera_dict")
        if not isinstance(cam_container, dict):
            cam_container = frame.get("cams")
        if not isinstance(cam_container, dict):
            continue

        b0 = None
        for ck, cv in cam_container.items():
            if str(ck).lower() == "cam_b0":
                b0 = cv
                break
        rel = b0.get("data_path") if isinstance(b0, dict) else None
        if not rel:
            continue
        rel_str = str(rel).lstrip("/")
        cand = (sensor_blobs_dir / rel_str) if sensor_blobs_dir is not None else Path(rel_str)
        if cand.is_file():
            out[tok] = str(cand)

    if cache_json is not None and out:
        cache_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out), encoding="utf-8")
        os.replace(tmp, cache_json)
    return out


def _load_normalized_cam(path: Optional[Path], image_size: Tuple[int, int]) -> Tuple[torch.Tensor, bool]:
    W, H = int(image_size[0]), int(image_size[1])
    if path is not None and path.is_file():
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize((W, H), resample=Image.Resampling.BILINEAR)
            arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr).permute(2, 0, 1), True
    return torch.zeros((3, H, W), dtype=torch.float32), False


def build_drivor_features_from_manifest_item(
    item: Dict[str, Any],
    dataset_root: Optional[Path] = None,
    cam_b0_map: Optional[Dict[str, str]] = None,
    image_size: Tuple[int, int] = (1148, 672),
    device: Optional[torch.device] = None,
    dt: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Build exact DrivoR features dict (`drivor_image`, `drivor_ego_status`) for one manifest token.

    Camera order matches `drivor_mpc._DRIVOR_CAM_KEYS` with default drivoR.yaml:
    `[cam_f0, cam_b0, cam_l0, cam_r0]`.
    Returns `(features_dict, used_real_cam_b0)`.
    """
    cam_paths = item.get("cam_paths", {})
    tok = str(item["token"])
    p_f0 = remap_manifest_path(cam_paths["cam_f0"][-1], dataset_root) if cam_paths.get("cam_f0") else None
    p_l0 = remap_manifest_path(cam_paths["cam_l0"][-1], dataset_root) if cam_paths.get("cam_l0") else None
    p_r0 = remap_manifest_path(cam_paths["cam_r0"][-1], dataset_root) if cam_paths.get("cam_r0") else None

    p_b0: Optional[Path] = None
    if cam_paths.get("cam_b0"):
        p_b0 = remap_manifest_path(cam_paths["cam_b0"][-1], dataset_root)
    elif cam_b0_map and tok in cam_b0_map:
        p_b0 = Path(cam_b0_map[tok])

    t_f0, ok_f0 = _load_normalized_cam(p_f0, image_size)
    t_b0, ok_b0 = _load_normalized_cam(p_b0, image_size)
    t_l0, ok_l0 = _load_normalized_cam(p_l0, image_size)
    t_r0, ok_r0 = _load_normalized_cam(p_r0, image_size)
    if not (ok_f0 and ok_l0 and ok_r0):
        raise FileNotFoundError(f"Missing front camera JPEG(s) for token {tok}: f0={p_f0}, l0={p_l0}, r0={p_r0}")

    img = torch.stack([t_f0, t_b0, t_l0, t_r0], dim=0).unsqueeze(0)  # (1, 4, 3, H, W)
    ego_status = build_drivor_ego_status_from_kin(item["ego_kin"], int(item.get("command", 0)), dt=dt)
    if device is not None:
        img = img.to(device=device, non_blocking=True)
        ego_status = ego_status.to(device=device, non_blocking=True)
    return {"drivor_image": img, "drivor_ego_status": ego_status}, ok_b0


def compute_sem3d_physical_cost(
    trajs: torch.Tensor,
    sem_bev: torch.Tensor,
    bev_cfg: BEVConfig,
    cfg: DrivoRCEMConfig,
) -> torch.Tensor:
    """Compute weighted Semantic-3D physical violation cost (B, K) in DrivoR log-score units."""
    sem_e = compute_semantic_bev_energies(trajs.float(), sem_bev.float(), bev_cfg, dt=cfg.dt)
    cost = (
        float(cfg.w_offroad) * sem_e["e_sem_offroad"]
        + float(cfg.w_road_deficit) * sem_e["e_sem_road_deficit"]
        + float(cfg.w_obs) * sem_e["e_sem_obs"]
        + float(cfg.w_lane) * sem_e["e_sem_lane"]
    )
    return cost.to(dtype=trajs.dtype)


def make_factorized_drivor_score_fns(
    drivor_model: torch.nn.Module,
    features: Dict[str, torch.Tensor],
) -> Tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
]:
    """Encode DrivoR scene features ONCE and return `(full_score_fn, split_score_fn)`.

    `split_score_fn(traj)` returns `(s_safety_2d, s_kin_prog)` in a single transformer pass,
    separating appearance-vulnerable 2D safety heads (`noc`, `dac`) from direction/progress/comfort
    heads (`ddc`, `ttc`, `ep`, `comfort`) so OOD trust modulation never attenuates DrivoR's
    ego-progress (`ep=15`) or comfort (`comfort=2`) rewards.
    """
    drivor = drivor_model
    drivor.eval()
    device = next(drivor.parameters()).device
    dtype = next(drivor.parameters()).dtype

    ego_status_raw = features["drivor_ego_status"].to(device=device, dtype=dtype)
    ego_in = ego_status_raw.flatten(-2) if drivor._config.full_history_status else ego_status_raw[:, -1]
    ego_token = drivor.hist_encoding(ego_in)[:, None]
    B = ego_in.shape[0]

    scene_chunks = []
    if drivor.num_cams > 0:
        img = features["drivor_image"].to(device=device, dtype=dtype)
        scene_tokens = drivor.scene_embeds.repeat(B, 1, 1, 1)
        scene_chunks.append(drivor.image_backbone(img, scene_tokens))
    if drivor.num_lidar > 0:
        lidar = features["drivor_lidar"].to(device=device, dtype=dtype)
        scene_tokens = drivor.lidar_scene_embeds.repeat(B, 1, 1, 1)
        scene_chunks.append(drivor.lidar_backbone(lidar, scene_tokens))
    scene_features = torch.cat(scene_chunks, dim=1)
    drivor_poses = int(drivor.poses_num)
    dcfg = drivor._config

    def split_score_fn(traj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        traj_d = traj.to(device=device, dtype=dtype)
        if traj_d.shape[-2] != drivor_poses:
            traj_d = traj_d[..., :drivor_poses, :]
        bs_t, n_t = traj_d.shape[:2]
        embedded = drivor.pos_embed(traj_d.reshape(bs_t, n_t, -1))
        tr_out = drivor.scorer_attention(embedded, scene_features) + ego_token
        pred_logit, _, _, _, _, _, _ = drivor.scorer(traj_d, tr_out)

        s_safety_2d = (
            dcfg.noc * pred_logit["no_at_fault_collisions"].sigmoid().clamp(min=1e-6).log()
            + dcfg.dac * pred_logit["drivable_area_compliance"].sigmoid().clamp(min=1e-6).log()
        )
        s_kin_prog = (
            dcfg.ddc * pred_logit["driving_direction_compliance"].sigmoid().clamp(min=1e-6).log()
            + (
                dcfg.ttc * pred_logit["time_to_collision_within_bound"].sigmoid()
                + dcfg.ep * pred_logit["ego_progress"].sigmoid()
                + dcfg.comfort * pred_logit["comfort"].sigmoid()
            )
            .clamp(min=1e-6)
            .log()
        )
        return s_safety_2d, s_kin_prog

    def full_score_fn(traj: torch.Tensor) -> torch.Tensor:
        s_safe, s_kp = split_score_fn(traj)
        return s_safe + s_kp

    return full_score_fn, split_score_fn


def _run_single_cem_with_vote(
    cem_utils: Any,
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    proposals: torch.Tensor,
    best_traj: torch.Tensor,
    init_speed: torch.Tensor,
    past_a: torch.Tensor,
    past_omega: torch.Tensor,
    cfg: DrivoRCEMConfig,
    phys_cost_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    comfort_weight_override: Optional[float] = None,
    enforce_comfort_non_regression: bool = False,
    min_phys_improvement: float = 0.0,
    seed: int = 2,
) -> Dict[str, Any]:
    """Run TOAD's exact kinematic-bicycle cem_optimize + symmetric anchor voting."""
    torch.manual_seed(int(seed))
    if proposals.is_cuda:
        torch.cuda.manual_seed_all(int(seed))

    cw = float(cfg.comfort_weight if comfort_weight_override is None else comfort_weight_override)
    cem_traj, cem_score, cem_comfort = cem_utils.cem_optimize(
        score_fn=score_fn,
        proposals=proposals,
        init_speed=init_speed,
        past_a=past_a,
        past_omega=past_omega,
        init_traj=best_traj,
        dt=cfg.dt,
        num_iterations=cfg.num_iterations,
        num_samples=cfg.num_samples,
        num_elites=cfg.num_elites,
        comfort_weight=cw,
        anchor_weight=cfg.anchor_weight,
    )

    anchor_raw = score_fn(best_traj.unsqueeze(1)).squeeze(1)
    anchor_comfort = cem_utils.comfort_cost_from_traj(
        best_traj.unsqueeze(1), init_speed, past_a, past_omega, cfg.dt
    ).squeeze(1)
    anchor_full = anchor_raw - cw * anchor_comfort

    if cfg.vote:
        use_cem = cem_score > anchor_full
        if enforce_comfort_non_regression:
            use_cem = use_cem & (cem_comfort <= anchor_comfort + float(cfg.comfort_non_regression_tol))
        if phys_cost_fn is not None:
            cand_phys = phys_cost_fn(cem_traj.unsqueeze(1)).squeeze(1)
            anch_phys = phys_cost_fn(best_traj.unsqueeze(1)).squeeze(1)
            if min_phys_improvement > 0.0:
                use_cem = use_cem & (cand_phys <= anch_phys - float(min_phys_improvement))
            else:
                use_cem = use_cem & (cand_phys <= anch_phys + float(cfg.phys_non_regression_tol))
    else:
        use_cem = torch.ones_like(cem_score, dtype=torch.bool)

    chosen = torch.where(use_cem[:, None, None], cem_traj, best_traj)
    return {
        "trajectory": chosen,
        "cem_trajectory": cem_traj,
        "use_cem": use_cem,
        "cem_score": cem_score,
        "anchor_score": anchor_full,
        "cem_comfort": cem_comfort,
        "anchor_comfort": anchor_comfort,
    }


@torch.no_grad()
def run_drivor_cem_variants(
    base_score_fn: Callable[[torch.Tensor], torch.Tensor],
    cem_utils: Any,
    ego_status: torch.Tensor,
    proposals: torch.Tensor,
    best_traj: torch.Tensor,
    sem_bev: torch.Tensor,
    bev_cfg: BEVConfig,
    u_plan: torch.Tensor,
    cfg: Optional[DrivoRCEMConfig] = None,
    run_toad: bool = True,
    run_uncond_sem3d: bool = True,
    run_ours: bool = True,
    split_score_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    precomputed_toad_traj: Optional[torch.Tensor] = None,
    seed: int = 2,
) -> Dict[str, Dict[str, Any]]:
    """Run TOAD, Unconditional Sem3D+DrivoR, and Factorized Comfort-Feasible Sem3D+DrivoR sharing one encoded DrivoR scene."""
    cfg = cfg or DrivoRCEMConfig()
    init_speed = ego_status[:, -1, 3]
    past_a, past_omega = cem_utils.past_boundary_from_history(ego_status, cfg.dt, ax_idx=5, heading_idx=2)
    trust_w = compute_trust_weight(u_plan, u0=cfg.trust_u0, gamma=cfg.trust_gamma, w_min=cfg.trust_w_min).to(
        device=proposals.device, dtype=proposals.dtype
    )

    def phys_fn(tr: torch.Tensor) -> torch.Tensor:
        return compute_sem3d_physical_cost(tr, sem_bev, bev_cfg, cfg)

    out: Dict[str, Dict[str, Any]] = {}

    if run_toad:
        out["toad_drivor"] = _run_single_cem_with_vote(
            cem_utils=cem_utils,
            score_fn=base_score_fn,
            proposals=proposals,
            best_traj=best_traj,
            init_speed=init_speed,
            past_a=past_a,
            past_omega=past_omega,
            cfg=cfg,
            phys_cost_fn=None,
            seed=seed,
        )

    if run_uncond_sem3d:
        def uncond_score_fn(tr: torch.Tensor) -> torch.Tensor:
            return base_score_fn(tr) - phys_fn(tr)

        out["uncond_sem3d_drivor"] = _run_single_cem_with_vote(
            cem_utils=cem_utils,
            score_fn=uncond_score_fn,
            proposals=proposals,
            best_traj=best_traj,
            init_speed=init_speed,
            past_a=past_a,
            past_omega=past_omega,
            cfg=cfg,
            phys_cost_fn=phys_fn,
            seed=seed,
        )

    if run_ours:
        tw = trust_w.view(-1, 1)
        toad_tr = (
            out["toad_drivor"]["trajectory"]
            if "toad_drivor" in out
            else precomputed_toad_traj
        )
        # Pick the physically safer anchor between TOAD and base proposal.
        if toad_tr is not None:
            p_toad = phys_fn(toad_tr.unsqueeze(1)).squeeze(1)
            p_base = phys_fn(best_traj.unsqueeze(1)).squeeze(1)
            ours_anchor = torch.where((p_toad <= p_base)[:, None, None], toad_tr, best_traj)
        else:
            ours_anchor = best_traj

        # Progress-preservation context: forbid braking-cheat on pure off-road (e_obs <= thresh),
        # while permitting genuine emergency braking when a 3D obstacle is ahead.
        anch_sem = compute_semantic_bev_energies(ours_anchor.unsqueeze(1).float(), sem_bev.float(), bev_cfg, dt=cfg.dt)
        e_obs_anch = anch_sem["e_sem_obs"][:, 0]
        anch_dist = torch.norm(ours_anchor[:, -1, :2].float(), dim=-1, keepdim=True).clamp(min=1.0)
        no_obs_mask = (e_obs_anch <= float(cfg.obs_braking_thresh)).to(dtype=torch.float32).unsqueeze(1)
        prog_w = (float(cfg.w_prog_no_obs) * no_obs_mask + float(cfg.w_prog_with_obs) * (1.0 - no_obs_mask))

        def ours_score_fn(tr: torch.Tensor) -> torch.Tensor:
            if split_score_fn is not None:
                # Factorized trust (1 scorer pass): attenuate ONLY appearance-sensitive 2D safety heads (noc, dac);
                # preserve DrivoR direction, TTC, ego-progress (ep=15), and comfort heads at weight 1.0!
                s_safe, s_kp = split_score_fn(tr)
                drivor_term = tw * s_safe + s_kp
            else:
                drivor_term = tw * base_score_fn(tr)
            cand_dist = torch.norm(tr[..., -1, :2].float(), dim=-1)
            prog_shortfall = torch.relu(1.0 - cand_dist / anch_dist)
            c_prog = (prog_w * (prog_shortfall ** 2)).to(dtype=tr.dtype)
            return drivor_term - phys_fn(tr) - c_prog

        res_ours = _run_single_cem_with_vote(
            cem_utils=cem_utils,
            score_fn=ours_score_fn,
            proposals=proposals,
            best_traj=ours_anchor,
            init_speed=init_speed,
            past_a=past_a,
            past_omega=past_omega,
            cfg=cfg,
            phys_cost_fn=phys_fn,
            comfort_weight_override=cfg.ours_comfort_weight,
            enforce_comfort_non_regression=True,
            min_phys_improvement=cfg.min_phys_improvement,
            seed=seed,
        )
        res_ours["trust_weight"] = trust_w
        out["ours_drivor"] = res_ours

    return out
