"""Unit tests for Split Conformal Risk Control gate and Trust-Modulated CEM trajectory recovery."""

from __future__ import annotations

import math

import numpy as np
import torch

from geoverify4d.config import BEVConfig
from geoverify4d.encoders.backbones import (
    SEM_DRIVABLE_ROAD,
    SEM_DYNAMIC_AGENT,
    SEM_IGNORE,
    SEM_OFFROAD_CURB,
)
from geoverify4d.geometry.lifting import splat_semantic_multiview_to_bev
from geoverify4d.models.conformal_gate import (
    ConformalGateConfig,
    SplitConformalGate,
)
from geoverify4d.models.recovery_cem import (
    RecoveryCEMConfig,
    TrustModulatedCEMRecovery,
    _apply_smooth_residual_basis,
    compute_temporal_ec_cost,
)
from geoverify4d.models.verifier import compute_semantic_bev_energies


def test_split_conformal_gate_empirical_risk_control_and_log_clusters():
    rng = np.random.default_rng(123)
    n_cal, n_test = 200, 300
    alpha = 0.08
    test_risks = []

    for trial in range(40):
        n_tot = n_cal + n_test
        u_plan = rng.uniform(0.0, 1.0, size=n_tot)
        e_off = rng.uniform(0.0, 1.0, size=n_tot)
        e_obs = rng.uniform(0.0, 1.0, size=n_tot)
        # Bounded regret loss in [0, 1]: anti-correlated with true risk score so safe frames cause regret
        raw_sig = 0.4 * u_plan + 0.35 * e_off + 0.25 * e_obs
        losses = np.clip(0.65 - 0.8 * raw_sig + rng.normal(0.0, 0.15, size=n_tot), 0.0, 1.0)

        gate = SplitConformalGate(ConformalGateConfig(alpha=alpha))
        gate.fit_normalizer(u_plan[:n_cal], e_off[:n_cal], e_obs[:n_cal])
        r_cal = gate.compute_risk_scores(u_plan[:n_cal], e_off[:n_cal], e_obs[:n_cal])
        cal_res = gate.calibrate(r_cal, losses[:n_cal], alpha=alpha)
        assert cal_res.finite_sample_bound <= alpha + 1e-9

        r_test = gate.compute_risk_scores(u_plan[n_cal:], e_off[n_cal:], e_obs[n_cal:])
        trig_test = gate.should_intervene(r_test)
        test_risks.append(float((losses[n_cal:] * trig_test).mean()))

    assert float(np.mean(test_risks)) <= alpha + 0.01

    # Log-clustered CRC with too-strict alpha < B / (G + 1) must abstain cleanly (lambda_hat = inf)
    log_ids = [f"log_{i // 10}" for i in range(60)]  # G = 6 logs -> B/(G+1) = 1/7 = 0.1429
    gate_strict = SplitConformalGate(ConformalGateConfig(alpha=0.10))
    r_log = np.linspace(-1.0, 1.0, 60)
    l_log = np.ones(60, dtype=np.float64)
    res_strict = gate_strict.calibrate(r_log, l_log, alpha=0.10, log_ids=log_ids)
    assert res_strict.unit == "log"
    assert res_strict.n_cal == 6
    assert math.isinf(res_strict.lambda_hat)
    assert res_strict.trigger_rate == 0.0

    # Permissive alpha >= B/(G+1) triggers cleanly and round-trips through dict
    res_ok = gate_strict.calibrate(r_log, np.zeros(60, dtype=np.float64), alpha=0.20, log_ids=log_ids)
    assert math.isfinite(res_ok.lambda_hat)
    assert res_ok.trigger_rate > 0.5
    restored = SplitConformalGate.from_dict(gate_strict.to_dict())
    assert np.array_equal(restored.should_intervene(r_log), gate_strict.should_intervene(r_log))


def _make_flat_road_and_sidewalk_bev(
    bev_cfg: BEVConfig,
    add_center_obstacle_x: float | None = None,
) -> torch.Tensor:
    """Synthesize a clean 5-channel Semantic-3D BEV with flat z=0 road (|y|<=3.0) and flat z=0 sidewalk (y>3.0)."""
    H_img, W_img = 180, 480
    fx, fy = 160.0, 200.0
    cx, cy = W_img * 0.5, H_img * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_c2e = np.array(
        [
            [0.0, 0.0, 1.0, 1.6],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    uu, vv = np.meshgrid(np.arange(W_img, dtype=np.float32), np.arange(H_img, dtype=np.float32))
    rays_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    rays_ego = rays_cam @ T_c2e[:3, :3].T
    r_z = rays_ego[..., 2]
    below = r_z < -0.05
    d_ground = np.where(below, -T_c2e[2, 3] / np.minimum(r_z, -1e-4), 40.0)
    depth = np.clip(d_ground, 1.5, 40.0).astype(np.float32)

    pts_y = T_c2e[1, 3] + rays_ego[..., 1] * depth
    sem_map = np.full((H_img, W_img), SEM_IGNORE, dtype=np.int8)
    sem_map[below & (pts_y <= 3.0) & (pts_y >= -3.5)] = SEM_DRIVABLE_ROAD
    sem_map[below & (pts_y > 3.0)] = SEM_OFFROAD_CURB

    if add_center_obstacle_x is not None:
        pts_x = T_c2e[0, 3] + rays_ego[..., 0] * depth
        obs_pix = below & (np.abs(pts_x - add_center_obstacle_x) < 1.2) & (np.abs(pts_y) < 1.2)
        sem_map[obs_pix] = SEM_DYNAMIC_AGENT
        depth[obs_pix] = np.clip(add_center_obstacle_x - 1.6, 2.0, 30.0)

    sem_bev, _ = splat_semantic_multiview_to_bev([depth], [sem_map], [K], [T_c2e], bev_cfg, stride=1)
    return torch.from_numpy(sem_bev).unsqueeze(0)  # (1, 5, Nx, Ny)


def test_cem_escapes_trapped_proposals_and_beats_corrupted_toad():
    bev_cfg = BEVConfig()
    sem_bev = _make_flat_road_and_sidewalk_bev(bev_cfg, add_center_obstacle_x=None)

    # Trapped 32-proposal set: ALL 32 proposals veer onto flat sidewalk y=4.6..6.0 (e_sem_offroad > 0.4)
    H = 8
    xs = torch.linspace(4.0, 22.0, H)
    props = torch.zeros(1, 32, H, 3)
    for m in range(32):
        props[0, m, :, 0] = xs
        props[0, m, :, 1] = torch.linspace(0.5, 4.6 + 0.04 * m, H)
        props[0, m, :, 2] = 0.20
    pscores = torch.linspace(0.55, 0.30, 32).unsqueeze(0)  # Low confidence -> OOD

    cem = TrustModulatedCEMRecovery(RecoveryCEMConfig(num_iterations=6, num_samples=96, num_elites=16, init_std_lat=1.5))

    # Test 1: Ours escapes the trapped all-offroad 32-proposal set onto the safe road (|y| <= 2.5)
    out_ours = cem.optimize(
        proposals=props,
        proposal_scores=pscores,
        sem_bev=sem_bev,
        bev_cfg=bev_cfg,
        u_plan=torch.tensor([0.70]),
        ablation_mode="ours",
        seed=0,
    )
    assert out_ours["intervened"][0].item() is True
    e_ours = compute_semantic_bev_energies(out_ours["trajectory"].unsqueeze(1), sem_bev, bev_cfg)
    assert e_ours["e_sem_offroad"][0, 0].item() < 0.05
    assert e_ours["e_sem_obs"][0, 0].item() < 0.05

    # Test 2: Under an OOD corrupted bounded [0,1] learned scorer falsely favoring sidewalk (+y),
    # TOAD stays/drifts onto the sidewalk, whereas Ours attenuates planner trust and recovers on road!
    def corrupted_ood_scorer(trajs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(1.5 * (trajs[..., -1, 1] - 2.0))  # Bounded [0,1] scorer misled onto sidewalk

    safe_anchor_and_props = props.clone()
    out_toad = cem.optimize(
        proposals=safe_anchor_and_props,
        proposal_scores=pscores,
        sem_bev=sem_bev,
        bev_cfg=bev_cfg,
        u_plan=torch.tensor([0.70]),
        planner_scorer_fn=corrupted_ood_scorer,
        ablation_mode="toad",
        seed=0,
    )
    out_ours_vs_ood = cem.optimize(
        proposals=safe_anchor_and_props,
        proposal_scores=pscores,
        sem_bev=sem_bev,
        bev_cfg=bev_cfg,
        u_plan=torch.tensor([0.70]),
        planner_scorer_fn=corrupted_ood_scorer,
        ablation_mode="ours",
        seed=0,
    )
    e_toad = compute_semantic_bev_energies(out_toad["trajectory"].unsqueeze(1), sem_bev, bev_cfg)
    e_ours_ood = compute_semantic_bev_energies(out_ours_vs_ood["trajectory"].unsqueeze(1), sem_bev, bev_cfg)
    assert e_toad["e_sem_offroad"][0, 0].item() > 0.30
    assert e_ours_ood["e_sem_offroad"][0, 0].item() < 0.08


def test_cem_gate_protection_and_temporal_ec_anchor():
    bev_cfg = BEVConfig()
    sem_bev = _make_flat_road_and_sidewalk_bev(bev_cfg)
    H = 8
    xs = torch.linspace(4.0, 22.0, H)
    props = torch.zeros(2, 8, H, 3)
    for m in range(8):
        props[0, m, :, 0] = xs
        props[0, m, :, 1] = 4.6 + 0.1 * m  # Sample 0 is offroad, but gated OFF
        props[1, m, :, 0] = xs
        props[1, m, :, 1] = 4.6 + 0.1 * m  # Sample 1 is offroad, gated ON
    pscores = torch.tensor([[0.90] + [0.50] * 7, [0.40] + [0.30] * 7])

    # Previous frame plan sits comfortably on road at y = -0.8
    prev_plan = torch.zeros(2, H, 3)
    prev_plan[:, :, 0] = xs
    prev_plan[:, :, 1] = -0.8

    cem_no_ec = TrustModulatedCEMRecovery(RecoveryCEMConfig(num_iterations=5, num_samples=64, w_ec=0.0, init_std_lat=1.5))
    cem_with_ec = TrustModulatedCEMRecovery(RecoveryCEMConfig(num_iterations=5, num_samples=64, w_ec=2.0, init_std_lat=1.5))

    gate_mask = torch.tensor([False, True])
    res_no_ec = cem_no_ec.optimize(
        props, pscores, sem_bev.expand(2, -1, -1, -1), bev_cfg,
        gate_mask=gate_mask, prev_traj_in_curr_ego=prev_plan, ablation_mode="ours", seed=1,
    )
    res_ec = cem_with_ec.optimize(
        props, pscores, sem_bev.expand(2, -1, -1, -1), bev_cfg,
        gate_mask=gate_mask, prev_traj_in_curr_ego=prev_plan, ablation_mode="ours", seed=1,
    )

    # Gate=False sample must remain bit-exact identical to base proposal 0
    assert res_no_ec["intervened"][0].item() is False
    assert torch.equal(res_no_ec["trajectory"][0], props[0, 0])
    assert res_ec["intervened"][0].item() is False
    assert torch.equal(res_ec["trajectory"][0], props[0, 0])

    # Gate=True sample recovers onto road, and temporal EC anchor pulls closer to prev_plan
    assert res_ec["intervened"][1].item() is True
    ec_cost_with = compute_temporal_ec_cost(res_ec["trajectory"][1:2].unsqueeze(1), prev_plan[1:2]).item()
    ec_cost_without = compute_temporal_ec_cost(res_no_ec["trajectory"][1:2].unsqueeze(1), prev_plan[1:2]).item()
    assert ec_cost_with < ec_cost_without


def test_conformal_gate_uncertainty_modulation_blocks_confident_outlier():
    gate = SplitConformalGate(ConformalGateConfig(use_uncertainty_modulation=True, u_gate_center=0.20, u_gate_temp=0.05))
    u_cal = np.array([0.02, 0.10, 0.30, 0.60], dtype=np.float64)
    e_off_cal = np.array([0.1, 0.2, 0.8, 1.5], dtype=np.float64)
    e_obs_cal = np.array([0.05, 0.1, 0.4, 0.8], dtype=np.float64)
    gate.fit_normalizer(u_cal, e_off_cal, e_obs_cal)

    # Confident ID outlier (u_plan=0.01, high e_offroad=3.0) vs uncertain OOD frame (u_plan=0.55, moderate e_offroad=1.2)
    r = gate.compute_risk_scores(
        u_plan=np.array([0.01, 0.55]),
        e_offroad=np.array([3.0, 1.2]),
        e_obs=np.array([0.0, 0.0]),
    )
    assert float(r[0]) < float(r[1])


def test_cem_trust_region_bounds_displacement():
    anchor = torch.zeros(1, 8, 3)
    anchor[0, :, 0] = torch.linspace(2.0, 16.0, 8)
    z = torch.full((1, 4, 6), 50.0)
    z[0, 1] = -50.0
    trajs = _apply_smooth_residual_basis(anchor, z, max_lon_dev=4.0, max_lat_dev=2.5)
    delta = trajs[0, :, :, :2] - anchor[0:1, :, :2]
    assert delta[..., 0].abs().max().item() <= 4.0 + 1e-5
    assert delta[..., 1].abs().max().item() <= 2.5 + 1e-5
