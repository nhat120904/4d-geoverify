"""Calibrate ONLY the 3 positive scalar weights (lambda_obs, lambda_road, lambda_sem) on NAVSIM candidate EPDMS."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F


def calibrate_three_lambdas(
    base_scores: torch.Tensor,
    e_obs: torch.Tensor,
    e_road: torch.Tensor,
    delta_s_sem: torch.Tensor,
    target_epdms: torch.Tensor,
    init_lambdas: Tuple[float, float, float] = (2.0, 1.0, 0.5),
    steps: int = 300,
    lr: float = 0.05,
) -> Tuple[float, float, float]:
    """Optimize 3 positive weights via pairwise margin ranking against candidate EPDMS.

    All 4D forecaster and visual representations remain frozen (zero representation leakage).
    Args:
        base_scores, e_obs, e_road, delta_s_sem, target_epdms: (N, M) tensors
    Returns:
        (lambda_obs, lambda_road, lambda_sem)
    """
    device = base_scores.device
    raw_obs = torch.tensor(float(init_lambdas[0]), device=device, requires_grad=True)
    raw_road = torch.tensor(float(init_lambdas[1]), device=device, requires_grad=True)
    raw_sem = torch.tensor(float(init_lambdas[2]), device=device, requires_grad=True)
    opt = torch.optim.Adam([raw_obs, raw_road, raw_sem], lr=lr)

    for _ in range(steps):
        l_obs = F.softplus(raw_obs)
        l_road = F.softplus(raw_road)
        l_sem = F.softplus(raw_sem)
        pred = base_scores - l_obs * e_obs - l_road * e_road + l_sem * delta_s_sem

        # Pairwise ranking loss across candidate pairs (N, M, M)
        diff_tgt = target_epdms.unsqueeze(2) - target_epdms.unsqueeze(1)
        diff_pred = pred.unsqueeze(2) - pred.unsqueeze(1)
        valid_pairs = (diff_tgt > 0.02).to(pred.dtype)
        loss = (F.relu(0.1 - diff_pred) * valid_pairs).sum() / valid_pairs.sum().clamp(min=1.0)

        opt.zero_grad()
        loss.backward()
        opt.step()

    return (
        float(F.softplus(raw_obs).detach().item()),
        float(F.softplus(raw_road).detach().item()),
        float(F.softplus(raw_sem).detach().item()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate 3 energy weights on NAVSIM candidate EPDMS cache")
    parser.add_argument("--scores-cache", type=str, required=True, help=".pt file with base_scores, e_obs, e_road, delta_s_sem, epdms")
    parser.add_argument("--output-checkpoint", type=str, required=True)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()

    data = torch.load(args.scores_cache, map_location="cpu", weights_only=False)
    l_obs, l_road, l_sem = calibrate_three_lambdas(
        data["base_scores"].float(),
        data["e_obs"].float(),
        data["e_road"].float(),
        data["delta_s_sem"].float(),
        data["epdms"].float(),
        steps=args.steps,
    )
    print(f"[calibrate] Learned 3-parameter weights: lambda_obs={l_obs:.4f}, lambda_road={l_road:.4f}, lambda_sem={l_sem:.4f}")
    out_p = Path(args.output_checkpoint)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lambda_obs": l_obs, "lambda_road": l_road, "lambda_sem": l_sem}, out_p)


if __name__ == "__main__":
    main()
