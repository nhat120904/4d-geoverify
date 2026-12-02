"""Split Conformal Risk Control (CRC) intervention gate for selective trajectory recovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np


@dataclass
class ConformalGateConfig:
    """Configuration for standardized multi-signal risk scoring and CRC calibration."""

    w_plan: float = 0.40
    w_offroad: float = 0.35
    w_obs: float = 0.25
    alpha: float = 0.05
    loss_upper_bound: float = 1.0
    use_uncertainty_modulation: bool = True
    u_gate_center: float = 0.20
    u_gate_temp: float = 0.05


@dataclass
class ConformalCalibrationResult:
    """Summary of calibrated finite-sample Conformal Risk Control threshold."""

    lambda_hat: float
    alpha: float
    n_cal: int
    empirical_risk: float
    finite_sample_bound: float
    trigger_rate: float
    unit: str


class SplitConformalGate:
    """Split Conformal Risk Control gate (Angelopoulos et al., ICLR 2024).

    Calibrates threshold lambda_hat such that expected regret E[L_{n+1}(lambda_hat)] <= alpha
    under any bounded loss in [0, B] that is monotone non-increasing in threshold lambda.
    """

    def __init__(self, cfg: Optional[ConformalGateConfig] = None) -> None:
        self.cfg = cfg or ConformalGateConfig()
        self.means: Dict[str, float] = {"u_plan": 0.0, "e_offroad": 0.0, "e_obs": 0.0}
        self.stds: Dict[str, float] = {"u_plan": 1.0, "e_offroad": 1.0, "e_obs": 1.0}
        self.lambda_hat: float = float("inf")
        self.last_calibration: Optional[ConformalCalibrationResult] = None

    def fit_normalizer(
        self,
        u_plan: np.ndarray,
        e_offroad: np.ndarray,
        e_obs: np.ndarray,
    ) -> None:
        """Fit z-score normalization statistics strictly on the calibration/train split."""
        for name, arr in (("u_plan", u_plan), ("e_offroad", e_offroad), ("e_obs", e_obs)):
            a = np.asarray(arr, dtype=np.float64)
            self.means[name] = float(a.mean()) if a.size > 0 else 0.0
            sd = float(a.std()) if a.size > 0 else 1.0
            self.stds[name] = sd if sd > 1e-6 else 1.0

    def compute_risk_scores(
        self,
        u_plan: np.ndarray,
        e_offroad: np.ndarray,
        e_obs: np.ndarray,
    ) -> np.ndarray:
        """Compute standardized composite nonconformity risk score r(x)."""
        u_arr = np.asarray(u_plan, dtype=np.float64)
        z_plan = (u_arr - self.means["u_plan"]) / self.stds["u_plan"]
        z_off = (np.asarray(e_offroad, dtype=np.float64) - self.means["e_offroad"]) / self.stds["e_offroad"]
        z_obs = (np.asarray(e_obs, dtype=np.float64) - self.means["e_obs"]) / self.stds["e_obs"]
        if self.cfg.use_uncertainty_modulation:
            # Suppress monocular 3D outliers on confident in-distribution frames while staying monotone in (u_plan, e_off, e_obs).
            logit = np.clip((u_arr - float(self.cfg.u_gate_center)) / max(float(self.cfg.u_gate_temp), 1e-4), -30.0, 30.0)
            g = 1.0 / (1.0 + np.exp(-logit))
            return float(self.cfg.w_plan) * z_plan + g * (
                float(self.cfg.w_offroad) * np.maximum(0.0, z_off)
                + float(self.cfg.w_obs) * np.maximum(0.0, z_obs)
            )
        return (
            float(self.cfg.w_plan) * z_plan
            + float(self.cfg.w_offroad) * z_off
            + float(self.cfg.w_obs) * z_obs
        )

    def calibrate(
        self,
        risk_scores: np.ndarray,
        per_sample_loss_if_triggered: np.ndarray,
        alpha: Optional[float] = None,
        loss_upper_bound: Optional[float] = None,
        log_ids: Optional[Sequence[Any]] = None,
    ) -> ConformalCalibrationResult:
        """Select smallest threshold lambda_hat achieving finite-sample risk <= alpha."""
        r = np.asarray(risk_scores, dtype=np.float64)
        losses = np.asarray(per_sample_loss_if_triggered, dtype=np.float64)
        if r.shape != losses.shape or r.ndim != 1 or r.size == 0:
            raise ValueError("risk_scores and per_sample_loss_if_triggered must be non-empty 1D arrays of equal length")

        b_max = float(self.cfg.loss_upper_bound if loss_upper_bound is None else loss_upper_bound)
        if b_max <= 0.0:
            raise ValueError(f"loss_upper_bound must be positive, got {b_max}")
        if np.any(losses < -1e-9) or np.any(losses > b_max + 1e-9):
            raise ValueError(f"Calibration losses must lie within [0, {b_max}]")
        losses = np.clip(losses, 0.0, b_max)

        target_alpha = float(self.cfg.alpha if alpha is None else alpha)

        if log_ids is None:
            unit = "token"
            u_count = int(r.size)
            # Sort descending by risk score so suffix/prefix sums give O(N log N) evaluation over unique lambdas
            order = np.argsort(-r, kind="mergesort")
            r_desc = r[order]
            l_desc = losses[order]
            cum_loss = np.cumsum(l_desc)

            # A candidate threshold lam = uniq_desc[k] triggers strictly all i with r_i > lam
            # Evaluating unique values in ascending order starting from min(r) -> inf
            uniq_asc = np.unique(r)
            candidates: list[float] = [float(uniq_asc[0] - 1e-9)] + [float(x) for x in uniq_asc] + [float("inf")]

            best_lam = float("inf")
            best_sum = 0.0
            best_trig_cnt = 0
            # Map each candidate threshold using searchsorted on ascending array
            r_asc = r_desc[::-1]
            l_asc = l_desc[::-1]
            suffix_asc = np.cumsum(l_asc[::-1])[::-1]
            for lam in candidates:
                idx = int(np.searchsorted(r_asc, lam, side="right"))
                trig_cnt = int(r.size - idx)
                sum_l = float(suffix_asc[idx]) if idx < r.size else 0.0
                if (sum_l + b_max) / float(u_count + 1) <= target_alpha + 1e-12:
                    best_lam = float(lam)
                    best_sum = sum_l
                    best_trig_cnt = trig_cnt
                    break

            emp_risk = best_sum / float(u_count)
            fin_bound = (best_sum + b_max) / float(u_count + 1)
            trig_rate = best_trig_cnt / float(r.size)
        else:
            unit = "log"
            logs_arr = np.asarray(list(log_ids), dtype=object)
            if logs_arr.shape[0] != r.shape[0]:
                raise ValueError("log_ids must have the same length as risk_scores")
            uniq_logs = list(dict.fromkeys(logs_arr.tolist()))
            u_count = len(uniq_logs)
            log_masks = [logs_arr == lid for lid in uniq_logs]

            uniq_asc = np.unique(r)
            candidates = [float(uniq_asc[0] - 1e-9)] + [float(x) for x in uniq_asc] + [float("inf")]
            best_lam = float("inf")
            best_sum = 0.0
            best_trig_cnt = 0
            for lam in candidates:
                trig = r > lam
                sum_g = 0.0
                for m in log_masks:
                    sum_g += float((losses[m] * trig[m]).mean())
                if (sum_g + b_max) / float(u_count + 1) <= target_alpha + 1e-12:
                    best_lam = float(lam)
                    best_sum = sum_g
                    best_trig_cnt = int(trig.sum())
                    break

            emp_risk = best_sum / float(u_count)
            fin_bound = (best_sum + b_max) / float(u_count + 1)
            trig_rate = best_trig_cnt / float(r.size)

        self.lambda_hat = best_lam
        res = ConformalCalibrationResult(
            lambda_hat=best_lam,
            alpha=target_alpha,
            n_cal=u_count,
            empirical_risk=float(emp_risk),
            finite_sample_bound=float(fin_bound),
            trigger_rate=float(trig_rate),
            unit=unit,
        )
        self.last_calibration = res
        return res

    def should_intervene(self, risk_scores: np.ndarray) -> np.ndarray:
        """Return boolean mask selecting frames whose risk strictly exceeds calibrated lambda_hat."""
        return np.asarray(risk_scores, dtype=np.float64) > float(self.lambda_hat)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "means": dict(self.means),
            "stds": dict(self.stds),
            "lambda_hat": float(self.lambda_hat),
            "last_calibration": asdict(self.last_calibration) if self.last_calibration is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SplitConformalGate":
        gate = cls(ConformalGateConfig(**payload["cfg"]))
        gate.means = {k: float(v) for k, v in payload["means"].items()}
        gate.stds = {k: float(v) for k, v in payload["stds"].items()}
        gate.lambda_hat = float(payload["lambda_hat"])
        lc = payload.get("last_calibration")
        gate.last_calibration = ConformalCalibrationResult(**lc) if lc is not None else None
        return gate
