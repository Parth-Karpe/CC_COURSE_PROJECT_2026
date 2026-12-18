from __future__ import annotations

import math
from typing import Any


def finite_sample_quantile(values: list[float], alpha: float) -> float:
    """Exact split-conformal finite-sample (1 - alpha)(1 + 1/n) quantile."""
    n = len(values)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")
    ordered = sorted(values)
    level = min(1.0, max(0.0, (1.0 - alpha) * (1.0 + 1.0 / n)))
    idx = min(n - 1, max(0, math.ceil(level * n) - 1))
    return float(ordered[idx])


class SplitConformalCalibrator:
    """Locally weighted split conformal predictor using ensemble spread scaling."""

    def __init__(self, alpha: float = 0.10, min_scale: float = 0.05) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1).")
        self.alpha = float(alpha)
        self.min_scale = float(min_scale)
        self.q_standard: float = 0.0
        self.q_normalized: float = 0.0
        self.n_cal: int = 0

    def fit(
        self,
        y_cal: list[float],
        y_pred_cal: list[float],
        spread_cal: list[float] | None = None,
    ) -> "SplitConformalCalibrator":
        if not y_cal or len(y_cal) != len(y_pred_cal):
            raise ValueError("Calibration targets and predictions must have equal non-zero length.")
        self.n_cal = len(y_cal)
        raw_res = [abs(y - p) for y, p in zip(y_cal, y_pred_cal)]
        self.q_standard = finite_sample_quantile(raw_res, self.alpha)

        if spread_cal is not None:
            norm_res = [
                abs(y - p) / max(self.min_scale, s)
                for y, p, s in zip(y_cal, y_pred_cal, spread_cal)
            ]
            self.q_normalized = finite_sample_quantile(norm_res, self.alpha)
        else:
            self.q_normalized = self.q_standard
        return self

    def predict_interval(
        self,
        y_pred: float,
        spread: float | None = None,
        telemetry_available: bool = True,
        lower_floor: float = 0.5,
    ) -> dict[str, Any]:
        """Produce point prediction, conformal interval, width, and uncertainty tier."""
        if spread is not None and self.q_normalized > 0:
            half_width = self.q_normalized * max(self.min_scale, float(spread))
            method = "locally_weighted_split_conformal"
        else:
            half_width = self.q_standard
            method = "standard_split_conformal"

        lo = max(lower_floor, float(y_pred) - half_width)
        hi = float(y_pred) + half_width
        width = hi - lo
        rel_width = width / max(0.1, float(y_pred))

        if not telemetry_available or rel_width > 0.75:
            tier = "HIGH"
        elif rel_width > 0.35:
            tier = "MODERATE"
        else:
            tier = "LOW"

        return {
            "point_pred": round(float(y_pred), 5),
            "lower": round(lo, 5),
            "upper": round(hi, 5),
            "half_width": round(half_width, 5),
            "width": round(width, 5),
            "relative_width": round(rel_width, 4),
            "target_coverage": round(1.0 - self.alpha, 3),
            "uncertainty_tier": tier,
            "method": method,
        }

    def evaluate_coverage(
        self,
        y_true: list[float],
        y_pred: list[float],
        spread: list[float] | None = None,
        regimes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate empirical coverage, interval width, and subgroup calibration."""
        if not y_true:
            return {"count": 0, "empirical_coverage": None, "mean_width": None}

        covered_norm = 0
        covered_std = 0
        widths_norm: list[float] = []
        widths_std: list[float] = []
        subgroup: dict[str, dict[str, Any]] = {}

        for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
            sp = spread[i] if spread is not None else None
            iv_n = self.predict_interval(yp, sp)
            iv_s = self.predict_interval(yp, None)
            hit_n = iv_n["lower"] <= yt <= iv_n["upper"]
            hit_s = iv_s["lower"] <= yt <= iv_s["upper"]
            covered_norm += int(hit_n)
            covered_std += int(hit_s)
            widths_norm.append(iv_n["width"])
            widths_std.append(iv_s["width"])

            if regimes is not None:
                reg = str(regimes[i])
                bucket = subgroup.setdefault(reg, {"count": 0, "hits": 0, "widths": []})
                bucket["count"] += 1
                bucket["hits"] += int(hit_n)
                bucket["widths"].append(iv_n["width"])

        n = len(y_true)
        subgroup_summary = {
            reg: {
                "count": b["count"],
                "empirical_coverage": round(b["hits"] / b["count"], 4),
                "mean_width": round(sum(b["widths"]) / b["count"], 4),
            }
            for reg, b in sorted(subgroup.items())
        }
        return {
            "count": n,
            "target_coverage": round(1.0 - self.alpha, 3),
            "empirical_coverage": round(covered_norm / n, 4),
            "mean_width": round(sum(widths_norm) / n, 4),
            "standard_conformal_coverage": round(covered_std / n, 4),
            "standard_conformal_mean_width": round(sum(widths_std) / n, 4),
            "subgroups": subgroup_summary,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "min_scale": self.min_scale,
            "q_standard": self.q_standard,
            "q_normalized": self.q_normalized,
            "n_cal": self.n_cal,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SplitConformalCalibrator":
        obj = cls(
            alpha=float(data.get("alpha", 0.10)),
            min_scale=float(data.get("min_scale", 0.05)),
        )
        obj.q_standard = float(data.get("q_standard", 0.0))
        obj.q_normalized = float(data.get("q_normalized", 0.0))
        obj.n_cal = int(data.get("n_cal", 0))
        return obj
