from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def compute_regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R^2 on aligned numeric lists."""
    n = len(y_true)
    if n == 0:
        return {"count": 0, "mae": 0.0, "rmse": 0.0, "mape_pct": 0.0, "r2": 0.0}
    errs = [p - y for y, p in zip(y_true, y_pred)]
    abs_errs = [abs(e) for e in errs]
    sq_errs = [e * e for e in errs]
    mape_vals = [abs(e) / max(1e-6, abs(y)) * 100.0 for y, e in zip(y_true, errs)]
    y_mean = _mean(y_true)
    ss_tot = sum((y - y_mean) ** 2 for y in y_true)
    ss_res = sum(sq_errs)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "count": n,
        "mae": round(_mean(abs_errs), 5),
        "rmse": round(math.sqrt(_mean(sq_errs)), 5),
        "mape_pct": round(_mean(mape_vals), 3),
        "r2": round(r2, 5),
    }


class HeuristicSlowdownBaseline:
    """Zero-ML baseline: predicts 1.0 when isolated, mean training slowdown when co-located."""

    name = "heuristic_baseline"

    def __init__(self) -> None:
        self.colocated_mean: float = 1.0

    def fit(self, X: list[list[float]], y: list[float], feat_names: list[str]) -> "HeuristicSlowdownBaseline":
        idx = feat_names.index("is_colocated") if "is_colocated" in feat_names else None
        if idx is None:
            self.colocated_mean = _mean(y) or 1.0
        else:
            colo = [yi for xi, yi in zip(X, y) if xi[idx] >= 0.5]
            self.colocated_mean = _mean(colo) if colo else (_mean(y) or 1.0)
        return self

    def predict(self, X: list[list[float]], feat_names: list[str] | None = None) -> list[float]:
        if not X:
            return []
        if feat_names and "is_colocated" in feat_names:
            idx = feat_names.index("is_colocated")
            return [self.colocated_mean if row[idx] >= 0.5 else 1.0 for row in X]
        return [
            self.colocated_mean if row[19 if len(row) > 19 else 17] >= 0.5 else 1.0
            for row in X
        ]

    def get_params(self) -> dict[str, Any]:
        return {"type": self.name}

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.name, "colocated_mean": self.colocated_mean}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeuristicSlowdownBaseline":
        obj = cls()
        obj.colocated_mean = float(data.get("colocated_mean", 1.0))
        return obj


class RidgeRegressor:
    """Standardized L2-regularized multivariate linear regression in pure Python."""

    name = "ridge_regression"

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = float(alpha)
        self.means: list[float] = []
        self.stds: list[float] = []
        self.weights: list[float] = []
        self.bias: float = 1.0

    @staticmethod
    def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
        n = len(b)
        aug = [row[:] + [b[i]] for i, row in enumerate(A)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            denom = aug[col][col]
            if abs(denom) < 1e-12:
                continue
            for j in range(col, n + 1):
                aug[col][j] /= denom
            for r in range(n):
                if r == col:
                    continue
                factor = aug[r][col]
                if factor != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= factor * aug[col][j]
        return [aug[i][n] for i in range(n)]

    def fit(self, X: list[list[float]], y: list[float]) -> "RidgeRegressor":
        n = len(X)
        d = len(X[0])
        self.means = [_mean([row[j] for row in X]) for j in range(d)]
        self.stds = [max(1e-6, _std([row[j] for row in X])) for j in range(d)]
        self.bias = _mean(y)

        Z = [[(row[j] - self.means[j]) / self.stds[j] for j in range(d)] for row in X]
        yc = [yi - self.bias for yi in y]

        ZtZ = [[0.0] * d for _ in range(d)]
        Zty = [0.0] * d
        for row, yi in zip(Z, yc):
            for i in range(d):
                Zty[i] += row[i] * yi
                for j in range(d):
                    ZtZ[i][j] += row[i] * row[j]
        for i in range(d):
            ZtZ[i][i] += self.alpha

        self.weights = self._solve_linear(ZtZ, Zty)
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        preds: list[float] = []
        for row in X:
            s = self.bias
            for j, val in enumerate(row):
                z = (val - self.means[j]) / self.stds[j]
                s += self.weights[j] * z
            preds.append(max(0.5, s))
        return preds

    def get_params(self) -> dict[str, Any]:
        return {"type": self.name, "alpha": self.alpha}

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "alpha": self.alpha,
            "means": self.means,
            "stds": self.stds,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RidgeRegressor":
        obj = cls(alpha=float(data.get("alpha", 5.0)))
        obj.means = [float(v) for v in data["means"]]
        obj.stds = [float(v) for v in data["stds"]]
        obj.weights = [float(v) for v in data["weights"]]
        obj.bias = float(data["bias"])
        return obj


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float = 0.0
    feature_idx: int = -1
    threshold: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None

    def predict_one(self, row: list[float]) -> float:
        node = self
        while not node.is_leaf:
            if row[node.feature_idx] <= node.threshold:
                node = node.left  # type: ignore[assignment]
            else:
                node = node.right  # type: ignore[assignment]
        return node.value

    def to_dict(self) -> dict[str, Any]:
        if self.is_leaf:
            return {"leaf": True, "val": round(self.value, 6)}
        return {
            "leaf": False,
            "f": self.feature_idx,
            "t": round(self.threshold, 6),
            "l": self.left.to_dict() if self.left else None,
            "r": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_TreeNode":
        if d.get("leaf"):
            return cls(is_leaf=True, value=float(d["val"]))
        return cls(
            is_leaf=False,
            feature_idx=int(d["f"]),
            threshold=float(d["t"]),
            left=cls.from_dict(d["l"]),
            right=cls.from_dict(d["r"]),
        )


class RandomForestRegressor:
    """Deterministic CART regression forest in pure Python with ensemble variance output."""

    name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 45,
        max_depth: int = 6,
        min_samples_leaf: int = 3,
        feature_fraction: float = 0.65,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.feature_fraction = feature_fraction
        self.seed = seed
        self.trees: list[_TreeNode] = []
        self.feature_importances: dict[str, float] = {}

    def _build_tree(
        self,
        X: list[list[float]],
        y: list[float],
        indices: list[int],
        depth: int,
        rng: random.Random,
        gain_acc: list[float],
    ) -> _TreeNode:
        vals = [y[i] for i in indices]
        mean_val = _mean(vals)
        if depth >= self.max_depth or len(indices) < 2 * self.min_samples_leaf:
            return _TreeNode(is_leaf=True, value=mean_val)
        if max(vals) - min(vals) < 1e-8:
            return _TreeNode(is_leaf=True, value=mean_val)

        d = len(X[0])
        m_try = max(1, int(round(d * self.feature_fraction)))
        all_feats = list(range(d))
        rng.shuffle(all_feats)
        cand_feats = all_feats[: min(d, m_try)]
        fallback_feats = all_feats[min(d, m_try) :]

        n = len(indices)
        total_sum = sum(vals)
        total_sq = sum(v * v for v in vals)
        parent_sse = total_sq - (total_sum * total_sum) / n

        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0
        best_left: list[int] = []
        best_right: list[int] = []

        def try_features(feat_list: list[int]) -> None:
            nonlocal best_gain, best_feat, best_thr, best_left, best_right
            for f in feat_list:
                paired = sorted(((X[i][f], i) for i in indices), key=lambda p: p[0])
                if paired[-1][0] <= paired[0][0] + 1e-12:
                    continue
                left_sum = 0.0
                left_cnt = 0
                for pos in range(n - 1):
                    val_f, idx_i = paired[pos]
                    yv = y[idx_i]
                    left_sum += yv
                    left_cnt += 1
                    next_f = paired[pos + 1][0]
                    if next_f <= val_f + 1e-12:
                        continue
                    if left_cnt < self.min_samples_leaf or (n - left_cnt) < self.min_samples_leaf:
                        continue
                    right_cnt = n - left_cnt
                    right_sum = total_sum - left_sum
                    # Maximizing (left_sum^2 / left_cnt + right_sum^2 / right_cnt) minimizes SSE
                    split_score = (left_sum * left_sum) / left_cnt + (right_sum * right_sum) / right_cnt
                    gain = split_score - (total_sum * total_sum) / n
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_feat = f
                        best_thr = 0.5 * (val_f + next_f)
                        best_left = [p[1] for p in paired[: pos + 1]]
                        best_right = [p[1] for p in paired[pos + 1 :]]

        try_features(cand_feats)
        if best_feat == -1 and fallback_feats:
            try_features(fallback_feats)

        if best_feat == -1 or best_gain <= 1e-9 or parent_sse <= 1e-12:
            return _TreeNode(is_leaf=True, value=mean_val)

        gain_acc[best_feat] += best_gain
        return _TreeNode(
            is_leaf=False,
            feature_idx=best_feat,
            threshold=best_thr,
            left=self._build_tree(X, y, best_left, depth + 1, rng, gain_acc),
            right=self._build_tree(X, y, best_right, depth + 1, rng, gain_acc),
        )

    def fit(self, X: list[list[float]], y: list[float], feat_names: list[str]) -> "RandomForestRegressor":
        rng = random.Random(self.seed)
        n = len(X)
        d = len(X[0])
        gain_acc = [0.0] * d
        self.trees = []
        for _ in range(self.n_estimators):
            boot = [rng.randrange(n) for _ in range(n)]
            tree = self._build_tree(X, y, boot, 0, rng, gain_acc)
            self.trees.append(tree)
        tot_gain = sum(gain_acc) or 1.0
        self.feature_importances = {
            fname: round(gain_acc[i] / tot_gain, 5)
            for i, fname in enumerate(feat_names)
        }
        return self

    def predict_with_spread(self, X: list[list[float]]) -> tuple[list[float], list[float]]:
        means: list[float] = []
        stds: list[float] = []
        for row in X:
            preds = [max(0.5, t.predict_one(row)) for t in self.trees]
            means.append(_mean(preds))
            stds.append(_std(preds))
        return means, stds

    def predict(self, X: list[list[float]]) -> list[float]:
        means, _ = self.predict_with_spread(X)
        return means

    def get_params(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "feature_fraction": self.feature_fraction,
            "seed": self.seed,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "feature_fraction": self.feature_fraction,
            "seed": self.seed,
            "feature_importances": self.feature_importances,
            "trees": [t.to_dict() for t in self.trees],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RandomForestRegressor":
        obj = cls(
            n_estimators=int(data.get("n_estimators", 45)),
            max_depth=int(data.get("max_depth", 6)),
            min_samples_leaf=int(data.get("min_samples_leaf", 3)),
            feature_fraction=float(data.get("feature_fraction", 0.65)),
            seed=int(data.get("seed", 42)),
        )
        obj.feature_importances = dict(data.get("feature_importances") or {})
        obj.trees = [_TreeNode.from_dict(td) for td in data.get("trees", [])]
        return obj


def stratified_group_split(
    rows: list[dict[str, Any]],
    group_key: str = "scenario_id",
    stratify_key: str = "regime",
    train_frac: float = 0.55,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split dataset by scenario group (preventing trial leakage across splits) stratified by regime."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = {}
    group_strata: dict[str, str] = {}
    for r in rows:
        gk = str(r[group_key])
        by_group.setdefault(gk, []).append(r)
        group_strata[gk] = str(r.get(stratify_key, "default"))

    strata_groups: dict[str, list[str]] = {}
    for gk, st in group_strata.items():
        strata_groups.setdefault(st, []).append(gk)

    train_groups: list[str] = []
    cal_groups: list[str] = []
    test_groups: list[str] = []

    for st, gks in sorted(strata_groups.items()):
        gks_shuffled = gks[:]
        rng.shuffle(gks_shuffled)
        m = len(gks_shuffled)
        if m == 1:
            train_groups.extend(gks_shuffled)
            continue
        if m == 2:
            train_groups.append(gks_shuffled[0])
            cal_groups.append(gks_shuffled[1])
            continue
        n_tr = max(1, int(round(m * train_frac)))
        n_cal = max(1, int(round(m * cal_frac)))
        if n_tr + n_cal >= m:
            n_tr = max(1, m - 2)
            n_cal = 1
        train_groups.extend(gks_shuffled[:n_tr])
        cal_groups.extend(gks_shuffled[n_tr : n_tr + n_cal])
        test_groups.extend(gks_shuffled[n_tr + n_cal :])

    tr_set, cal_set, te_set = set(train_groups), set(cal_groups), set(test_groups)
    train_rows = [r for r in rows if str(r[group_key]) in tr_set]
    cal_rows = [r for r in rows if str(r[group_key]) in cal_set]
    test_rows = [r for r in rows if str(r[group_key]) in te_set]
    return train_rows, cal_rows, test_rows


class GradientBoostedRegressor:
    """Pure-Python L2 Gradient Boosted Decision Trees for slowdown prediction."""

    name = "gradient_boosted_trees"

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_samples_leaf: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.seed = int(seed)
        self.init_val: float = 1.0
        self.trees: list[_TreeNode] = []
        self.feature_importances: dict[str, float] = {}

    def get_params(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "seed": self.seed,
        }

    def fit(self, X: list[list[float]], y: list[float], feat_names: list[str]) -> "GradientBoostedRegressor":
        n = len(X)
        d = len(X[0])
        self.init_val = _mean(y)
        preds = [self.init_val] * n
        gain_acc = [0.0] * d
        self.trees = []
        helper = RandomForestRegressor(
            n_estimators=1,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            feature_fraction=1.0,
            seed=self.seed,
        )
        rng = random.Random(self.seed)
        all_idx = list(range(n))
        for _ in range(self.n_estimators):
            residuals = [yi - pi for yi, pi in zip(y, preds)]
            tree = helper._build_tree(X, residuals, all_idx, 0, rng, gain_acc)
            self.trees.append(tree)
            for i in range(n):
                preds[i] += self.learning_rate * tree.predict_one(X[i])
        tot_gain = sum(gain_acc) or 1.0
        self.feature_importances = {
            fname: round(gain_acc[i] / tot_gain, 5)
            for i, fname in enumerate(feat_names)
        }
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        out: list[float] = []
        for row in X:
            s = self.init_val
            for t in self.trees:
                s += self.learning_rate * t.predict_one(row)
            out.append(max(0.5, s))
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "seed": self.seed,
            "init_val": self.init_val,
            "feature_importances": self.feature_importances,
            "trees": [t.to_dict() for t in self.trees],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientBoostedRegressor":
        obj = cls(
            n_estimators=int(data.get("n_estimators", 50)),
            learning_rate=float(data.get("learning_rate", 0.08)),
            max_depth=int(data.get("max_depth", 3)),
            min_samples_leaf=int(data.get("min_samples_leaf", 3)),
            seed=int(data.get("seed", 42)),
        )
        obj.init_val = float(data.get("init_val", 1.0))
        obj.feature_importances = dict(data.get("feature_importances") or {})
        obj.trees = [_TreeNode.from_dict(td) for td in data.get("trees", [])]
        return obj


def compute_latency_metrics(y_true_ms: list[float], y_pred_ms: list[float]) -> dict[str, Any]:
    """Compute latency-space MAE, RMSE, MAPE, R^2, and aligned actual-vs-predicted pairs."""
    base = compute_regression_metrics(y_true_ms, y_pred_ms)
    pairs = [
        {"actual_ms": round(float(yt), 4), "predicted_ms": round(float(yp), 4)}
        for yt, yp in zip(y_true_ms, y_pred_ms)
    ]
    return {
        "count": base["count"],
        "mae_ms": round(base["mae"], 4),
        "rmse_ms": round(base["rmse"], 4),
        "mape_pct": base["mape_pct"],
        "r2": base["r2"],
        "pairs": pairs,
    }
