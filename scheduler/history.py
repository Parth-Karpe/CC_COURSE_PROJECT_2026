from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
LIVE_TELEMETRY_CSV = ROOT_DIR / "data" / "raw" / "live_telemetry_history.csv"

DEFAULT_HISTORY_WEIGHTS: dict[str, float] = {
    "w_24h": 0.50,
    "w_7d": 0.30,
    "w_30d": 0.20,
}

HISTORY_WINDOW_HOURS: dict[str, int] = {
    "24h": 24,
    "7d": 24 * 7,
    "30d": 24 * 30,
}

HISTORICAL_FEATURE_NAMES: list[str] = [
    "hist_gpu_util_pct",
    "hist_vram_pressure_ratio",
    "hist_power_w",
    "hist_temp_c",
    "hist_arrival_rate_hr",
    "hist_coloc_freq",
    "hist_interference_slowdown",
    "hist_availability_score",
]


def historical_feature_names() -> list[str]:
    """Return canonical ordered historical feature names."""
    return list(HISTORICAL_FEATURE_NAMES)


def extract_historical_feature_vector(summary: dict[str, Any] | None) -> list[float]:
    """Convert a per-GPU historical summary dict into the canonical 8-element vector."""
    if not summary:
        return [0.0, 0.0, 0.0, 35.0, 0.0, 0.0, 1.0, 1.0]
    w = summary.get("weighted") if "weighted" in summary else summary
    return [
        float(w.get("hist_gpu_util_pct", 0.0)),
        float(w.get("hist_vram_pressure_ratio", 0.0)),
        float(w.get("hist_power_w", 0.0)),
        float(w.get("hist_temp_c", 35.0)),
        float(w.get("hist_arrival_rate_hr", 0.0)),
        float(w.get("hist_coloc_freq", 0.0)),
        float(w.get("hist_interference_slowdown", 1.0)),
        float(w.get("hist_availability_score", 1.0)),
    ]


def parse_timestamp(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    s = str(raw).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _fnum(val: Any) -> float | None:
    if val in (None, "", "None", "none", "N/A", "[N/A]"):
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return float(ordered[idx])


def load_configured_weights(override: dict[str, float] | None = None) -> dict[str, float]:
    """Load and normalize 24h/7d/30d weights from override, env CC_HISTORY_WEIGHTS, or defaults."""
    raw = dict(DEFAULT_HISTORY_WEIGHTS)
    env_raw = os.environ.get("CC_HISTORY_WEIGHTS", "").strip()
    if env_raw:
        try:
            parsed = json.loads(env_raw)
            if isinstance(parsed, dict):
                for k in ("w_24h", "w_7d", "w_30d"):
                    if k in parsed:
                        raw[k] = max(0.0, float(parsed[k]))
        except Exception:
            pass
    if override:
        for k in ("w_24h", "w_7d", "w_30d"):
            if k in override:
                raw[k] = max(0.0, float(override[k]))
    tot = sum(raw.values())
    if tot <= 1e-9:
        return dict(DEFAULT_HISTORY_WEIGHTS)
    return {k: round(v / tot, 6) for k, v in raw.items()}


@dataclass
class _TelemetrySample:
    ts: datetime
    gpu_index: int
    util_pct: float | None
    mem_util_pct: float | None
    vram_used_mb: float | None
    vram_free_mb: float | None
    vram_total_mb: float
    power_w: float | None
    temp_c: float | None


@dataclass
class _RunRecord:
    ts: datetime
    gpu_index: int
    workload_type: str
    is_colocated: bool
    slowdown_ratio: float | None
    slo_violated: bool | None
    requested_vram_mb: float | None = None


class HistoricalTelemetryStore:
    """
    Causal multi-window (24h, 7d, 30d) historical GPU telemetry & interference feature store.

    Strictly enforces `record_ts < as_of` so no future information leaks into scheduling decisions.
    """

    LIVE_FIELDS = [
        "timestamp",
        "gpu_index",
        "utilization_pct",
        "mem_utilization_pct",
        "memory_used_mb",
        "memory_free_mb",
        "memory_total_mb",
        "power_w",
        "temperature_c",
    ]

    def __init__(
        self,
        root_dir: Path = ROOT_DIR,
        weights: dict[str, float] | None = None,
        live_csv_path: Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.live_csv_path = live_csv_path or (self.root_dir / "data" / "raw" / "live_telemetry_history.csv")
        self.weights = load_configured_weights(weights)
        self._lock = threading.Lock()
        self._telemetry: list[_TelemetrySample] = []
        self._runs: list[_RunRecord] = []
        self._source_counts: dict[str, int] = {}
        self.reload()

    def reload(self) -> dict[str, int]:
        telemetry: list[_TelemetrySample] = []
        runs: list[_RunRecord] = []
        counts: dict[str, int] = {}

        telem_files = [
            self.live_csv_path,
            self.root_dir / "data" / "raw" / "cc_telemetry.csv",
            self.root_dir / "results" / "campaign_2026_12_13" / "campaign_telemetry.csv",
            self.root_dir / "results" / "telemetry.csv",
        ]
        for path in telem_files:
            if not path.is_file():
                continue
            added = 0
            try:
                with path.open("r", newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        ts = parse_timestamp(row.get("timestamp"))
                        gidx = _fnum(row.get("gpu_index"))
                        if ts is None or gidx is None:
                            continue
                        used = _fnum(row.get("memory_used_mb"))
                        free = _fnum(row.get("memory_free_mb"))
                        total = _fnum(row.get("memory_total_mb"))
                        if total is None:
                            if used is not None and free is not None and (used + free) > 0:
                                total = used + free
                            else:
                                total = 24570.0
                        telemetry.append(
                            _TelemetrySample(
                                ts=ts,
                                gpu_index=int(gidx),
                                util_pct=_fnum(row.get("utilization_pct")),
                                mem_util_pct=_fnum(row.get("mem_utilization_pct")),
                                vram_used_mb=used,
                                vram_free_mb=free,
                                vram_total_mb=float(total),
                                power_w=_fnum(row.get("power_w")),
                                temp_c=_fnum(row.get("temperature_c")),
                            )
                        )
                        added += 1
                counts[str(path.relative_to(self.root_dir))] = added
            except OSError:
                continue

        # Load run records for arrival rate, co-location frequency, and historical slowdown.
        # Build slowdown lookup from processed dataset first (so raw runs can inherit slowdown if needed).
        slowdown_by_job: dict[str, float] = {}
        proc_path = self.root_dir / "data" / "processed" / "cc_dataset.csv"
        if proc_path.is_file():
            try:
                with proc_path.open("r", newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        jid = str(row.get("job_id") or "").strip()
                        sd = _fnum(row.get("p95_slowdown_ratio"))
                        if jid and sd is not None:
                            slowdown_by_job[jid] = sd
            except OSError:
                pass

        seen_job_ts: set[tuple[str, str]] = set()
        run_files = [
            self.root_dir / "data" / "raw" / "cc_runs.csv",
            self.root_dir / "results" / "campaign_2026_12_13" / "campaign_runs.csv",
            self.root_dir / "results" / "workload_executions.csv",
        ]
        for path in run_files:
            if not path.is_file():
                continue
            added = 0
            try:
                with path.open("r", newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        ts = parse_timestamp(row.get("timestamp"))
                        gidx = _fnum(row.get("gpu_id"))
                        if ts is None or gidx is None:
                            continue
                        jid = str(row.get("job_id") or "").strip()
                        dedup_key = (jid, ts.isoformat())
                        if jid and dedup_key in seen_job_ts:
                            continue
                        if jid:
                            seen_job_ts.add(dedup_key)
                        conc = _fnum(row.get("concurrent_count"))
                        is_coloc = bool(conc is not None and conc > 1.0)
                        sd = _fnum(row.get("p95_slowdown_ratio")) or slowdown_by_job.get(jid)
                        sv_raw = str(row.get("slo_violated") or "").strip().lower()
                        slo_viol = True if sv_raw == "true" else (False if sv_raw == "false" else None)
                        req_vram = _fnum(row.get("requested_vram_mb"))
                        runs.append(
                            _RunRecord(
                                ts=ts,
                                gpu_index=int(gidx),
                                workload_type=str(row.get("workload_type") or "matrix").strip().lower(),
                                is_colocated=is_coloc,
                                slowdown_ratio=sd,
                                slo_violated=slo_viol,
                                requested_vram_mb=req_vram,
                            )
                        )
                        added += 1
                counts[str(path.relative_to(self.root_dir))] = added
            except OSError:
                continue

        telemetry.sort(key=lambda s: s.ts)
        runs.sort(key=lambda r: r.ts)
        with self._lock:
            self._telemetry = telemetry
            self._runs = runs
            self._source_counts = counts
        return dict(counts)

    def record_live_telemetry(
        self,
        gpus: list[dict[str, Any]],
        timestamp: datetime | str | None = None,
    ) -> int:
        """Persist live GPU telemetry snapshot for future 24h/7d/30d causal history queries."""
        ts = parse_timestamp(timestamp) if timestamp is not None else datetime.now(timezone.utc)
        if ts is None:
            ts = datetime.now(timezone.utc)
        ts_iso = ts.isoformat(timespec="seconds")

        rows_to_write: list[dict[str, Any]] = []
        samples_to_add: list[_TelemetrySample] = []
        for g in gpus:
            gidx = g.get("index")
            if gidx is None:
                continue
            used = _fnum(g.get("memory_used_mb"))
            free = _fnum(g.get("memory_free_mb"))
            total = _fnum(g.get("memory_total_mb")) or 24570.0
            row = {
                "timestamp": ts_iso,
                "gpu_index": int(gidx),
                "utilization_pct": g.get("utilization"),
                "mem_utilization_pct": g.get("memory_utilization"),
                "memory_used_mb": used,
                "memory_free_mb": free,
                "memory_total_mb": total,
                "power_w": g.get("power_w"),
                "temperature_c": g.get("temperature_c"),
            }
            rows_to_write.append(row)
            samples_to_add.append(
                _TelemetrySample(
                    ts=ts,
                    gpu_index=int(gidx),
                    util_pct=_fnum(g.get("utilization")),
                    mem_util_pct=_fnum(g.get("memory_utilization")),
                    vram_used_mb=used,
                    vram_free_mb=free,
                    vram_total_mb=float(total),
                    power_w=_fnum(g.get("power_w")),
                    temp_c=_fnum(g.get("temperature_c")),
                )
            )

        if not rows_to_write:
            return 0

        with self._lock:
            self.live_csv_path.parent.mkdir(parents=True, exist_ok=True)
            new_file = not self.live_csv_path.exists() or self.live_csv_path.stat().st_size == 0
            with self.live_csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.LIVE_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerows(rows_to_write)
            self._telemetry.extend(samples_to_add)
            if len(self._telemetry) > 50000:
                self._telemetry = self._telemetry[-40000:]
        return len(rows_to_write)

    def record_completed_run(
        self,
        gpu_index: int,
        workload_type: str,
        is_colocated: bool = False,
        slowdown_ratio: float | None = None,
        slo_violated: bool | None = None,
        timestamp: datetime | str | None = None,
        requested_vram_mb: float | None = None,
    ) -> None:
        """Append a newly completed workload run into the in-memory causal history store."""
        ts = parse_timestamp(timestamp) if timestamp is not None else datetime.now(timezone.utc)
        if ts is None:
            ts = datetime.now(timezone.utc)
        rec = _RunRecord(
            ts=ts,
            gpu_index=int(gpu_index),
            workload_type=str(workload_type or "matrix").strip().lower(),
            is_colocated=bool(is_colocated),
            slowdown_ratio=float(slowdown_ratio) if slowdown_ratio is not None else None,
            slo_violated=slo_violated if slo_violated is not None else None,
            requested_vram_mb=_fnum(requested_vram_mb),
        )
        with self._lock:
            self._runs.append(rec)
            self._runs.sort(key=lambda r: r.ts)
            if len(self._runs) > 20000:
                self._runs = self._runs[-15000:]
            self._source_counts["runtime_executions"] = self._source_counts.get("runtime_executions", 0) + 1

    def _summarize_window(
        self,
        gpu_index: int,
        start_ts: datetime,
        end_ts: datetime,
        window_hours: int,
        telem_snapshot: list[_TelemetrySample],
        runs_snapshot: list[_RunRecord],
    ) -> dict[str, Any]:
        # Strict causal filter: start_ts <= ts < end_ts
        t_rows = [
            s for s in telem_snapshot
            if s.gpu_index == gpu_index and start_ts <= s.ts < end_ts
        ]
        r_rows = [
            r for r in runs_snapshot
            if r.gpu_index == gpu_index and start_ts <= r.ts < end_ts
        ]

        utils = [s.util_pct for s in t_rows if s.util_pct is not None]
        vram_ratios = [
            min(1.0, max(0.0, s.vram_used_mb / max(1.0, s.vram_total_mb)))
            for s in t_rows if s.vram_used_mb is not None
        ]
        mem_utils = [s.mem_util_pct for s in t_rows if s.mem_util_pct is not None]
        powers = [s.power_w for s in t_rows if s.power_w is not None]
        temps = [s.temp_c for s in t_rows if s.temp_c is not None]

        avail_flags = []
        for s in t_rows:
            u_ok = (s.util_pct is None) or (s.util_pct < 85.0)
            m_ok = (s.vram_free_mb is None) or (s.vram_free_mb >= 2048.0)
            avail_flags.append(1.0 if (u_ok and m_ok) else 0.0)

        coloc_count = sum(1 for r in r_rows if r.is_colocated)
        slowdowns = [r.slowdown_ratio for r in r_rows if r.slowdown_ratio is not None]
        slo_checks = [r.slo_violated for r in r_rows if r.slo_violated is not None]
        req_vrams = [r.requested_vram_mb for r in r_rows if r.requested_vram_mb is not None]
        cat_counts: dict[str, int] = {}
        for r in r_rows:
            wt = r.workload_type or "unknown"
            cat_counts[wt] = cat_counts.get(wt, 0) + 1
        cat_dist = dict(sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])))

        has_telem = len(t_rows) > 0
        has_runs = len(r_rows) > 0

        # Active span arrival rate avoids diluting short-lived bursts across 720h when only 1 day was sampled,
        # while still honoring window_hours upper bound.
        if r_rows:
            span_h = max(1.0, min(float(window_hours), (end_ts - min(r.ts for r in r_rows)).total_seconds() / 3600.0))
            arrival_rate_hr = len(r_rows) / span_h
        else:
            arrival_rate_hr = 0.0

        return {
            "window_hours": window_hours,
            "available": bool(has_telem or has_runs),
            "telemetry_samples": len(t_rows),
            "run_count": len(r_rows),
            "mean_gpu_util_pct": round(sum(utils) / len(utils), 3) if utils else None,
            "p95_gpu_util_pct": round(_percentile(utils, 0.95), 3) if utils else None,
            "mean_vram_pressure_ratio": round(sum(vram_ratios) / len(vram_ratios), 4) if vram_ratios else None,
            "mean_mem_util_pct": round(sum(mem_utils) / len(mem_utils), 3) if mem_utils else None,
            "mean_power_w": round(sum(powers) / len(powers), 3) if powers else None,
            "mean_temp_c": round(sum(temps) / len(temps), 2) if temps else None,
            "max_temp_c": round(max(temps), 2) if temps else None,
            "arrival_rate_per_hour": round(arrival_rate_hr, 4) if has_runs else None,
            "colocation_frequency": round(coloc_count / len(r_rows), 4) if has_runs else None,
            "mean_historical_slowdown": round(sum(slowdowns) / len(slowdowns), 4) if slowdowns else None,
            "slo_violation_rate": round(sum(1 for x in slo_checks if x) / len(slo_checks), 4) if slo_checks else None,
            "availability_ratio": round(sum(avail_flags) / len(avail_flags), 4) if avail_flags else None,
            "workload_category_distribution": cat_dist,
            "mean_requested_vram_mb": round(sum(req_vrams) / len(req_vrams), 2) if req_vrams else None,
        }

    def extract_gpu_history(
        self,
        gpu_index: int,
        as_of: datetime | str | None = None,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Extract causal 24h/7d/30d features and weighted composite for a single GPU."""
        cutoff = parse_timestamp(as_of) if as_of is not None else datetime.now(timezone.utc)
        if cutoff is None:
            cutoff = datetime.now(timezone.utc)
        cfg_weights = load_configured_weights(weights) if weights else dict(self.weights)

        with self._lock:
            telem_snap = list(self._telemetry)
            runs_snap = list(self._runs)

        windows: dict[str, dict[str, Any]] = {}
        for label, hrs in HISTORY_WINDOW_HOURS.items():
            windows[label] = self._summarize_window(
                gpu_index=int(gpu_index),
                start_ts=cutoff - timedelta(hours=hrs),
                end_ts=cutoff,
                window_hours=hrs,
                telem_snapshot=telem_snap,
                runs_snapshot=runs_snap,
            )

        w_map = {"24h": cfg_weights["w_24h"], "7d": cfg_weights["w_7d"], "30d": cfg_weights["w_30d"]}
        missing = [lbl for lbl, w in windows.items() if not w["available"]]

        def weighted_metric(key: str, default_val: float) -> float:
            num = 0.0
            den = 0.0
            for lbl in ("24h", "7d", "30d"):
                val = windows[lbl].get(key)
                if val is not None and w_map[lbl] > 0:
                    num += w_map[lbl] * float(val)
                    den += w_map[lbl]
            return round(num / den, 4) if den > 1e-9 else float(default_val)

        if len(missing) == 0:
            hist_status = "full"
        elif len(missing) < 3:
            hist_status = "partial"
        else:
            hist_status = "fallback_default"

        effective_weights = {}
        avail_weight_sum = sum(w_map[lbl] for lbl in ("24h", "7d", "30d") if windows[lbl]["available"])
        for lbl in ("24h", "7d", "30d"):
            if windows[lbl]["available"] and avail_weight_sum > 1e-9:
                effective_weights[lbl] = round(w_map[lbl] / avail_weight_sum, 4)
            else:
                effective_weights[lbl] = 0.0

        weighted = {
            "hist_gpu_util_pct": weighted_metric("mean_gpu_util_pct", 0.0),
            "hist_vram_pressure_ratio": weighted_metric("mean_vram_pressure_ratio", 0.0),
            "hist_power_w": weighted_metric("mean_power_w", 0.0),
            "hist_temp_c": weighted_metric("mean_temp_c", 35.0),
            "hist_arrival_rate_hr": weighted_metric("arrival_rate_per_hour", 0.0),
            "hist_coloc_freq": weighted_metric("colocation_frequency", 0.0),
            "hist_interference_slowdown": weighted_metric("mean_historical_slowdown", 1.0),
            "hist_availability_score": weighted_metric("availability_ratio", 1.0),
            "hist_slo_violation_rate": weighted_metric("slo_violation_rate", 0.0),
            "hist_mean_requested_vram_mb": weighted_metric("mean_requested_vram_mb", 0.0),
        }
        category_distribution = dict(windows.get("30d", {}).get("workload_category_distribution") or {})

        return {
            "gpu_index": int(gpu_index),
            "as_of": cutoff.isoformat(timespec="seconds"),
            "configured_weights": cfg_weights,
            "effective_weights": effective_weights,
            "history_status": hist_status,
            "missing_windows": missing,
            "windows": windows,
            "weighted": weighted,
            "category_distribution": category_distribution,
        }

    def extract_cluster_history(
        self,
        gpu_indices: list[int] | None = None,
        as_of: datetime | str | None = None,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        cutoff = parse_timestamp(as_of) if as_of is not None else datetime.now(timezone.utc)
        if cutoff is None:
            cutoff = datetime.now(timezone.utc)
        if not gpu_indices:
            with self._lock:
                found = sorted({s.gpu_index for s in self._telemetry} | {r.gpu_index for r in self._runs})
            gpu_indices = found or [0, 1]

        per_gpu = {
            str(g): self.extract_gpu_history(g, as_of=cutoff, weights=weights)
            for g in gpu_indices
        }
        return {
            "as_of": cutoff.isoformat(timespec="seconds"),
            "configured_weights": load_configured_weights(weights) if weights else dict(self.weights),
            "source_counts": dict(self._source_counts),
            "total_telemetry_samples": len(self._telemetry),
            "total_run_records": len(self._runs),
            "gpus": per_gpu,
        }

    @staticmethod
    def _compute_hist_risk_score(w_hist: dict[str, Any]) -> float:
        return round(
            max(
                0.0,
                min(
                    0.25,
                    0.08 * max(0.0, float(w_hist.get("hist_interference_slowdown", 1.0)) - 1.0)
                    + 0.06 * (1.0 - float(w_hist.get("hist_availability_score", 1.0)))
                    + 0.04 * float(w_hist.get("hist_coloc_freq", 0.0)),
                ),
            ),
            5,
        )

    def evaluate_weight_strategies(self) -> dict[str, Any]:
        """
        Evaluate experimental weighting presets causally across historical runs with measured slowdowns.
        For each run at timestamp t, compute weighted historical slowdown strictly before t.
        """
        presets = {
            "recent_only_100_0_0": {"w_24h": 1.00, "w_7d": 0.00, "w_30d": 0.00},
            "weekly_only_0_100_0": {"w_24h": 0.00, "w_7d": 1.00, "w_30d": 0.00},
            "monthly_only_0_0_100": {"w_24h": 0.00, "w_7d": 0.00, "w_30d": 1.00},
            "balanced_50_30_20": {"w_24h": 0.50, "w_7d": 0.30, "w_30d": 0.20},
            "recency_70_20_10": {"w_24h": 0.70, "w_7d": 0.20, "w_30d": 0.10},
            "uniform_34_33_33": {"w_24h": 0.34, "w_7d": 0.33, "w_30d": 0.33},
        }
        with self._lock:
            target_runs = [r for r in self._runs if r.slowdown_ratio is not None]
            slo_runs = [r for r in self._runs if r.slo_violated is not None]

        if len(target_runs) < 5:
            return {"evaluated_runs": len(target_runs), "presets": {}}

        results: dict[str, Any] = {}
        for name, w_cfg in presets.items():
            abs_errs: list[float] = []
            sq_errs: list[float] = []
            risk_scores: list[float] = []
            history_hits = 0
            for r in target_runs:
                hist = self.extract_gpu_history(r.gpu_index, as_of=r.ts, weights=w_cfg)
                if hist["history_status"] != "fallback_default":
                    history_hits += 1
                w_hist = hist["weighted"]
                pred_sd = w_hist["hist_interference_slowdown"]
                err = pred_sd - float(r.slowdown_ratio)
                abs_errs.append(abs(err))
                sq_errs.append(err * err)
                risk_scores.append(self._compute_hist_risk_score(w_hist))

            slo_acc: float | None = None
            if slo_runs:
                correct = 0
                for r in slo_runs:
                    hist = self.extract_gpu_history(r.gpu_index, as_of=r.ts, weights=w_cfg)
                    w_hist = hist["weighted"]
                    pred_high_risk = (
                        float(w_hist.get("hist_slo_violation_rate", 0.0)) >= 0.25
                        or float(w_hist.get("hist_interference_slowdown", 1.0)) >= 1.5
                    )
                    if pred_high_risk == bool(r.slo_violated):
                        correct += 1
                slo_acc = round(correct / len(slo_runs), 4)

            n = len(target_runs)
            results[name] = {
                "weights": w_cfg,
                "evaluated_runs": n,
                "runs_with_prior_history": history_hits,
                "prior_slowdown_mae": round(sum(abs_errs) / n, 4),
                "prior_slowdown_rmse": round(math.sqrt(sum(sq_errs) / n), 4),
                "mean_risk_score": round(sum(risk_scores) / n, 5),
                "slo_risk_evaluated_runs": len(slo_runs),
                "slo_risk_detection_accuracy": slo_acc,
            }
        return {"evaluated_runs": len(target_runs), "presets": results}


if __name__ == "__main__":
    store = HistoricalTelemetryStore()
    print("=== Source Counts ===")
    print(json.dumps(store._source_counts, indent=2))
    print("=== Current Cluster History (24h/7d/30d, default 50/30/20) ===")
    print(json.dumps(store.extract_cluster_history(), indent=2))
    print("=== Causal Weight Sensitivity Evaluation ===")
    print(json.dumps(store.evaluate_weight_strategies(), indent=2))
