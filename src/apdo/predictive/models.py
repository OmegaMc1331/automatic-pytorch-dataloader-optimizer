from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from apdo.config import LoaderConfig
from apdo.predictive.fingerprint import WorkloadFingerprint
from apdo.predictive.store import KnowledgeRecord

MODEL_SCHEMA_VERSION = "1.0"
PREDICTIVE_MODEL_KINDS = ("heuristic", "learned_ridge", "learned_gbdt", "hybrid")
MIN_LEARNED_WORKLOADS = 3
MIN_CALIBRATION_WORKLOADS = 5

FEATURE_NAMES = (
    "log_nw",
    "nw_ratio_cpu",
    "is_multiworker",
    "delta_multiworker",
    "delta_log_nw",
    "pin_memory",
    "pin_cuda",
    "persistent_workers",
    "persistent_multi_epoch",
    "prefetch_excess",
    "is_spawn",
    "is_cuda",
    "is_training",
    "is_amortized",
    "log_batch_latency_ms",
    "log_expected_batches",
    "log_batch_size",
    "coverage_ratio",
    "startup_fraction",
    "data_wait_fraction",
    "transfer_fraction",
    "latency_cv",
    "mw_x_log_latency",
    "mw_spawn_over_work",
)


@dataclass(frozen=True, slots=True)
class ModelPrediction:
    predicted_relative_throughput: float
    predicted_relative_throughput_low: float | None
    predicted_relative_throughput_high: float | None
    predicted_batch_latency_s: float | None
    estimated_trial_cost_s: float | None
    estimated_startup_s: float | None
    resource_pressure_risk: str
    model_source: str
    feature_distance: float | None
    reasons: tuple[str, ...]


def estimate_startup_overhead_s(fp: WorkloadFingerprint, config: LoaderConfig) -> float:
    if config.num_workers == 0:
        return 0.005
    is_spawn = (fp.multiprocessing_start_method or "spawn") == "spawn" or (fp.os_name == "windows")
    # Anchor to observed worker startup when baseline itself used multi-worker
    if (
        fp.baseline_config.num_workers > 0
        and fp.worker_startup_s is not None
        and fp.worker_startup_s > 0.05
    ):
        base_nw = fp.baseline_config.num_workers
        base_per_w = fp.worker_startup_s / (0.6 + 0.4 * base_nw)
        return max(0.02, base_per_w * (0.6 + 0.4 * config.num_workers))
    if is_spawn:
        return 0.9 + 0.32 * config.num_workers
    return 0.03 + 0.015 * config.num_workers


def estimate_resource_pressure_risk(
    fp: WorkloadFingerprint,
    config: LoaderConfig,
    *,
    max_ram_gb: float | None = None,
) -> tuple[str, str | None]:
    if config.num_workers == 0:
        if fp.memory_pressure_fraction is not None and fp.memory_pressure_fraction >= 0.92:
            return "moderate", "host memory pressure is already high"
        return "low", None

    is_spawn = (fp.multiprocessing_start_method or "spawn") == "spawn" or (fp.os_name == "windows")
    per_worker_bytes = (220 * 1024 * 1024) if is_spawn else (60 * 1024 * 1024)
    prefetch = config.prefetch_factor or 2
    batch_bytes = fp.observed_batch_bytes or ((fp.batch_size or 32) * 4096)
    queue_bytes = config.num_workers * prefetch * batch_bytes * (2 if config.pin_memory else 1)
    est_bytes = config.num_workers * per_worker_bytes + queue_bytes

    if max_ram_gb is not None and max_ram_gb > 0.0:
        limit_bytes = max_ram_gb * 1_000_000_000.0
        if est_bytes >= limit_bytes * 0.85:
            return "high", "estimated worker memory approaches max_ram_gb"
        if est_bytes >= limit_bytes * 0.50:
            return "moderate", "estimated worker memory uses a large share of max_ram_gb"

    if fp.available_memory_bytes is not None and fp.available_memory_bytes > 0:
        ratio = est_bytes / fp.available_memory_bytes
        if ratio >= 0.70:
            return "high", "estimated worker memory exceeds 70% of available host RAM"
        if ratio >= 0.35:
            return "moderate", "estimated worker memory exceeds 35% of available host RAM"

    eff_cpus = fp.effective_cpu_count or fp.cpu_count or 4
    if config.num_workers > eff_cpus:
        return "moderate", "num_workers exceeds effective CPU count"
    return "low", None


def _estimate_single_worker_batch_s(fp: WorkloadFingerprint) -> float:
    lat = fp.baseline_median_batch_latency_s
    if lat is None or not math.isfinite(lat) or lat <= 0.0:
        if fp.cpu_preprocessing_ms_per_batch is not None and fp.cpu_preprocessing_ms_per_batch > 0:
            lat = fp.cpu_preprocessing_ms_per_batch / 1000.0
        else:
            return 0.002
    if fp.baseline_config.num_workers > 0 and fp.benchmark_mode == "loader":
        # Approximate single-process batch latency when baseline ran with multiple workers
        eff_par = 1.0 + 0.55 * min(fp.baseline_config.num_workers, 6)
        return lat * eff_par if lat >= 0.0015 else lat
    return lat


def _effective_epoch_batches(fp: WorkloadFingerprint) -> int:
    if fp.full_epoch is False and fp.measured_batches is not None and fp.measured_batches >= 2:
        return fp.measured_batches
    if fp.expected_batches is not None and fp.expected_batches >= 2:
        return fp.expected_batches
    if fp.measured_batches is not None and fp.measured_batches >= 2:
        return fp.measured_batches
    if fp.dataset_size and fp.batch_size and fp.batch_size > 0:
        return max(2, fp.dataset_size // fp.batch_size)
    return 64


def _heuristic_single_score(
    fp: WorkloadFingerprint,
    config: LoaderConfig,
    *,
    selection_metric: str,
) -> tuple[float, float, float, list[str]]:
    """Return (score_relative_to_nw0, est_startup_s, est_epoch_work_s, reasons)."""
    reasons: list[str] = []
    eff_cpus = max(1, fp.effective_cpu_count or fp.cpu_count or 4)
    batches = _effective_epoch_batches(fp)
    epochs_horizon = fp.planned_epochs or fp.epochs or 1
    nw0_batch_s = _estimate_single_worker_batch_s(fp)
    nw0_epoch_work_s = max(1e-4, nw0_batch_s * batches)
    startup_s = estimate_startup_overhead_s(fp, config)
    is_spawn = (fp.multiprocessing_start_method or "spawn") == "spawn" or (fp.os_name == "windows")

    if config.num_workers == 0:
        steady_speedup = 1.0
        reasons.append("single-process avoids worker spawn and IPC overhead")
    else:
        # Parallelism benefit depends on per-batch CPU work vs IPC overhead
        batch_ms = nw0_batch_s * 1000.0
        ipc_ms = 0.35 if is_spawn else 0.12
        parallel_frac = 0.0
        if fp.stages_instrumented:
            cpu_share = (
                (fp.storage_share or 0.0) + (fp.decode_share or 0.0) + (fp.transform_share or 0.0)
            )
            parallel_frac = min(0.92, max(0.10, cpu_share))
        elif fp.bottleneck_classification in {
            "decode_bound",
            "transform_bound",
            "storage_bound",
            "data_loading_bound",
        }:
            parallel_frac = 0.85
        elif fp.bottleneck_classification == "worker_startup_bound":
            parallel_frac = 0.15 if batch_ms < 2.0 else 0.55
        elif fp.bottleneck_classification == "compute_bound":
            parallel_frac = 0.10
        else:
            # Smooth transition based on per-batch work vs IPC tax
            parallel_frac = batch_ms / (batch_ms + 3.5 * ipc_ms)
            parallel_frac = min(0.88, max(0.05, parallel_frac))

        eff_w = min(float(config.num_workers), float(eff_cpus) * 0.85)
        # Diminishing returns from worker contention + pickling/IPC serialization
        amdahl = 1.0 / ((1.0 - parallel_frac) + parallel_frac / max(1.0, eff_w**0.78))
        ipc_penalty = 1.0 + (ipc_ms / max(0.08, batch_ms)) * (0.25 + 0.05 * config.num_workers)
        oversub_penalty = 1.0 + 0.15 * max(0.0, config.num_workers - eff_cpus) / max(1.0, eff_cpus)
        steady_speedup = amdahl / (ipc_penalty * oversub_penalty)

        # Prefetch factor effect: helps jittery pipelines slightly, wastes RAM on smooth ones
        pf = config.prefetch_factor or 2
        tail_ratio = fp.baseline_tail_p95_p50_ratio or 1.2
        lat_cv = fp.baseline_latency_cv or 0.15
        if pf > 2:
            if tail_ratio >= 2.0 or lat_cv >= 0.35:
                steady_speedup *= 1.03
                reasons.append("higher prefetch_factor cushions observed batch latency jitter")
            else:
                steady_speedup *= 0.99

        if steady_speedup > 1.15:
            reasons.append(
                f"multi-worker parallelism ({config.num_workers}w) offsets per-batch CPU work"
            )
        elif steady_speedup < 0.95:
            reasons.append("IPC/worker overhead outweighs small per-batch CPU work")

    # Apply Amdahl cap in training mode using observed data_wait_fraction
    if fp.benchmark_mode == "training" and fp.data_wait_fraction is not None:
        dw = max(0.0, min(0.98, fp.data_wait_fraction))
        compute_frac = 1.0 - dw
        steady_speedup = 1.0 / max(1e-4, compute_frac + dw / max(0.1, steady_speedup))
        if dw <= 0.08 and config.num_workers > 0:
            reasons.append("low observed data-wait fraction limits training speedup from workers")

    # Pin memory effect on CUDA
    if config.pin_memory and fp.device_type == "cuda":
        t_frac = fp.transfer_fraction
        if t_frac is not None and t_frac >= 0.08:
            steady_speedup *= 1.0 + min(0.18, t_frac * 0.45)
            reasons.append("pin_memory accelerates non-trivial CUDA host-to-device transfer")
        elif fp.observed_batch_bytes is not None and fp.observed_batch_bytes >= 512 * 1024:
            steady_speedup *= 1.04
            reasons.append("pin_memory benefits larger CUDA tensor batches")
        else:
            steady_speedup *= 1.01
    elif config.pin_memory and fp.device_type != "cuda":
        steady_speedup *= 0.97

    # Persistent workers effect across epochs
    cand_epoch_work_s = nw0_epoch_work_s / max(0.05, steady_speedup)
    if config.num_workers > 0:
        if config.persistent_workers:
            if epochs_horizon >= 2:
                # Amortize startup across planned epochs
                effective_startup_per_ep = startup_s / float(epochs_horizon)
                reasons.append("persistent_workers amortizes worker startup across epochs")
            else:
                # Slight cleanup overhead on single-epoch runs
                effective_startup_per_ep = startup_s * 1.04
        else:
            effective_startup_per_ep = startup_s
    else:
        effective_startup_per_ep = startup_s

    if selection_metric == "amortized":
        nw0_total = nw0_epoch_work_s + 0.005
        cand_total = cand_epoch_work_s + effective_startup_per_ep
        score = nw0_total / max(1e-6, cand_total)
        if config.num_workers > 0 and effective_startup_per_ep > cand_epoch_work_s:
            reasons.append("worker startup dominates amortized epoch duration")
    else:
        # Sustained metric: slight tie-break penalty for extreme startup/complexity
        score = steady_speedup
        if config.num_workers > 0 and epochs_horizon >= 2 and config.persistent_workers:
            score *= 1.02

    return max(0.02, min(50.0, score)), startup_s, cand_epoch_work_s, reasons


class HeuristicRanker:
    """Deterministic profiler-informed heuristic performance ranker."""

    model_kind = "heuristic"

    def predict_one(
        self,
        fp: WorkloadFingerprint,
        config: LoaderConfig,
        *,
        selection_metric: str = "sustained",
        max_ram_gb: float | None = None,
    ) -> ModelPrediction:
        base_score, base_startup, base_work, _ = _heuristic_single_score(
            fp, fp.baseline_config, selection_metric=selection_metric
        )
        cand_score, cand_startup, cand_work, reasons = _heuristic_single_score(
            fp, config, selection_metric=selection_metric
        )
        rel_tp = max(0.02, min(50.0, cand_score / max(1e-6, base_score)))

        pred_lat: float | None = None
        if (
            fp.baseline_median_batch_latency_s is not None
            and fp.baseline_median_batch_latency_s > 0
        ):
            pred_lat = fp.baseline_median_batch_latency_s / rel_tp

        est_trial_cost: float | None = None
        base_wall = fp.first_epoch_wall_s
        if base_wall is not None and base_wall > 0.0:
            base_est_total = max(1e-4, base_startup + base_work)
            cand_est_total = max(1e-4, cand_startup + cand_work)
            est_trial_cost = max(0.01, base_wall * (cand_est_total / base_est_total))
        else:
            est_trial_cost = max(0.01, cand_startup + cand_work)

        risk, risk_note = estimate_resource_pressure_risk(fp, config, max_ram_gb=max_ram_gb)
        if risk_note:
            reasons.append(risk_note)
        if config == fp.baseline_config:
            rel_tp = 1.0
            reasons = ["matches baseline configuration (reference 1.00x)"]

        return ModelPrediction(
            predicted_relative_throughput=rel_tp,
            predicted_relative_throughput_low=None,
            predicted_relative_throughput_high=None,
            predicted_batch_latency_s=pred_lat,
            estimated_trial_cost_s=est_trial_cost,
            estimated_startup_s=cand_startup,
            resource_pressure_risk=risk,
            model_source="heuristic",
            feature_distance=None,
            reasons=tuple(dict.fromkeys(reasons)),
        )


def featurize_pair(
    fp: WorkloadFingerprint,
    config: LoaderConfig,
    *,
    selection_metric: str = "sustained",
) -> list[float]:
    eff_cpus = float(max(1, fp.effective_cpu_count or fp.cpu_count or 4))
    nw = float(config.num_workers)
    base_nw = float(fp.baseline_config.num_workers)
    is_mw = 1.0 if config.num_workers > 0 else 0.0
    base_is_mw = 1.0 if fp.baseline_config.num_workers > 0 else 0.0
    is_spawn = (
        1.0
        if ((fp.multiprocessing_start_method or "spawn") == "spawn" or fp.os_name == "windows")
        else 0.0
    )
    is_cuda = 1.0 if fp.device_type == "cuda" else 0.0
    is_training = 1.0 if fp.benchmark_mode == "training" else 0.0
    is_amortized = 1.0 if selection_metric == "amortized" else 0.0
    epochs_horizon = fp.planned_epochs or fp.epochs or 1
    multi_ep = 1.0 if epochs_horizon >= 2 else 0.0

    batch_lat_ms = (
        fp.baseline_median_batch_latency_s * 1000.0
        if fp.baseline_median_batch_latency_s is not None and fp.baseline_median_batch_latency_s > 0
        else (fp.cpu_preprocessing_ms_per_batch or 2.0)
    )
    exp_batches = float(_effective_epoch_batches(fp))
    batch_size = float(fp.batch_size or 32)
    cov = fp.coverage_ratio if fp.coverage_ratio is not None else (1.0 if fp.full_epoch else 0.5)
    startup_frac = fp.startup_and_teardown_fraction or 0.0
    dw_frac = (
        fp.data_wait_fraction
        if fp.data_wait_fraction is not None
        else (0.5 if is_training == 0.0 else 0.25)
    )
    tr_frac = fp.transfer_fraction or 0.0
    lat_cv = min(5.0, fp.baseline_latency_cv or 0.15)
    pf_excess = (
        math.log1p(max(0, (config.prefetch_factor or 2) - 2)) if config.num_workers > 0 else 0.0
    )
    epoch_work_s = max(0.01, (batch_lat_ms / 1000.0) * exp_batches)

    log_nw = math.log1p(nw)
    log_lat = math.log1p(max(0.0, batch_lat_ms))
    return [
        log_nw,
        nw / eff_cpus,
        is_mw,
        is_mw - base_is_mw,
        log_nw - math.log1p(base_nw),
        1.0 if config.pin_memory else 0.0,
        (1.0 if config.pin_memory else 0.0) * is_cuda,
        1.0 if config.persistent_workers else 0.0,
        (1.0 if config.persistent_workers else 0.0) * multi_ep,
        pf_excess,
        is_spawn,
        is_cuda,
        is_training,
        is_amortized,
        log_lat,
        math.log1p(exp_batches),
        math.log1p(batch_size),
        cov,
        startup_frac,
        dw_frac,
        tr_frac,
        lat_cv,
        is_mw * log_lat,
        (is_mw * (0.2 + is_spawn)) / max(0.05, math.log1p(epoch_work_s)),
    ]


def _record_target_rel_tp(rec: KnowledgeRecord, selection_metric: str) -> float | None:
    if rec.outcome != "succeeded":
        return None
    val = (
        rec.relative_amortized_throughput
        if selection_metric == "amortized"
        else rec.relative_sustained_throughput
    )
    if val is None or not math.isfinite(val) or val <= 0.0:
        return None
    return max(0.02, min(50.0, val))


def _record_target_cost_ratio(rec: KnowledgeRecord) -> float | None:
    if rec.outcome != "succeeded" or rec.trial_duration_s is None or rec.trial_duration_s <= 0.0:
        return None
    base_wall = rec.fingerprint.first_epoch_wall_s
    if base_wall is None or base_wall <= 0.0:
        return None
    ratio = rec.trial_duration_s / base_wall
    if not math.isfinite(ratio) or ratio <= 0.0:
        return None
    return max(0.02, min(100.0, ratio))


def _solve_ridge(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[float],
    *,
    l2_lambda: float = 4.0,
    sample_weights: Sequence[float] | None = None,
) -> tuple[float, list[float], list[float], list[float]]:
    """Standardize X and solve exact L2-regularized least squares via Cholesky."""
    n = len(x_rows)
    if n == 0:
        raise ValueError("cannot fit Ridge model on empty training set")
    d = len(x_rows[0])
    weights = list(sample_weights) if sample_weights is not None else [1.0] * n
    w_sum = sum(weights)
    if w_sum <= 0.0:
        weights = [1.0] * n
        w_sum = float(n)

    means = [0.0] * d
    for i, row in enumerate(x_rows):
        wi = weights[i]
        for j in range(d):
            means[j] += wi * row[j]
    means = [m / w_sum for m in means]

    stds = [0.0] * d
    for i, row in enumerate(x_rows):
        wi = weights[i]
        for j in range(d):
            diff = row[j] - means[j]
            stds[j] += wi * diff * diff
    stds = [math.sqrt(v / w_sum) if v > 1e-12 else 1.0 for v in stds]

    y_mean = sum(weights[i] * y_vals[i] for i in range(n)) / w_sum

    # Build A = X_std^T W X_std + lambda * I and b = X_std^T W (y - y_mean)
    a_mat = [[0.0] * d for _ in range(d)]
    b_vec = [0.0] * d
    for i, row in enumerate(x_rows):
        wi = weights[i]
        z = [(row[j] - means[j]) / stds[j] for j in range(d)]
        yi = y_vals[i] - y_mean
        for j in range(d):
            wj_z = wi * z[j]
            b_vec[j] += wj_z * yi
            a_row = a_mat[j]
            for k in range(j, d):
                a_row[k] += wj_z * z[k]
    for j in range(d):
        a_mat[j][j] += l2_lambda
        for k in range(j):
            a_mat[j][k] = a_mat[k][j]

    coef = _cholesky_solve(a_mat, b_vec)
    return y_mean, coef, means, stds


def _cholesky_solve(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    d = len(b_vec)
    l_mat = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            total = a_mat[i][j] - sum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            if i == j:
                l_mat[i][j] = math.sqrt(max(1e-12, total))
            else:
                l_mat[i][j] = total / l_mat[j][j]
    # Forward substitution L z = b
    z = [0.0] * d
    for i in range(d):
        z[i] = (b_vec[i] - sum(l_mat[i][k] * z[k] for k in range(i))) / l_mat[i][i]
    # Backward substitution L^T x = z
    x = [0.0] * d
    for i in range(d - 1, -1, -1):
        x[i] = (z[i] - sum(l_mat[k][i] * x[k] for k in range(i + 1, d))) / l_mat[i][i]
    return x


def _workload_support_centroids(
    records: Sequence[KnowledgeRecord],
    x_rows: Sequence[Sequence[float]],
    means: Sequence[float],
    stds: Sequence[float],
) -> tuple[list[list[float]], float]:
    by_wl: dict[str, list[list[float]]] = {}
    for rec, row in zip(records, x_rows, strict=True):
        z = [(row[j] - means[j]) / stds[j] for j in range(len(means))]
        by_wl.setdefault(rec.workload_signature, []).append(z)
    centroids: list[list[float]] = []
    for rows in by_wl.values():
        d = len(rows[0])
        centroids.append([sum(r[j] for r in rows) / len(rows) for j in range(d)])
    if len(centroids) < 2:
        return centroids, 2.5
    # Estimate typical inter-workload radius
    nn_dists: list[float] = []
    for i, c1 in enumerate(centroids):
        best = min(_euclid_rms(c1, c2) for j, c2 in enumerate(centroids) if j != i)
        nn_dists.append(best)
    nn_dists.sort()
    radius = max(1.0, nn_dists[min(len(nn_dists) - 1, int(len(nn_dists) * 0.85))])
    return centroids, radius


def _euclid_rms(a: Sequence[float], b: Sequence[float]) -> float:
    d = max(1, len(a))
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(d)) / d)


def _min_centroid_distance(
    row: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
    centroids: Sequence[Sequence[float]],
) -> float | None:
    if not centroids:
        return None
    z = [(row[j] - means[j]) / stds[j] for j in range(len(means))]
    return min(_euclid_rms(z, c) for c in centroids)


class RidgePerformanceModel:
    """Lightweight deterministic L2-regularized linear performance predictor."""

    model_kind = "learned_ridge"

    def __init__(
        self,
        *,
        selection_metric: str = "sustained",
        l2_lambda: float = 4.0,
        intercept: float = 0.0,
        weights: Sequence[float] = (),
        means: Sequence[float] = (),
        stds: Sequence[float] = (),
        cost_intercept: float | None = None,
        cost_weights: Sequence[float] = (),
        centroids: Sequence[Sequence[float]] = (),
        support_radius: float = 2.5,
        training_records: int = 0,
        training_workloads: int = 0,
        cv_log_q90: float | None = None,
        cv_log_rmse: float | None = None,
    ) -> None:
        self.selection_metric = selection_metric
        self.l2_lambda = l2_lambda
        self.intercept = intercept
        self.weights = list(weights)
        self.means = list(means)
        self.stds = list(stds)
        self.cost_intercept = cost_intercept
        self.cost_weights = list(cost_weights)
        self.centroids = [list(c) for c in centroids]
        self.support_radius = support_radius
        self.training_records = training_records
        self.training_workloads = training_workloads
        self.cv_log_q90 = cv_log_q90
        self.cv_log_rmse = cv_log_rmse
        self._heuristic = HeuristicRanker()

    @property
    def is_fitted(self) -> bool:
        return self.training_workloads >= MIN_LEARNED_WORKLOADS and len(self.weights) == len(
            FEATURE_NAMES
        )

    @classmethod
    def fit(
        cls,
        records: Sequence[KnowledgeRecord],
        *,
        selection_metric: str = "sustained",
        l2_lambda: float = 4.0,
        residual_over_heuristic: bool = False,
    ) -> RidgePerformanceModel:
        heuristic = HeuristicRanker()
        usable: list[tuple[KnowledgeRecord, list[float], float]] = []
        cost_rows: list[list[float]] = []
        cost_y: list[float] = []

        for rec in records:
            rel_tp = _record_target_rel_tp(rec, selection_metric)
            if rel_tp is None:
                continue
            feats = featurize_pair(rec.fingerprint, rec.config, selection_metric=selection_metric)
            y_val = math.log(rel_tp)
            if residual_over_heuristic:
                h_pred = heuristic.predict_one(
                    rec.fingerprint, rec.config, selection_metric=selection_metric
                )
                y_val -= math.log(h_pred.predicted_relative_throughput)
            usable.append((rec, feats, y_val))
            cost_ratio = _record_target_cost_ratio(rec)
            if cost_ratio is not None:
                cost_rows.append(feats)
                cost_y.append(math.log(cost_ratio))

        workloads = sorted({rec.workload_signature for rec, _, _ in usable})
        if len(workloads) < MIN_LEARNED_WORKLOADS or len(usable) < 6:
            return cls(
                selection_metric=selection_metric,
                l2_lambda=l2_lambda,
                training_records=len(usable),
                training_workloads=len(workloads),
            )

        # Balance sample weights across workloads so one large sweep does not dominate
        wl_counts: dict[str, int] = {}
        for rec, _, _ in usable:
            wl_counts[rec.workload_signature] = wl_counts.get(rec.workload_signature, 0) + 1
        s_weights = [1.0 / math.sqrt(wl_counts[rec.workload_signature]) for rec, _, _ in usable]
        x_rows = [f for _, f, _ in usable]
        y_vals = [y for _, _, y in usable]
        recs = [r for r, _, _ in usable]

        intercept, coef, means, stds = _solve_ridge(
            x_rows, y_vals, l2_lambda=l2_lambda, sample_weights=s_weights
        )
        centroids, support_radius = _workload_support_centroids(recs, x_rows, means, stds)

        cost_intercept: float | None = None
        cost_weights: list[float] = []
        if len(cost_rows) >= 6:
            c_int, c_coef, _, _ = _solve_ridge(cost_rows, cost_y, l2_lambda=l2_lambda)
            cost_intercept = c_int
            cost_weights = c_coef

        # Leave-one-workload-out residual calibration when enough distinct workloads exist
        cv_q90: float | None = None
        cv_rmse: float | None = None
        if len(workloads) >= MIN_CALIBRATION_WORKLOADS:
            abs_resids: list[float] = []
            sq_resids: list[float] = []
            for held_wl in workloads:
                tr_x = [f for r, f, _ in usable if r.workload_signature != held_wl]
                tr_y = [y for r, _, y in usable if r.workload_signature != held_wl]
                tr_w = [
                    1.0 / math.sqrt(wl_counts[r.workload_signature])
                    for r, _, _ in usable
                    if r.workload_signature != held_wl
                ]
                if len(tr_x) < 4:
                    continue
                f_int, f_coef, f_m, f_s = _solve_ridge(
                    tr_x, tr_y, l2_lambda=l2_lambda, sample_weights=tr_w
                )
                for r, f, y in usable:
                    if r.workload_signature != held_wl:
                        continue
                    pred = f_int + sum(
                        f_coef[j] * ((f[j] - f_m[j]) / f_s[j]) for j in range(len(f_coef))
                    )
                    err = abs(y - pred)
                    abs_resids.append(err)
                    sq_resids.append(err * err)
            if abs_resids:
                abs_resids.sort()
                q_idx = min(len(abs_resids) - 1, int(math.ceil(0.90 * len(abs_resids))) - 1)
                cv_q90 = abs_resids[q_idx]
                cv_rmse = math.sqrt(sum(sq_resids) / len(sq_resids))

        return cls(
            selection_metric=selection_metric,
            l2_lambda=l2_lambda,
            intercept=intercept,
            weights=coef,
            means=means,
            stds=stds,
            cost_intercept=cost_intercept,
            cost_weights=cost_weights,
            centroids=centroids,
            support_radius=support_radius,
            training_records=len(usable),
            training_workloads=len(workloads),
            cv_log_q90=cv_q90,
            cv_log_rmse=cv_rmse,
        )

    def predict_log_value(self, feats: Sequence[float]) -> float:
        return self.intercept + sum(
            self.weights[j] * ((feats[j] - self.means[j]) / self.stds[j])
            for j in range(len(self.weights))
        )

    def feature_distance(self, feats: Sequence[float]) -> float | None:
        if not self.is_fitted:
            return None
        return _min_centroid_distance(feats, self.means, self.stds, self.centroids)

    def predict_one(
        self,
        fp: WorkloadFingerprint,
        config: LoaderConfig,
        *,
        selection_metric: str | None = None,
        max_ram_gb: float | None = None,
    ) -> ModelPrediction:
        metric = selection_metric or self.selection_metric
        heur = self._heuristic.predict_one(
            fp, config, selection_metric=metric, max_ram_gb=max_ram_gb
        )
        if not self.is_fitted:
            return heur
        if config == fp.baseline_config:
            return ModelPrediction(
                predicted_relative_throughput=1.0,
                predicted_relative_throughput_low=1.0 if self.cv_log_q90 is not None else None,
                predicted_relative_throughput_high=1.0 if self.cv_log_q90 is not None else None,
                predicted_batch_latency_s=fp.baseline_median_batch_latency_s,
                estimated_trial_cost_s=heur.estimated_trial_cost_s,
                estimated_startup_s=heur.estimated_startup_s,
                resource_pressure_risk=heur.resource_pressure_risk,
                model_source="learned_ridge",
                feature_distance=self.feature_distance(
                    featurize_pair(fp, config, selection_metric=metric)
                ),
                reasons=("matches baseline configuration (reference 1.00x)",),
            )

        feats = featurize_pair(fp, config, selection_metric=metric)
        dist = self.feature_distance(feats)
        log_pred = max(-3.5, min(3.5, self.predict_log_value(feats)))
        rel_tp = math.exp(log_pred)

        low: float | None = None
        high: float | None = None
        if self.cv_log_q90 is not None and dist is not None and dist <= self.support_radius * 1.5:
            low = math.exp(max(-4.0, log_pred - self.cv_log_q90))
            high = math.exp(min(4.0, log_pred + self.cv_log_q90))

        est_cost = heur.estimated_trial_cost_s
        if (
            self.cost_intercept is not None
            and len(self.cost_weights) == len(feats)
            and fp.first_epoch_wall_s is not None
            and fp.first_epoch_wall_s > 0.0
        ):
            c_log = self.cost_intercept + sum(
                self.cost_weights[j] * ((feats[j] - self.means[j]) / self.stds[j])
                for j in range(len(self.cost_weights))
            )
            est_cost = max(0.01, fp.first_epoch_wall_s * math.exp(max(-3.5, min(3.5, c_log))))

        pred_lat = (
            fp.baseline_median_batch_latency_s / rel_tp
            if fp.baseline_median_batch_latency_s is not None
            and fp.baseline_median_batch_latency_s > 0.0
            else None
        )
        reasons = [
            f"Ridge model trained on {self.training_records} observations across "
            f"{self.training_workloads} workloads"
        ]
        if dist is not None and dist > self.support_radius:
            reasons.append(
                f"out-of-support feature distance ({dist:.2f} > {self.support_radius:.2f})"
            )
        return ModelPrediction(
            predicted_relative_throughput=rel_tp,
            predicted_relative_throughput_low=low,
            predicted_relative_throughput_high=high,
            predicted_batch_latency_s=pred_lat,
            estimated_trial_cost_s=est_cost,
            estimated_startup_s=heur.estimated_startup_s,
            resource_pressure_risk=heur.resource_pressure_risk,
            model_source="learned_ridge",
            feature_distance=dist,
            reasons=tuple(reasons),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MODEL_SCHEMA_VERSION,
            "model_kind": self.model_kind,
            "feature_names": list(FEATURE_NAMES),
            "selection_metric": self.selection_metric,
            "l2_lambda": self.l2_lambda,
            "intercept": self.intercept,
            "weights": list(self.weights),
            "means": list(self.means),
            "stds": list(self.stds),
            "cost_intercept": self.cost_intercept,
            "cost_weights": list(self.cost_weights),
            "centroids": [list(c) for c in self.centroids],
            "support_radius": self.support_radius,
            "training_records": self.training_records,
            "training_workloads": self.training_workloads,
            "cv_log_q90": self.cv_log_q90,
            "cv_log_rmse": self.cv_log_rmse,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RidgePerformanceModel:
        if payload.get("schema_version") != MODEL_SCHEMA_VERSION:
            raise ValueError(f"unsupported model schema version: {payload.get('schema_version')!r}")
        if payload.get("model_kind") != cls.model_kind:
            raise ValueError(f"unexpected model_kind: {payload.get('model_kind')!r}")
        if list(payload.get("feature_names") or ()) != list(FEATURE_NAMES):
            raise ValueError("model feature_names do not match current FEATURE_NAMES")
        weights = _float_list(payload.get("weights"), "weights")
        means = _float_list(payload.get("means"), "means")
        stds = _float_list(payload.get("stds"), "stds")
        if weights and not (len(weights) == len(means) == len(stds) == len(FEATURE_NAMES)):
            raise ValueError("model vector dimensions mismatch")
        if any(s <= 0.0 for s in stds):
            raise ValueError("model stds must be positive")
        return cls(
            selection_metric=str(payload.get("selection_metric", "sustained")),
            l2_lambda=_finite_float(payload.get("l2_lambda", 4.0), "l2_lambda"),
            intercept=_finite_float(payload.get("intercept", 0.0), "intercept"),
            weights=weights,
            means=means,
            stds=stds,
            cost_intercept=(
                None
                if payload.get("cost_intercept") is None
                else _finite_float(payload["cost_intercept"], "cost_intercept")
            ),
            cost_weights=_float_list(payload.get("cost_weights") or (), "cost_weights"),
            centroids=[_float_list(c, "centroid") for c in (payload.get("centroids") or ())],
            support_radius=_finite_float(payload.get("support_radius", 2.5), "support_radius"),
            training_records=int(payload.get("training_records", 0)),
            training_workloads=int(payload.get("training_workloads", 0)),
            cv_log_q90=(
                None
                if payload.get("cv_log_q90") is None
                else _finite_float(payload["cv_log_q90"], "cv_log_q90")
            ),
            cv_log_rmse=(
                None
                if payload.get("cv_log_rmse") is None
                else _finite_float(payload["cv_log_rmse"], "cv_log_rmse")
            ),
        )


@dataclass(frozen=True, slots=True)
class _TreeNode:
    leaf_value: float | None = None
    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None

    def predict(self, row: Sequence[float]) -> float:
        if self.leaf_value is not None or self.feature_index is None or self.threshold is None:
            return self.leaf_value or 0.0
        if row[self.feature_index] <= self.threshold:
            return self.left.predict(row) if self.left is not None else 0.0
        return self.right.predict(row) if self.right is not None else 0.0

    def to_dict(self) -> dict[str, Any]:
        if self.leaf_value is not None:
            return {"leaf": self.leaf_value}
        return {
            "f": self.feature_index,
            "t": self.threshold,
            "l": self.left.to_dict() if self.left is not None else {"leaf": 0.0},
            "r": self.right.to_dict() if self.right is not None else {"leaf": 0.0},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, depth: int = 0) -> _TreeNode:
        if depth > 12:
            raise ValueError("tree depth exceeds safety bound")
        if "leaf" in payload:
            return cls(leaf_value=_finite_float(payload["leaf"], "leaf"))
        f_idx = payload.get("f")
        if (
            isinstance(f_idx, bool)
            or not isinstance(f_idx, int)
            or not (0 <= f_idx < len(FEATURE_NAMES))
        ):
            raise ValueError("invalid tree feature index")
        thresh = _finite_float(payload.get("t"), "threshold")
        left_d = payload.get("l")
        right_d = payload.get("r")
        if not isinstance(left_d, Mapping) or not isinstance(right_d, Mapping):
            raise ValueError("tree children must be JSON objects")
        return cls(
            feature_index=f_idx,
            threshold=thresh,
            left=cls.from_dict(left_d, depth=depth + 1),
            right=cls.from_dict(right_d, depth=depth + 1),
        )


def _fit_tree(
    x_rows: Sequence[Sequence[float]],
    residuals: Sequence[float],
    weights: Sequence[float],
    indices: list[int],
    *,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
    l2_reg: float,
) -> _TreeNode:
    w_sum = sum(weights[i] for i in indices)
    g_sum = sum(weights[i] * residuals[i] for i in indices)
    leaf = g_sum / (w_sum + l2_reg) if (w_sum + l2_reg) > 0.0 else 0.0
    if depth >= max_depth or len(indices) < 2 * min_samples_leaf:
        return _TreeNode(leaf_value=leaf)

    base_gain = (g_sum * g_sum) / (w_sum + l2_reg)
    best_gain = 1e-6
    best_feat: int | None = None
    best_thresh: float | None = None
    best_left: list[int] = []
    best_right: list[int] = []

    d = len(x_rows[0])
    for feat in range(d):
        ordered = sorted(indices, key=lambda idx: x_rows[idx][feat])
        left_g = 0.0
        left_w = 0.0
        n_ord = len(ordered)
        for pos in range(n_ord - 1):
            idx = ordered[pos]
            left_g += weights[idx] * residuals[idx]
            left_w += weights[idx]
            if pos + 1 < min_samples_leaf or (n_ord - pos - 1) < min_samples_leaf:
                continue
            v_cur = x_rows[idx][feat]
            v_next = x_rows[ordered[pos + 1]][feat]
            if v_next - v_cur <= 1e-9:
                continue
            right_g = g_sum - left_g
            right_w = w_sum - left_w
            gain = (
                (left_g * left_g) / (left_w + l2_reg)
                + (right_g * right_g) / (right_w + l2_reg)
                - base_gain
            )
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = 0.5 * (v_cur + v_next)
                best_left = ordered[: pos + 1]
                best_right = ordered[pos + 1 :]

    if best_feat is None or best_thresh is None:
        return _TreeNode(leaf_value=leaf)
    return _TreeNode(
        feature_index=best_feat,
        threshold=best_thresh,
        left=_fit_tree(
            x_rows,
            residuals,
            weights,
            best_left,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
        ),
        right=_fit_tree(
            x_rows,
            residuals,
            weights,
            best_right,
            depth=depth + 1,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
        ),
    )


class BoostedTreePerformanceModel:
    """Compact deterministic shallow gradient-boosted regression tree ensemble."""

    model_kind = "learned_gbdt"

    def __init__(
        self,
        *,
        selection_metric: str = "sustained",
        learning_rate: float = 0.12,
        base_value: float = 0.0,
        trees: Sequence[_TreeNode] = (),
        means: Sequence[float] = (),
        stds: Sequence[float] = (),
        centroids: Sequence[Sequence[float]] = (),
        support_radius: float = 2.5,
        training_records: int = 0,
        training_workloads: int = 0,
        cv_log_q90: float | None = None,
        cv_log_rmse: float | None = None,
    ) -> None:
        self.selection_metric = selection_metric
        self.learning_rate = learning_rate
        self.base_value = base_value
        self.trees = tuple(trees)
        self.means = list(means)
        self.stds = list(stds)
        self.centroids = [list(c) for c in centroids]
        self.support_radius = support_radius
        self.training_records = training_records
        self.training_workloads = training_workloads
        self.cv_log_q90 = cv_log_q90
        self.cv_log_rmse = cv_log_rmse
        self._heuristic = HeuristicRanker()

    @property
    def is_fitted(self) -> bool:
        return self.training_workloads >= MIN_LEARNED_WORKLOADS and len(self.trees) > 0

    @classmethod
    def fit(
        cls,
        records: Sequence[KnowledgeRecord],
        *,
        selection_metric: str = "sustained",
        n_estimators: int = 24,
        max_depth: int = 3,
        learning_rate: float = 0.12,
        l2_reg: float = 3.0,
        min_samples_leaf: int = 3,
        residual_over_heuristic: bool = False,
    ) -> BoostedTreePerformanceModel:
        heuristic = HeuristicRanker()
        usable: list[tuple[KnowledgeRecord, list[float], float]] = []
        for rec in records:
            rel_tp = _record_target_rel_tp(rec, selection_metric)
            if rel_tp is None:
                continue
            feats = featurize_pair(rec.fingerprint, rec.config, selection_metric=selection_metric)
            y_val = math.log(rel_tp)
            if residual_over_heuristic:
                h_pred = heuristic.predict_one(
                    rec.fingerprint, rec.config, selection_metric=selection_metric
                )
                y_val -= math.log(h_pred.predicted_relative_throughput)
            usable.append((rec, feats, y_val))

        workloads = sorted({rec.workload_signature for rec, _, _ in usable})
        if len(workloads) < MIN_LEARNED_WORKLOADS or len(usable) < 6:
            return cls(
                selection_metric=selection_metric,
                learning_rate=learning_rate,
                training_records=len(usable),
                training_workloads=len(workloads),
            )

        wl_counts: dict[str, int] = {}
        for rec, _, _ in usable:
            wl_counts[rec.workload_signature] = wl_counts.get(rec.workload_signature, 0) + 1
        s_weights = [1.0 / math.sqrt(wl_counts[rec.workload_signature]) for rec, _, _ in usable]
        x_rows = [f for _, f, _ in usable]
        y_vals = [y for _, _, y in usable]
        recs = [r for r, _, _ in usable]

        _, _, means, stds = _solve_ridge(x_rows, y_vals, l2_lambda=4.0, sample_weights=s_weights)
        centroids, support_radius = _workload_support_centroids(recs, x_rows, means, stds)

        base_val, trees = _fit_gbdt_core(
            x_rows,
            y_vals,
            s_weights,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            l2_reg=l2_reg,
            min_samples_leaf=min_samples_leaf,
        )

        cv_q90: float | None = None
        cv_rmse: float | None = None
        if len(workloads) >= MIN_CALIBRATION_WORKLOADS:
            abs_resids: list[float] = []
            sq_resids: list[float] = []
            for held_wl in workloads:
                tr_x = [f for r, f, _ in usable if r.workload_signature != held_wl]
                tr_y = [y for r, _, y in usable if r.workload_signature != held_wl]
                tr_w = [
                    1.0 / math.sqrt(wl_counts[r.workload_signature])
                    for r, _, _ in usable
                    if r.workload_signature != held_wl
                ]
                if len(tr_x) < 6:
                    continue
                fb, f_trees = _fit_gbdt_core(
                    tr_x,
                    tr_y,
                    tr_w,
                    n_estimators=min(16, n_estimators),
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    l2_reg=l2_reg,
                    min_samples_leaf=min_samples_leaf,
                )
                for r, f, y in usable:
                    if r.workload_signature != held_wl:
                        continue
                    pred = fb + learning_rate * sum(t.predict(f) for t in f_trees)
                    err = abs(y - pred)
                    abs_resids.append(err)
                    sq_resids.append(err * err)
            if abs_resids:
                abs_resids.sort()
                q_idx = min(len(abs_resids) - 1, int(math.ceil(0.90 * len(abs_resids))) - 1)
                cv_q90 = abs_resids[q_idx]
                cv_rmse = math.sqrt(sum(sq_resids) / len(sq_resids))

        return cls(
            selection_metric=selection_metric,
            learning_rate=learning_rate,
            base_value=base_val,
            trees=trees,
            means=means,
            stds=stds,
            centroids=centroids,
            support_radius=support_radius,
            training_records=len(usable),
            training_workloads=len(workloads),
            cv_log_q90=cv_q90,
            cv_log_rmse=cv_rmse,
        )

    def predict_log_value(self, feats: Sequence[float]) -> float:
        return self.base_value + self.learning_rate * sum(t.predict(feats) for t in self.trees)

    def feature_distance(self, feats: Sequence[float]) -> float | None:
        if not self.is_fitted or not self.means:
            return None
        return _min_centroid_distance(feats, self.means, self.stds, self.centroids)

    def predict_one(
        self,
        fp: WorkloadFingerprint,
        config: LoaderConfig,
        *,
        selection_metric: str | None = None,
        max_ram_gb: float | None = None,
    ) -> ModelPrediction:
        metric = selection_metric or self.selection_metric
        heur = self._heuristic.predict_one(
            fp, config, selection_metric=metric, max_ram_gb=max_ram_gb
        )
        if not self.is_fitted:
            return heur
        feats = featurize_pair(fp, config, selection_metric=metric)
        dist = self.feature_distance(feats)
        if config == fp.baseline_config:
            return ModelPrediction(
                predicted_relative_throughput=1.0,
                predicted_relative_throughput_low=1.0 if self.cv_log_q90 is not None else None,
                predicted_relative_throughput_high=1.0 if self.cv_log_q90 is not None else None,
                predicted_batch_latency_s=fp.baseline_median_batch_latency_s,
                estimated_trial_cost_s=heur.estimated_trial_cost_s,
                estimated_startup_s=heur.estimated_startup_s,
                resource_pressure_risk=heur.resource_pressure_risk,
                model_source="learned_gbdt",
                feature_distance=dist,
                reasons=("matches baseline configuration (reference 1.00x)",),
            )

        log_pred = max(-3.5, min(3.5, self.predict_log_value(feats)))
        rel_tp = math.exp(log_pred)
        low: float | None = None
        high: float | None = None
        if self.cv_log_q90 is not None and dist is not None and dist <= self.support_radius * 1.5:
            low = math.exp(max(-4.0, log_pred - self.cv_log_q90))
            high = math.exp(min(4.0, log_pred + self.cv_log_q90))

        pred_lat = (
            fp.baseline_median_batch_latency_s / rel_tp
            if fp.baseline_median_batch_latency_s is not None
            and fp.baseline_median_batch_latency_s > 0.0
            else None
        )
        return ModelPrediction(
            predicted_relative_throughput=rel_tp,
            predicted_relative_throughput_low=low,
            predicted_relative_throughput_high=high,
            predicted_batch_latency_s=pred_lat,
            estimated_trial_cost_s=heur.estimated_trial_cost_s,
            estimated_startup_s=heur.estimated_startup_s,
            resource_pressure_risk=heur.resource_pressure_risk,
            model_source="learned_gbdt",
            feature_distance=dist,
            reasons=(
                f"GBDT model ({len(self.trees)} trees) trained on {self.training_records} "
                f"observations across {self.training_workloads} workloads",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MODEL_SCHEMA_VERSION,
            "model_kind": self.model_kind,
            "feature_names": list(FEATURE_NAMES),
            "selection_metric": self.selection_metric,
            "learning_rate": self.learning_rate,
            "base_value": self.base_value,
            "trees": [t.to_dict() for t in self.trees],
            "means": list(self.means),
            "stds": list(self.stds),
            "centroids": [list(c) for c in self.centroids],
            "support_radius": self.support_radius,
            "training_records": self.training_records,
            "training_workloads": self.training_workloads,
            "cv_log_q90": self.cv_log_q90,
            "cv_log_rmse": self.cv_log_rmse,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BoostedTreePerformanceModel:
        if payload.get("schema_version") != MODEL_SCHEMA_VERSION:
            raise ValueError(f"unsupported model schema version: {payload.get('schema_version')!r}")
        if payload.get("model_kind") != cls.model_kind:
            raise ValueError(f"unexpected model_kind: {payload.get('model_kind')!r}")
        if list(payload.get("feature_names") or ()) != list(FEATURE_NAMES):
            raise ValueError("model feature_names do not match current FEATURE_NAMES")
        raw_trees = payload.get("trees") or ()
        if not isinstance(raw_trees, list) or len(raw_trees) > 256:
            raise ValueError("trees must be a bounded JSON list")
        trees = tuple(_TreeNode.from_dict(t) for t in raw_trees)
        return cls(
            selection_metric=str(payload.get("selection_metric", "sustained")),
            learning_rate=_finite_float(payload.get("learning_rate", 0.12), "learning_rate"),
            base_value=_finite_float(payload.get("base_value", 0.0), "base_value"),
            trees=trees,
            means=_float_list(payload.get("means") or (), "means"),
            stds=_float_list(payload.get("stds") or (), "stds"),
            centroids=[_float_list(c, "centroid") for c in (payload.get("centroids") or ())],
            support_radius=_finite_float(payload.get("support_radius", 2.5), "support_radius"),
            training_records=int(payload.get("training_records", 0)),
            training_workloads=int(payload.get("training_workloads", 0)),
            cv_log_q90=(
                None
                if payload.get("cv_log_q90") is None
                else _finite_float(payload["cv_log_q90"], "cv_log_q90")
            ),
            cv_log_rmse=(
                None
                if payload.get("cv_log_rmse") is None
                else _finite_float(payload["cv_log_rmse"], "cv_log_rmse")
            ),
        )


def _fit_gbdt_core(
    x_rows: Sequence[Sequence[float]],
    y_vals: Sequence[float],
    weights: Sequence[float],
    *,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    l2_reg: float,
    min_samples_leaf: int,
) -> tuple[float, list[_TreeNode]]:
    w_sum = sum(weights)
    base_val = sum(weights[i] * y_vals[i] for i in range(len(y_vals))) / max(1e-12, w_sum)
    preds = [base_val] * len(y_vals)
    trees: list[_TreeNode] = []
    all_idx = list(range(len(y_vals)))
    for _ in range(n_estimators):
        resids = [y_vals[i] - preds[i] for i in range(len(y_vals))]
        tree = _fit_tree(
            x_rows,
            resids,
            weights,
            all_idx,
            depth=0,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_reg=l2_reg,
        )
        trees.append(tree)
        for i in range(len(y_vals)):
            preds[i] += learning_rate * tree.predict(x_rows[i])
    return base_val, trees


class HybridPredictiveModel:
    """Profiler-informed heuristic prior blended with a learned residual model."""

    model_kind = "hybrid"

    def __init__(
        self,
        *,
        selection_metric: str = "sustained",
        residual_model: RidgePerformanceModel | None = None,
        prior_strength: float = 4.0,
    ) -> None:
        self.selection_metric = selection_metric
        self.residual_model = residual_model
        self.prior_strength = prior_strength
        self._heuristic = HeuristicRanker()

    @property
    def is_fitted(self) -> bool:
        return self.residual_model is not None and self.residual_model.is_fitted

    @property
    def training_records(self) -> int:
        return self.residual_model.training_records if self.residual_model is not None else 0

    @property
    def training_workloads(self) -> int:
        return self.residual_model.training_workloads if self.residual_model is not None else 0

    @classmethod
    def fit(
        cls,
        records: Sequence[KnowledgeRecord],
        *,
        selection_metric: str = "sustained",
        l2_lambda: float = 6.0,
        prior_strength: float = 4.0,
    ) -> HybridPredictiveModel:
        resid = RidgePerformanceModel.fit(
            records,
            selection_metric=selection_metric,
            l2_lambda=l2_lambda,
            residual_over_heuristic=True,
        )
        return cls(
            selection_metric=selection_metric,
            residual_model=resid,
            prior_strength=prior_strength,
        )

    def predict_one(
        self,
        fp: WorkloadFingerprint,
        config: LoaderConfig,
        *,
        selection_metric: str | None = None,
        max_ram_gb: float | None = None,
    ) -> ModelPrediction:
        metric = selection_metric or self.selection_metric
        heur = self._heuristic.predict_one(
            fp, config, selection_metric=metric, max_ram_gb=max_ram_gb
        )
        if not self.is_fitted or self.residual_model is None:
            return heur
        feats = featurize_pair(fp, config, selection_metric=metric)
        dist = self.residual_model.feature_distance(feats)
        if config == fp.baseline_config:
            return ModelPrediction(
                predicted_relative_throughput=1.0,
                predicted_relative_throughput_low=(
                    1.0 if self.residual_model.cv_log_q90 is not None else None
                ),
                predicted_relative_throughput_high=(
                    1.0 if self.residual_model.cv_log_q90 is not None else None
                ),
                predicted_batch_latency_s=fp.baseline_median_batch_latency_s,
                estimated_trial_cost_s=heur.estimated_trial_cost_s,
                estimated_startup_s=heur.estimated_startup_s,
                resource_pressure_risk=heur.resource_pressure_risk,
                model_source="hybrid",
                feature_distance=dist,
                reasons=("matches baseline configuration (reference 1.00x)",),
            )

        n_wl = float(self.residual_model.training_workloads)
        base_alpha = n_wl / (n_wl + self.prior_strength)
        if dist is not None and dist > self.residual_model.support_radius:
            excess = dist - self.residual_model.support_radius
            decay = math.exp(-excess / max(0.5, self.residual_model.support_radius))
            alpha = base_alpha * decay
        else:
            alpha = base_alpha

        resid_log = max(-1.5, min(1.5, self.residual_model.predict_log_value(feats)))
        combined_log = max(
            -3.5,
            min(3.5, math.log(heur.predicted_relative_throughput) + alpha * resid_log),
        )
        rel_tp = math.exp(combined_log)

        low: float | None = None
        high: float | None = None
        if (
            self.residual_model.cv_log_q90 is not None
            and dist is not None
            and dist <= self.residual_model.support_radius * 1.5
        ):
            low = math.exp(max(-4.0, combined_log - self.residual_model.cv_log_q90))
            high = math.exp(min(4.0, combined_log + self.residual_model.cv_log_q90))

        pred_lat = (
            fp.baseline_median_batch_latency_s / rel_tp
            if fp.baseline_median_batch_latency_s is not None
            and fp.baseline_median_batch_latency_s > 0.0
            else None
        )
        reasons = list(heur.reasons)
        reasons.append(
            f"hybrid residual adjustment (weight {alpha:.2f}, "
            f"{self.training_workloads} historical workloads)"
        )
        return ModelPrediction(
            predicted_relative_throughput=rel_tp,
            predicted_relative_throughput_low=low,
            predicted_relative_throughput_high=high,
            predicted_batch_latency_s=pred_lat,
            estimated_trial_cost_s=heur.estimated_trial_cost_s,
            estimated_startup_s=heur.estimated_startup_s,
            resource_pressure_risk=heur.resource_pressure_risk,
            model_source="hybrid",
            feature_distance=dist,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MODEL_SCHEMA_VERSION,
            "model_kind": self.model_kind,
            "selection_metric": self.selection_metric,
            "prior_strength": self.prior_strength,
            "residual_model": (
                self.residual_model.to_dict() if self.residual_model is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HybridPredictiveModel:
        if payload.get("schema_version") != MODEL_SCHEMA_VERSION:
            raise ValueError(f"unsupported model schema version: {payload.get('schema_version')!r}")
        if payload.get("model_kind") != cls.model_kind:
            raise ValueError(f"unexpected model_kind: {payload.get('model_kind')!r}")
        rm_raw = payload.get("residual_model")
        rm = RidgePerformanceModel.from_dict(rm_raw) if isinstance(rm_raw, Mapping) else None
        return cls(
            selection_metric=str(payload.get("selection_metric", "sustained")),
            residual_model=rm,
            prior_strength=_finite_float(payload.get("prior_strength", 4.0), "prior_strength"),
        )


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite")
    return f


def _float_list(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list of numbers")
    return [_finite_float(item, f"{name}[]") for item in value]
