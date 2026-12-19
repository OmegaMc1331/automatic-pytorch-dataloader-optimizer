from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from apdo._version import __version__
from apdo.config import SELECTION_METRICS, LoaderConfig
from apdo.errors import ConfigurationError
from apdo.predictive.fingerprint import WorkloadFingerprint, extract_fingerprint_from_profile
from apdo.predictive.models import (
    MIN_LEARNED_WORKLOADS,
    PREDICTIVE_MODEL_KINDS,
    BoostedTreePerformanceModel,
    HeuristicRanker,
    HybridPredictiveModel,
    ModelPrediction,
    RidgePerformanceModel,
)
from apdo.predictive.store import KnowledgeRecord, KnowledgeStore

if TYPE_CHECKING:
    from apdo.benchmark import ConfigMeasurement
    from apdo.profiler.report import ProfileResult

PREDICTION_SCHEMA_VERSION = "1.0"
DEFAULT_MAX_PREDICTIVE_WORKERS = 8


@dataclass(frozen=True, slots=True)
class PredictionUncertainty:
    level: str
    cold_start: bool
    insufficient_history: bool
    unseen_workload_family: bool
    environment_changed: bool
    protocol_incompatible: bool
    contradictory_predictions: bool
    prediction_error: str | None
    compatible_records: int
    compatible_workloads: int
    same_environment_workloads: int
    incompatible_records: int
    feature_distance: float | None
    fallback_recommended: bool
    fallback_strategy: str | None
    fallback_reasons: tuple[str, ...]
    note: str = (
        "Uncertainty levels reflect historical data coverage, protocol/environment compatibility, "
        "and feature support distance; they are engineering guardrails, not calibrated "
        "probabilities."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "cold_start": self.cold_start,
            "insufficient_history": self.insufficient_history,
            "unseen_workload_family": self.unseen_workload_family,
            "environment_changed": self.environment_changed,
            "protocol_incompatible": self.protocol_incompatible,
            "contradictory_predictions": self.contradictory_predictions,
            "prediction_error": self.prediction_error,
            "compatible_records": self.compatible_records,
            "compatible_workloads": self.compatible_workloads,
            "same_environment_workloads": self.same_environment_workloads,
            "incompatible_records": self.incompatible_records,
            "feature_distance": self.feature_distance,
            "fallback_recommended": self.fallback_recommended,
            "fallback_strategy": self.fallback_strategy,
            "fallback_reasons": list(self.fallback_reasons),
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class CandidatePrediction:
    config: LoaderConfig
    rank: int
    score: float
    predicted_relative_throughput: float
    predicted_relative_throughput_low: float | None
    predicted_relative_throughput_high: float | None
    predicted_batch_latency_s: float | None
    estimated_trial_cost_s: float | None
    estimated_startup_s: float | None
    resource_pressure_risk: str
    historical_failure_count: int
    model_source: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "rank": self.rank,
            "score": self.score,
            "predicted_relative_throughput": self.predicted_relative_throughput,
            "predicted_relative_throughput_low": self.predicted_relative_throughput_low,
            "predicted_relative_throughput_high": self.predicted_relative_throughput_high,
            "predicted_batch_latency_s": self.predicted_batch_latency_s,
            "estimated_trial_cost_s": self.estimated_trial_cost_s,
            "estimated_startup_s": self.estimated_startup_s,
            "resource_pressure_risk": self.resource_pressure_risk,
            "historical_failure_count": self.historical_failure_count,
            "model_source": self.model_source,
            "reasons": list(self.reasons),
            "is_predicted": True,
        }


@dataclass(frozen=True, slots=True)
class PredictionResult:
    fingerprint: WorkloadFingerprint
    requested_model_kind: str
    effective_model_kind: str
    selection_metric: str
    candidates: tuple[CandidatePrediction, ...]
    filtered_candidates: tuple[dict[str, Any], ...]
    uncertainty: PredictionUncertainty
    feature_extraction_cost_s: float
    model_fit_cost_s: float
    inference_cost_s: float
    is_predicted: bool = True
    schema_version: str = PREDICTION_SCHEMA_VERSION
    apdo_version: str = __version__

    @property
    def top_candidate(self) -> CandidatePrediction | None:
        return self.candidates[0] if self.candidates else None

    def top_k(self, k: int = 3) -> tuple[CandidatePrediction, ...]:
        return self.candidates[: max(0, k)]

    def summary(self) -> str:
        lines = [
            "APDO Predictive Configuration Ranking (PREDICTED - NOT MEASURED)",
            f"  model: {self.effective_model_kind} (requested: {self.requested_model_kind}); "
            f"metric: {self.selection_metric}",
            f"  baseline: {self.fingerprint.baseline_config.describe()}",
            f"  uncertainty: {self.uncertainty.level} "
            f"(history: {self.uncertainty.compatible_records} records / "
            f"{self.uncertainty.compatible_workloads} workloads)",
        ]
        if self.uncertainty.fallback_recommended:
            reasons = "; ".join(self.uncertainty.fallback_reasons)
            lines.append(
                f"  fallback recommended: {self.uncertainty.fallback_strategy} ({reasons})"
            )
        lines.append("  top predicted candidates (predictions require independent validation):")
        for cand in self.candidates[:5]:
            ci_str = ""
            if (
                cand.predicted_relative_throughput_low is not None
                and cand.predicted_relative_throughput_high is not None
            ):
                ci_str = (
                    f" [90% err band: {cand.predicted_relative_throughput_low:.2f}x-"
                    f"{cand.predicted_relative_throughput_high:.2f}x]"
                )
            cost_str = (
                f", est trial {cand.estimated_trial_cost_s:.2f}s"
                if cand.estimated_trial_cost_s is not None
                else ""
            )
            lines.append(
                f"    #{cand.rank} {cand.config.describe()} -> "
                f"{cand.predicted_relative_throughput:.2f}x predicted{ci_str}"
                f"{cost_str} (ram risk: {cand.resource_pressure_risk})"
            )
        if self.filtered_candidates:
            lines.append(f"  filtered candidates: {len(self.filtered_candidates)}")
        total_overhead = (
            self.feature_extraction_cost_s + self.model_fit_cost_s + self.inference_cost_s
        )
        lines.append(
            f"  prediction overhead: {total_overhead * 1000.0:.2f} ms "
            f"(extract {self.feature_extraction_cost_s * 1000.0:.2f} ms, "
            f"fit {self.model_fit_cost_s * 1000.0:.2f} ms, "
            f"infer {self.inference_cost_s * 1000.0:.2f} ms)"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "apdo_version": self.apdo_version,
            "is_predicted": self.is_predicted,
            "requested_model_kind": self.requested_model_kind,
            "effective_model_kind": self.effective_model_kind,
            "selection_metric": self.selection_metric,
            "fingerprint": self.fingerprint.to_dict(),
            "uncertainty": self.uncertainty.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "filtered_candidates": list(self.filtered_candidates),
            "feature_extraction_cost_s": self.feature_extraction_cost_s,
            "model_fit_cost_s": self.model_fit_cost_s,
            "inference_cost_s": self.inference_cost_s,
        }

    def to_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self.to_dict(),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        target.write_text(payload + "\n", encoding="utf-8")


def generate_candidate_space(
    *,
    max_workers: int,
    cpu_count: int,
    device_type: str,
    initial_config: LoaderConfig,
) -> tuple[LoaderConfig, ...]:
    limit = max(0, min(max_workers, max(1, cpu_count)))
    workers: list[int] = [0]
    w = 1
    while w <= limit:
        workers.append(w)
        w *= 2
    if limit > 0 and limit not in workers:
        workers.append(limit)
    if initial_config.num_workers <= limit and initial_config.num_workers not in workers:
        workers.append(initial_config.num_workers)
    workers = sorted(set(workers))

    pin_options = (False, True) if device_type == "cuda" else (False,)
    seen: set[LoaderConfig] = set()
    configs: list[LoaderConfig] = []

    def _add(cfg: LoaderConfig) -> None:
        if cfg not in seen:
            seen.add(cfg)
            configs.append(cfg)

    _add(initial_config)
    for nw in workers:
        for pin in pin_options:
            if nw == 0:
                _add(LoaderConfig(num_workers=0, pin_memory=pin))
            else:
                for pf in (2, 4):
                    for pw in (False, True):
                        _add(
                            LoaderConfig(
                                num_workers=nw,
                                pin_memory=pin,
                                prefetch_factor=pf,
                                persistent_workers=pw,
                            )
                        )
    return tuple(configs)


def predict_from_fingerprint(
    fingerprint: WorkloadFingerprint,
    *,
    candidates: Sequence[LoaderConfig] | None = None,
    records: Sequence[KnowledgeRecord] = (),
    selection_metric: str = "sustained",
    max_workers: int | None = None,
    max_ram_gb: float | None = None,
    model_kind: str = "hybrid",
    workload_family: str | None = None,
    feature_extraction_cost_s: float = 0.0,
) -> PredictionResult:
    if selection_metric not in SELECTION_METRICS:
        raise ConfigurationError(f"selection_metric must be one of {SELECTION_METRICS}")
    if model_kind not in PREDICTIVE_MODEL_KINDS:
        raise ConfigurationError(f"model_kind must be one of {PREDICTIVE_MODEL_KINDS}")

    eff_cpus = fingerprint.effective_cpu_count or fingerprint.cpu_count or 4
    resolved_max_workers = (
        min(max_workers, eff_cpus)
        if max_workers is not None
        else min(DEFAULT_MAX_PREDICTIVE_WORKERS, eff_cpus)
    )
    device_type = fingerprint.device_type or "cpu"
    raw_candidates = (
        tuple(candidates)
        if candidates is not None
        else generate_candidate_space(
            max_workers=resolved_max_workers,
            cpu_count=eff_cpus,
            device_type=device_type,
            initial_config=fingerprint.baseline_config,
        )
    )

    # Filter compatible vs incompatible historical records
    compatible_success: list[KnowledgeRecord] = []
    compatible_failed: list[KnowledgeRecord] = []
    incompatible_count = 0
    for rec in records:
        if rec.protocol_version != fingerprint.benchmark_protocol_version:
            incompatible_count += 1
            continue
        if rec.fingerprint.benchmark_mode != fingerprint.benchmark_mode:
            continue
        if rec.provenance == "runtime_confounded":
            continue
        if rec.outcome == "succeeded":
            compatible_success.append(rec)
        elif rec.outcome == "failed":
            compatible_failed.append(rec)

    distinct_workloads = {r.workload_signature for r in compatible_success}
    same_env_workloads = {
        r.workload_signature
        for r in compatible_success
        if r.environment_signature == fingerprint.environment_signature
    }
    known_families = {r.workload_family for r in compatible_success if r.workload_family}
    unseen_family = bool(
        workload_family is not None and known_families and workload_family not in known_families
    )
    cold_start = len(compatible_success) == 0
    insufficient_history = len(distinct_workloads) < MIN_LEARNED_WORKLOADS
    env_changed = bool(compatible_success and len(same_env_workloads) == 0)
    protocol_incompat = bool(incompatible_count > 0 and len(compatible_success) == 0)

    # Failure history count per config key
    failure_counts: dict[LoaderConfig, int] = {}
    for rec in compatible_failed:
        if rec.environment_signature == fingerprint.environment_signature or (
            rec.fingerprint.os_name == fingerprint.os_name
            and rec.fingerprint.device_type == fingerprint.device_type
        ):
            failure_counts[rec.config] = failure_counts.get(rec.config, 0) + 1

    # Filter invalid / high-risk configurations before ranking
    valid_candidates: list[LoaderConfig] = []
    filtered_candidates: list[dict[str, Any]] = []
    for cfg in raw_candidates:
        if cfg != fingerprint.baseline_config and cfg.num_workers > resolved_max_workers:
            filtered_candidates.append(
                {
                    "config": cfg.to_dict(),
                    "pruning_reason": "unsupported_configuration",
                    "detail": (
                        f"num_workers={cfg.num_workers} exceeds max_workers={resolved_max_workers}"
                    ),
                }
            )
            continue
        if cfg != fingerprint.baseline_config and cfg.pin_memory and device_type != "cuda":
            filtered_candidates.append(
                {
                    "config": cfg.to_dict(),
                    "pruning_reason": "unsupported_configuration",
                    "detail": "pin_memory=True is unsupported or ineffective on CPU devices",
                }
            )
            continue
        valid_candidates.append(cfg)

    # Fit selected model with defensive error handling
    fit_t0 = time.perf_counter()
    prediction_error: str | None = None
    effective_kind = model_kind
    model: Any = HeuristicRanker()
    try:
        if model_kind == "heuristic" or insufficient_history:
            effective_kind = "heuristic"
            model = HeuristicRanker()
        elif model_kind == "learned_ridge":
            fitted = RidgePerformanceModel.fit(
                compatible_success, selection_metric=selection_metric
            )
            if fitted.is_fitted:
                model = fitted
            else:
                effective_kind = "heuristic"
                model = HeuristicRanker()
        elif model_kind == "learned_gbdt":
            fitted_g = BoostedTreePerformanceModel.fit(
                compatible_success, selection_metric=selection_metric
            )
            if fitted_g.is_fitted:
                model = fitted_g
            else:
                effective_kind = "heuristic"
                model = HeuristicRanker()
        else:
            fitted_h = HybridPredictiveModel.fit(
                compatible_success, selection_metric=selection_metric
            )
            if fitted_h.is_fitted:
                model = fitted_h
            else:
                effective_kind = "heuristic"
                model = HeuristicRanker()
    except Exception as exc:
        prediction_error = f"{type(exc).__name__}: {exc}"
        effective_kind = "heuristic"
        model = HeuristicRanker()
    model_fit_cost_s = max(0.0, time.perf_counter() - fit_t0)

    # Run inference on all valid candidates
    inf_t0 = time.perf_counter()
    raw_scored: list[tuple[LoaderConfig, ModelPrediction, int, float]] = []
    distances: list[float] = []
    for cfg in valid_candidates:
        try:
            mp: ModelPrediction = model.predict_one(
                fingerprint,
                cfg,
                selection_metric=selection_metric,
                max_ram_gb=max_ram_gb,
            )
        except Exception as exc:
            prediction_error = f"{type(exc).__name__}: {exc}"
            mp = HeuristicRanker().predict_one(
                fingerprint,
                cfg,
                selection_metric=selection_metric,
                max_ram_gb=max_ram_gb,
            )
            effective_kind = "heuristic"

        if mp.feature_distance is not None and math.isfinite(mp.feature_distance):
            distances.append(mp.feature_distance)

        f_count = failure_counts.get(cfg, 0)
        if (
            cfg != fingerprint.baseline_config
            and max_ram_gb is not None
            and mp.resource_pressure_risk == "high"
        ):
            filtered_candidates.append(
                {
                    "config": cfg.to_dict(),
                    "pruning_reason": "memory_constraint",
                    "detail": (
                        f"estimated worker memory pressure is high under max_ram_gb={max_ram_gb}"
                    ),
                }
            )
            continue

        # Penalize candidates with repeated historical failures on compatible environments
        fail_penalty = 1.0 / (1.0 + 0.5 * f_count)
        ram_penalty = (
            0.90
            if mp.resource_pressure_risk == "high"
            else (0.97 if mp.resource_pressure_risk == "moderate" else 1.0)
        )
        score = mp.predicted_relative_throughput * fail_penalty * ram_penalty
        raw_scored.append((cfg, mp, f_count, score))
    inference_cost_s = max(0.0, time.perf_counter() - inf_t0)

    # Sort deterministically: highest score first, tie-break by simplicity_key()
    raw_scored.sort(key=lambda item: (-item[3], item[0].simplicity_key()))

    ranked_predictions = tuple(
        CandidatePrediction(
            config=cfg,
            rank=idx,
            score=score,
            predicted_relative_throughput=mp.predicted_relative_throughput,
            predicted_relative_throughput_low=mp.predicted_relative_throughput_low,
            predicted_relative_throughput_high=mp.predicted_relative_throughput_high,
            predicted_batch_latency_s=mp.predicted_batch_latency_s,
            estimated_trial_cost_s=mp.estimated_trial_cost_s,
            estimated_startup_s=mp.estimated_startup_s,
            resource_pressure_risk=mp.resource_pressure_risk,
            historical_failure_count=f_count,
            model_source=mp.model_source,
            reasons=mp.reasons,
        )
        for idx, (cfg, mp, f_count, score) in enumerate(raw_scored, start=1)
    )

    min_dist = min(distances) if distances else None
    support_radius = getattr(model, "support_radius", None)
    if support_radius is None and hasattr(model, "residual_model") and model.residual_model:
        support_radius = model.residual_model.support_radius
    out_of_support = (
        min_dist is not None and support_radius is not None and min_dist > support_radius * 1.5
    )

    fallback_reasons: list[str] = []
    if prediction_error is not None:
        fallback_reasons.append(f"prediction error: {prediction_error}")
    if cold_start:
        fallback_reasons.append("cold start: no compatible historical benchmark records")
    elif insufficient_history:
        fallback_reasons.append(
            f"insufficient historical workloads "
            f"({len(distinct_workloads)} < {MIN_LEARNED_WORKLOADS})"
        )
    if protocol_incompat:
        fallback_reasons.append(
            f"{incompatible_count} stored record(s) use incompatible benchmark protocol(s)"
        )
    if env_changed:
        fallback_reasons.append(
            "no historical observations from the current hardware/OS environment"
        )
    if unseen_family:
        fallback_reasons.append(f"workload family {workload_family!r} is unseen in local history")
    if out_of_support:
        fallback_reasons.append(
            f"query feature distance ({min_dist:.2f}) exceeds historical training support"
        )

    if prediction_error is not None:
        level = "high"
    elif cold_start:
        level = "cold_start"
    elif insufficient_history or protocol_incompat or env_changed or out_of_support:
        level = "high"
    elif unseen_family or len(same_env_workloads) < MIN_LEARNED_WORKLOADS:
        level = "moderate"
    else:
        level = "low"

    # Recommend fallback to efficient when learned prediction errored or feature support is far OOD
    fallback_recommended = bool(
        prediction_error is not None
        or protocol_incompat
        or out_of_support
        or (cold_start and model_kind in {"learned_ridge", "learned_gbdt"})
    )
    uncertainty = PredictionUncertainty(
        level=level,
        cold_start=cold_start,
        insufficient_history=insufficient_history,
        unseen_workload_family=unseen_family,
        environment_changed=env_changed,
        protocol_incompatible=protocol_incompat,
        contradictory_predictions=False,
        prediction_error=prediction_error,
        compatible_records=len(compatible_success),
        compatible_workloads=len(distinct_workloads),
        same_environment_workloads=len(same_env_workloads),
        incompatible_records=incompatible_count,
        feature_distance=min_dist,
        fallback_recommended=fallback_recommended,
        fallback_strategy="efficient" if fallback_recommended else None,
        fallback_reasons=tuple(fallback_reasons),
    )

    return PredictionResult(
        fingerprint=fingerprint,
        requested_model_kind=model_kind,
        effective_model_kind=effective_kind,
        selection_metric=selection_metric,
        candidates=ranked_predictions,
        filtered_candidates=tuple(filtered_candidates),
        uncertainty=uncertainty,
        feature_extraction_cost_s=feature_extraction_cost_s,
        model_fit_cost_s=model_fit_cost_s,
        inference_cost_s=inference_cost_s,
    )


def predict_configurations(
    profile_result: ProfileResult,
    *,
    knowledge_store: KnowledgeStore | None = None,
    knowledge_directory: str | Path | None = None,
    selection_metric: str = "sustained",
    max_workers: int | None = None,
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
    max_ram_gb: float | None = None,
    model_kind: str = "hybrid",
    workload_family: str | None = None,
) -> PredictionResult:
    ext_t0 = time.perf_counter()
    fp = extract_fingerprint_from_profile(
        profile_result,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    ext_cost = max(0.0, time.perf_counter() - ext_t0)

    store = (
        knowledge_store
        if knowledge_store is not None
        else (
            KnowledgeStore(knowledge_directory)
            if knowledge_directory is not None
            else KnowledgeStore()
        )
    )
    records, _, _ = store.load_all()
    return predict_from_fingerprint(
        fp,
        records=records,
        selection_metric=selection_metric,
        max_workers=max_workers,
        max_ram_gb=max_ram_gb,
        model_kind=model_kind,
        workload_family=workload_family,
        feature_extraction_cost_s=ext_cost,
    )


def update_rankings_online(
    prediction: PredictionResult,
    observed: Sequence[ConfigMeasurement],
    *,
    selection_metric: str,
) -> tuple[PredictionResult, bool, str | None]:
    """Adjust remaining candidate rankings from live trials and detect contradictions."""
    from apdo.metrics import selection_value

    baseline_cfg = prediction.fingerprint.baseline_config
    by_cfg: dict[LoaderConfig, float] = {}
    for item in observed:
        if not item.succeeded or item.summary is None:
            continue
        val = selection_value(item.summary, selection_metric)
        if val is not None and math.isfinite(val) and val > 0.0:
            by_cfg[item.config] = val

    base_val = by_cfg.get(baseline_cfg)
    if base_val is None or base_val <= 0.0 or len(by_cfg) < 2:
        return prediction, False, None

    pred_by_cfg = {c.config: c for c in prediction.candidates}

    # Check for contradictory predictions on measured non-baseline candidates
    contradictory = False
    contradiction_reason: str | None = None
    mw_residuals: list[float] = []
    sw_residuals: list[float] = []

    for cfg, obs_val in by_cfg.items():
        if cfg == baseline_cfg:
            continue
        obs_rel = obs_val / base_val
        cand = pred_by_cfg.get(cfg)
        if cand is None:
            continue
        pred_rel = max(0.02, cand.predicted_relative_throughput)
        log_err = math.log(max(0.02, obs_rel)) - math.log(pred_rel)
        if cfg.num_workers > 0:
            mw_residuals.append(log_err)
        else:
            sw_residuals.append(log_err)

        # Directional contradiction: predicted win vs observed loss (or vice versa),
        # or large error when prediction and observation do not both agree on strong win/loss.
        both_strong_win = pred_rel >= 1.50 and obs_rel >= 1.50
        both_strong_loss = pred_rel <= 0.70 and obs_rel <= 0.70
        if (pred_rel >= 1.10 and obs_rel <= 0.90) or (pred_rel <= 0.90 and obs_rel >= 1.15):
            contradictory = True
            contradiction_reason = (
                f"contradictory prediction on {cfg.describe()}: predicted {pred_rel:.2f}x "
                f"vs observed {obs_rel:.2f}x"
            )
        elif abs(log_err) >= 0.85 and not (both_strong_win or both_strong_loss):
            contradictory = True
            contradiction_reason = (
                f"large prediction error on {cfg.describe()}: predicted {pred_rel:.2f}x "
                f"vs observed {obs_rel:.2f}x"
            )

    # Online residual calibration per worker family (single vs multi-worker)
    mw_shift = sum(mw_residuals) / len(mw_residuals) if mw_residuals else 0.0
    sw_shift = sum(sw_residuals) / len(sw_residuals) if sw_residuals else 0.0
    mw_shift = max(-1.2, min(1.2, mw_shift))
    sw_shift = max(-1.2, min(1.2, sw_shift))

    updated_list: list[tuple[CandidatePrediction, float]] = []
    for cand in prediction.candidates:
        if cand.config in by_cfg:
            obs_rel = by_cfg[cand.config] / base_val
            updated_list.append((cand, obs_rel))
        else:
            shift = mw_shift if cand.config.num_workers > 0 else sw_shift
            adj_rel = max(
                0.02,
                min(50.0, cand.predicted_relative_throughput * math.exp(0.65 * shift)),
            )
            adj_score = cand.score * (adj_rel / max(1e-6, cand.predicted_relative_throughput))
            updated_list.append(
                (
                    replace(
                        cand,
                        predicted_relative_throughput=adj_rel,
                        score=adj_score,
                        reasons=tuple(
                            dict.fromkeys(
                                cand.reasons + ("online-adjusted from observed live trials",)
                            )
                        ),
                    ),
                    adj_score,
                )
            )

    updated_list.sort(key=lambda pair: (-pair[1], pair[0].config.simplicity_key()))
    reranked = tuple(replace(cand, rank=idx) for idx, (cand, _) in enumerate(updated_list, start=1))

    unc = prediction.uncertainty
    if contradictory and contradiction_reason is not None:
        reasons = tuple(dict.fromkeys(unc.fallback_reasons + (contradiction_reason,)))
        unc = replace(
            unc,
            level="high",
            contradictory_predictions=True,
            fallback_recommended=True,
            fallback_strategy="efficient",
            fallback_reasons=reasons,
        )

    return (
        replace(prediction, candidates=reranked, uncertainty=unc),
        contradictory,
        contradiction_reason,
    )
