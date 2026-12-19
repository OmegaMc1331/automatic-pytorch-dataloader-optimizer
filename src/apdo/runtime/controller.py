from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from apdo._version import __version__
from apdo.config import BENCHMARK_PROTOCOL_VERSION, LoaderConfig
from apdo.errors import ConfigurationError
from apdo.loader import LoaderFactory
from apdo.metrics import median
from apdo.optimizer import resolve_device
from apdo.predictive.engine import PredictionResult, predict_from_fingerprint
from apdo.predictive.store import KnowledgeStore
from apdo.resources import available_cpu_count, collect_environment
from apdo.runtime.config import (
    RUNTIME_MODES,
    RUNTIME_SCHEMA_VERSION,
    RuntimeConstraints,
)
from apdo.runtime.drift import DriftEvent, DriftObservation, WorkloadDriftDetector
from apdo.runtime.economics import (
    AdaptationEconomicDecision,
    RuntimeEconomicsSummary,
    estimate_transition_cost_s,
    evaluate_adaptation_economics,
)
from apdo.runtime.monitor import (
    EpochMetrics,
    MonitoredEpochLoader,
    extract_fingerprint_from_runtime,
)
from apdo.runtime.report import (
    RuntimeRecommendation,
    RuntimeReport,
    StateTransitionEvent,
    TransitionRecord,
)
from apdo.runtime.transitions import EpochLoaderManager

_clock = time.perf_counter


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RuntimeOptimizer:
    """Opt-in runtime adaptive DataLoader controller operating strictly at epoch boundaries."""

    def __init__(
        self,
        *,
        dataloader: DataLoader | None = None,
        loader_factory: LoaderFactory | None = None,
        mode: str = "observe",
        device: str | torch.device = "auto",
        initial_config: LoaderConfig | None = None,
        planned_epochs: int | None = None,
        max_workers: int | None = None,
        max_adaptations: int = 5,
        min_expected_improvement: float = 0.08,
        min_expected_net_benefit_s: float = 0.0,
        max_ram_gb: float | None = None,
        drift_detector: str = "hybrid",
        allow_stochastic_adaptation: bool = False,
        knowledge_policy: str = "off",
        knowledge_directory: str | Path | None = None,
        predictive_model: str = "hybrid",
        sample_count_fn: Callable[[Any], int] | None = None,
        call_sampler_set_epoch: bool = False,
        seed: int = 42,
        constraints: RuntimeConstraints | None = None,
    ) -> None:
        if mode not in RUNTIME_MODES:
            raise ConfigurationError(f"mode must be one of {RUNTIME_MODES}")
        if constraints is not None:
            self._constraints = constraints
        else:
            self._constraints = RuntimeConstraints(
                max_workers=max_workers,
                max_adaptations=max_adaptations,
                min_expected_improvement=min_expected_improvement,
                min_expected_net_benefit_s=min_expected_net_benefit_s,
                max_ram_gb=max_ram_gb,
                drift_detector=drift_detector,
                allow_stochastic_adaptation=allow_stochastic_adaptation,
                knowledge_policy=knowledge_policy,
                knowledge_directory=knowledge_directory,
                predictive_model=predictive_model,
                planned_epochs=planned_epochs,
            )

        self._requested_mode = mode
        self._device = resolve_device(device)
        self._environment = collect_environment()
        self._seed = seed
        self._is_spawn = sys.platform == "win32" or sys.platform == "darwin"

        self._manager = EpochLoaderManager(
            dataloader=dataloader,
            loader_factory=loader_factory,
            initial_config=initial_config,
            sample_count_fn=sample_count_fn,
            stochastic_policy=self._constraints.effective_stochastic_policy,
            call_sampler_set_epoch=call_sampler_set_epoch,
        )

        self._warnings: list[str] = list(self._manager.safety_report.warnings)
        if mode == "adaptive" and not self._manager.safety_report.safe_for_automatic_adaptation:
            self._effective_mode = "recommend"
            self._warnings.extend(self._manager.safety_report.blocked_reasons)
        else:
            self._effective_mode = mode

        self._state = "observing" if self._effective_mode != "disabled" else "disabled"
        self._state_history: list[StateTransitionEvent] = []
        self._epochs: list[EpochMetrics] = []
        self._drift_events: list[DriftEvent] = []
        self._recommendations: list[RuntimeRecommendation] = []
        self._transitions: list[TransitionRecord] = []

        self._detector = WorkloadDriftDetector(
            method=self._constraints.drift_detector,
            window=self._constraints.drift_window,
            hysteresis=self._constraints.drift_hysteresis,
            cooldown_epochs=self._constraints.cooldown_epochs,
            sensitivity=self._constraints.drift_sensitivity,
            memory_pressure_threshold=self._constraints.max_memory_pressure_fraction,
        )

        self._current_target_config: LoaderConfig = self._manager.initial_config
        self._last_safe_config: LoaderConfig = self._manager.initial_config
        self._pending_config: LoaderConfig | None = None
        self._pending_kind: str | None = None
        self._pending_trigger: str = ""
        self._pending_reason: str = ""

        # Regression / stabilization & anti-oscillation tracking
        self._pre_transition_epoch_wall_s: float | None = None
        self._pre_transition_throughput: float | None = None
        self._pre_transition_mem_pressure: float | None = None
        self._stabilizing_epochs_seen = 0
        self._active_transition_index: int | None = None
        self._config_visit_counts: dict[LoaderConfig, int] = {self._manager.initial_config: 1}
        self._rejected_configs: set[LoaderConfig] = set()
        self._failed_configs: set[LoaderConfig] = set()
        self._observed_config_wall_s: dict[LoaderConfig, list[float]] = {}
        self._last_adaptation_epoch: int | None = None
        self._initial_eval_done = False

        # Cumulative economic accounting
        self._prediction_overhead_s = 0.0
        self._transition_overhead_s = 0.0
        self._exploration_cost_s = 0.0
        self._regression_loss_s = 0.0
        self._rollback_cost_s = 0.0
        self._adaptations_performed = 0
        self._rollbacks_performed = 0

        self._active_monitor: MonitoredEpochLoader | None = None
        self._knowledge_store: KnowledgeStore | None = (
            KnowledgeStore(self._constraints.knowledge_directory)
            if self._constraints.knowledge_policy != "off"
            else None
        )
        self._knowledge_records_written = 0
        self._closed = False

    @property
    def state(self) -> str:
        return self._state

    @property
    def mode(self) -> str:
        return self._effective_mode

    @property
    def requested_mode(self) -> str:
        return self._requested_mode

    @property
    def current_config(self) -> LoaderConfig:
        return self._manager.active_config

    @property
    def safety_report(self) -> Any:
        return self._manager.safety_report

    @property
    def constraints(self) -> RuntimeConstraints:
        return self._constraints

    def __enter__(self) -> RuntimeOptimizer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _set_state(self, epoch: int, new_state: str, reason: str) -> None:
        if new_state == self._state:
            return
        self._state_history.append(
            StateTransitionEvent(
                epoch=epoch,
                from_state=self._state,
                to_state=new_state,
                reason=reason,
                timestamp=_now_iso(),
            )
        )
        self._state = new_state

    def disable(self, reason: str = "Explicitly disabled by caller.") -> None:
        epoch = self._epochs[-1].epoch if self._epochs else -1
        self._pending_config = None
        self._pending_kind = None
        self._set_state(epoch, "disabled", reason)

    def record_step(self, duration_s: float | None = None, *, steps: int = 1) -> None:
        if self._active_monitor is not None:
            self._active_monitor.record_step(duration_s, steps=steps)

    @contextlib.contextmanager
    def step(self, *, steps: int = 1) -> Iterator[None]:
        t0 = _clock()
        try:
            yield
        finally:
            self.record_step(max(0.0, _clock() - t0), steps=steps)

    @contextlib.contextmanager
    def epoch(self, epoch_index: int) -> Iterator[MonitoredEpochLoader]:
        if isinstance(epoch_index, bool) or not isinstance(epoch_index, int) or epoch_index < 0:
            raise ConfigurationError("epoch_index must be a non-negative integer")
        if self._closed:
            raise ConfigurationError("RuntimeOptimizer has already been closed")

        prev_config = self._manager.active_config
        target_config = prev_config
        applying_kind: str | None = None
        applying_trigger = ""
        applying_reason = ""

        if (
            self._state in {"transition_pending", "rollback_pending"}
            and self._pending_config is not None
            and self._effective_mode == "adaptive"
        ):
            target_config = self._pending_config
            applying_kind = self._pending_kind
            applying_trigger = self._pending_trigger
            applying_reason = self._pending_reason
            self._pending_config = None
            self._pending_kind = None

        outcome = self._manager.acquire_for_epoch(
            epoch_index,
            target_config,
            fallback_config=self._last_safe_config,
        )

        # Record transition or recoverable fallback outcome strictly at epoch boundary
        if outcome.recovered_from_error is not None:
            self._failed_configs.add(target_config)
            self._rollback_cost_s += outcome.teardown_s + outcome.rebuild_s
            self._rollbacks_performed += 1
            self._transitions.append(
                TransitionRecord(
                    epoch=epoch_index,
                    kind="safe_fallback",
                    from_config=prev_config,
                    to_config=outcome.config,
                    trigger=applying_trigger or "loader_reconstruction_error",
                    reason=(
                        f"Recovered from failed transition to {target_config.describe()}: "
                        f"{outcome.recovered_from_error}"
                    ),
                    teardown_s=outcome.teardown_s,
                    rebuild_s=outcome.rebuild_s,
                    recovered_from_error=outcome.recovered_from_error,
                    outcome="failed_recovered",
                    timestamp=_now_iso(),
                )
            )
            self._warnings.append(
                f"Epoch {epoch_index}: configuration {target_config.describe()} failed "
                f"({outcome.recovered_from_error}); fell back to {outcome.config.describe()}."
            )
            self._set_state(epoch_index, "safe_fallback", "Recovered to last safe configuration.")
            self._active_transition_index = None
            self._detector.reset_for_new_config(epoch=epoch_index)
        elif applying_kind == "adaptation" and outcome.config != prev_config:
            self._adaptations_performed += 1
            self._last_adaptation_epoch = epoch_index
            self._transition_overhead_s += outcome.teardown_s + outcome.rebuild_s
            self._config_visit_counts[outcome.config] = (
                self._config_visit_counts.get(outcome.config, 0) + 1
            )
            self._transitions.append(
                TransitionRecord(
                    epoch=epoch_index,
                    kind="adaptation",
                    from_config=prev_config,
                    to_config=outcome.config,
                    trigger=applying_trigger,
                    reason=applying_reason,
                    teardown_s=outcome.teardown_s,
                    rebuild_s=outcome.rebuild_s,
                    outcome="applied",
                    timestamp=_now_iso(),
                )
            )
            self._active_transition_index = len(self._transitions) - 1
            self._stabilizing_epochs_seen = 0
            self._set_state(
                epoch_index,
                "adapted",
                f"Applied {outcome.config.describe()} at epoch {epoch_index} boundary.",
            )
            self._set_state(
                epoch_index,
                "stabilizing",
                f"Monitoring stabilization window for {outcome.config.describe()}.",
            )
            self._detector.reset_for_new_config(epoch=epoch_index)
        elif applying_kind == "rollback" and outcome.config != prev_config:
            self._rollbacks_performed += 1
            self._rollback_cost_s += outcome.teardown_s + outcome.rebuild_s
            self._transitions.append(
                TransitionRecord(
                    epoch=epoch_index,
                    kind="rollback",
                    from_config=prev_config,
                    to_config=outcome.config,
                    trigger=applying_trigger,
                    reason=applying_reason,
                    teardown_s=outcome.teardown_s,
                    rebuild_s=outcome.rebuild_s,
                    outcome="rolled_back",
                    timestamp=_now_iso(),
                )
            )
            self._active_transition_index = None
            self._set_state(
                epoch_index,
                "safe_fallback",
                f"Rolled back to safe configuration {outcome.config.describe()}.",
            )
            self._detector.reset_for_new_config(epoch=epoch_index)

        monitor = MonitoredEpochLoader(
            loader=outcome.loader,
            epoch=epoch_index,
            config=outcome.config,
            device=self._device,
            unbatched=self._manager.unbatched,
            sample_count_fn=self._manager.sample_count_fn,
            max_latency_samples=self._constraints.max_latency_samples_per_epoch,
            resource_interval_s=self._constraints.resource_sample_interval_s,
            enable_resource_monitor=self._constraints.enable_resource_monitor,
            enable_gpu_utilization=self._constraints.enable_gpu_utilization,
            seed=self._seed,
        )
        self._active_monitor = monitor
        exc_reason: str | None = None
        try:
            yield monitor
        except BaseException as exc:
            exc_reason = f"exception:{type(exc).__name__}"
            raise
        finally:
            self._active_monitor = None
            metrics = monitor.finalize(interrupted_reason=exc_reason)
            self._manager.release_epoch()
            self._epochs.append(metrics)
            if exc_reason is None:
                self._on_epoch_complete(metrics)

    def _on_epoch_complete(self, metrics: EpochMetrics) -> None:
        if not metrics.completed_cleanly:
            # Never adapt or judge regressions on truncated/early-exit epochs
            return

        self._observed_config_wall_s.setdefault(metrics.config, []).append(metrics.epoch_wall_s)

        if self._state == "disabled" or self._effective_mode == "observe":
            # Still run drift detection in observe mode for reporting visibility
            if self._effective_mode == "observe":
                obs = self._to_drift_observation(metrics)
                self._drift_events.extend(self._detector.update(obs))
            return

        # 1. Stabilization & regression protection after an applied adaptation
        if self._state == "stabilizing":
            self._handle_stabilization(metrics)
            return

        # Recover from safe_fallback back to normal observing after a clean epoch
        if self._state == "safe_fallback":
            self._set_state(
                metrics.epoch, "observing", "Clean epoch completed after safe fallback."
            )

        # 2. Drift detection on clean observing epochs
        obs = self._to_drift_observation(metrics)
        new_drifts = self._detector.update(obs)
        if new_drifts:
            self._drift_events.extend(new_drifts)

        # 3. Check whether evaluation should be triggered
        trigger: str | None = None
        memory_rescue = False
        if new_drifts:
            for ev in new_drifts:
                if ev.event_type == "memory_pressure_increase":
                    memory_rescue = True
                    trigger = f"drift:{ev.event_type}"
                    break
            if trigger is None:
                # Ignore compute_bound_shift if already num_workers=0
                actionable = [
                    ev
                    for ev in new_drifts
                    if not (
                        ev.event_type == "compute_bound_shift" and metrics.config.num_workers == 0
                    )
                ]
                if actionable:
                    trigger = f"drift:{actionable[0].event_type}"
                    # Clear previously rejected configs on genuine workload drift
                    self._rejected_configs.clear()

        clean_count = sum(1 for e in self._epochs if e.completed_cleanly)
        if (
            trigger is None
            and self._constraints.evaluate_initial_suboptimality
            and not self._initial_eval_done
            and clean_count >= self._constraints.min_stable_epochs
        ):
            self._initial_eval_done = True
            dwf = metrics.data_wait_fraction
            if dwf is None or dwf >= self._constraints.min_data_wait_fraction_for_adaptation:
                trigger = "initial_observation_window"

        if trigger is None:
            return

        # Respect cooldown unless hard memory rescue is required
        if (
            not memory_rescue
            and self._last_adaptation_epoch is not None
            and (metrics.epoch - self._last_adaptation_epoch) <= self._constraints.cooldown_epochs
        ):
            return

        self._evaluate_and_plan(metrics, trigger=trigger, memory_rescue=memory_rescue)

    def _to_drift_observation(self, metrics: EpochMetrics) -> DriftObservation:
        return DriftObservation(
            epoch=metrics.epoch,
            median_batch_latency_s=metrics.batch_latency.median_s,
            sample_throughput=metrics.sample_throughput,
            data_wait_fraction=metrics.data_wait_fraction,
            batch_cv=metrics.batch_latency.cv,
            host_memory_pressure_fraction=metrics.host_memory_pressure_fraction,
            cpu_utilization_ratio=metrics.process_cpu_utilization_ratio,
            epoch_wall_s=metrics.epoch_wall_s,
        )

    def _handle_stabilization(self, metrics: EpochMetrics) -> None:
        self._stabilizing_epochs_seen += 1
        ref_wall = self._pre_transition_epoch_wall_s
        mem_delta = (
            metrics.host_memory_pressure_fraction - self._pre_transition_mem_pressure
            if (
                metrics.host_memory_pressure_fraction is not None
                and self._pre_transition_mem_pressure is not None
            )
            else None
        )
        mem_exceeded = (
            metrics.host_memory_pressure_fraction is not None
            and metrics.host_memory_pressure_fraction
            >= self._constraints.max_memory_pressure_fraction
            and metrics.config.num_workers > self._last_safe_config.num_workers
            and (
                mem_delta is None
                or mem_delta >= 0.04
                or metrics.host_memory_pressure_fraction >= 0.96
            )
        )
        ram_limit_exceeded = False
        if self._constraints.max_ram_gb is not None:
            limit_bytes = int(self._constraints.max_ram_gb * (1024**3))
            total_rss = (metrics.parent_peak_rss_bytes or 0) + (
                metrics.worker_peak_rss_sum_bytes or 0
            )
            ram_limit_exceeded = total_rss > limit_bytes

        regressed = False
        reg_reason = ""
        if mem_exceeded or ram_limit_exceeded:
            regressed = True
            reg_reason = "Adapted configuration exceeded runtime memory constraint."
        elif ref_wall is not None and ref_wall > 0.0:
            # Exclude one-time worker spawn overhead on the first epoch of
            # persistent_workers=True so subsequent persistent epochs can amortize it
            effective_wall = metrics.epoch_wall_s
            if (
                metrics.config.persistent_workers
                and self._stabilizing_epochs_seen == 1
                and metrics.worker_startup_estimate_s is not None
            ):
                effective_wall = max(0.0, effective_wall - metrics.worker_startup_estimate_s)

            slowdown = (effective_wall - ref_wall) / ref_wall
            if slowdown >= self._constraints.regression_threshold:
                regressed = True
                self._regression_loss_s += max(0.0, metrics.epoch_wall_s - ref_wall)
                reg_reason = (
                    f"Epoch duration regressed {slowdown * 100:+.1f}% "
                    f"({ref_wall:.3f}s -> {effective_wall:.3f}s effective, "
                    f"{metrics.epoch_wall_s:.3f}s wall), exceeding "
                    f"regression_threshold={self._constraints.regression_threshold * 100:.1f}%."
                )

        if regressed:
            self._rejected_configs.add(metrics.config)
            self._update_transition_outcome(metrics, ref_wall, "rolled_back")
            self._set_state(metrics.epoch, "regression_detected", reg_reason)
            self._pending_config = self._last_safe_config
            self._pending_kind = "rollback"
            self._pending_trigger = "regression_detected"
            self._pending_reason = reg_reason
            self._set_state(
                metrics.epoch,
                "rollback_pending",
                f"Scheduled rollback to {self._last_safe_config.describe()} for next epoch.",
            )
            return

        if self._stabilizing_epochs_seen >= self._constraints.stabilization_epochs:
            # Confirm adaptation as new safe baseline
            if ref_wall is not None and metrics.epoch_wall_s > ref_wall:
                self._exploration_cost_s += max(0.0, metrics.epoch_wall_s - ref_wall)
            self._last_safe_config = metrics.config
            self._update_transition_outcome(metrics, ref_wall, "confirmed_beneficial")
            self._active_transition_index = None
            self._set_state(
                metrics.epoch,
                "observing",
                f"Stabilized on {metrics.config.describe()}; updated safe baseline.",
            )

    def _update_transition_outcome(
        self,
        metrics: EpochMetrics,
        ref_wall: float | None,
        outcome: str,
    ) -> None:
        idx = self._active_transition_index
        if idx is None or idx >= len(self._transitions):
            return
        prev = self._transitions[idx]
        delta_s = (ref_wall - metrics.epoch_wall_s) if ref_wall is not None else None
        speedup = (
            (ref_wall / metrics.epoch_wall_s) if (ref_wall and metrics.epoch_wall_s > 0) else None
        )
        self._transitions[idx] = TransitionRecord(
            epoch=prev.epoch,
            kind=prev.kind,
            from_config=prev.from_config,
            to_config=prev.to_config,
            trigger=prev.trigger,
            reason=prev.reason,
            teardown_s=prev.teardown_s,
            rebuild_s=prev.rebuild_s,
            recovered_from_error=prev.recovered_from_error,
            observed_delta_epoch_s=delta_s,
            observed_speedup=speedup,
            outcome=outcome,
            timestamp=prev.timestamp,
        )

    def _evaluate_and_plan(
        self,
        metrics: EpochMetrics,
        *,
        trigger: str,
        memory_rescue: bool,
    ) -> None:
        self._set_state(metrics.epoch, "evaluating", f"Evaluating candidates ({trigger}).")
        t_pred0 = _clock()
        remaining_horizon = (
            max(1, self._constraints.planned_epochs - (metrics.epoch + 1))
            if self._constraints.planned_epochs is not None
            else None
        )
        fp = extract_fingerprint_from_runtime(
            epoch_metrics=metrics,
            environment=self._environment,
            device=self._device,
            input_kind=self._manager.input_kind,
            dataset_size=self._manager.dataset_size,
            batch_size=self._manager.batch_size,
            expected_batches=self._manager.expected_batches,
            sampler_type=self._manager.sampler_type,
            drop_last=self._manager.drop_last,
            has_custom_collate=self._manager.has_custom_collate,
            planned_epochs=remaining_horizon,
        )

        records = ()
        if self._knowledge_store is not None and self._constraints.knowledge_policy in {
            "read",
            "read_write",
        }:
            loaded, _, _ = self._knowledge_store.load_all()
            records = tuple(r for r in loaded if r.provenance != "runtime_confounded")

        max_w = (
            self._constraints.max_workers
            if self._constraints.max_workers is not None
            else min(8, max(1, available_cpu_count()))
        )
        # On CPU contention increase or memory rescue, cap candidate workers below current
        if (
            memory_rescue or trigger == "drift:cpu_contention_increase"
        ) and metrics.config.num_workers > 0:
            max_w = min(max_w, max(0, metrics.config.num_workers // 2))

        prediction: PredictionResult = predict_from_fingerprint(
            fp,
            records=records,
            selection_metric="amortized",
            max_workers=max_w,
            max_ram_gb=self._constraints.max_ram_gb,
            model_kind=self._constraints.predictive_model,
        )
        self._prediction_overhead_s += max(0.0, _clock() - t_pred0)

        # Pick best eligible candidate avoiding failed/rejected/oscillating configs
        chosen_cand = None
        for cand in prediction.candidates:
            cfg = cand.config
            if cfg == metrics.config:
                continue
            if cfg in self._failed_configs or cfg in self._rejected_configs:
                continue
            visits = self._config_visit_counts.get(cfg, 0)
            if visits > self._constraints.max_oscillation_revisits:
                continue
            if memory_rescue and cfg.num_workers >= metrics.config.num_workers:
                continue
            # Prefer persistent_workers=True when remaining planned epochs >= 3 and nw > 0
            chosen_cand = cand
            break

        # If memory rescue requested and predictor didn't rank a lower-worker config, construct nw=0
        if chosen_cand is None and memory_rescue and metrics.config.num_workers > 0:
            target = LoaderConfig(num_workers=0, pin_memory=metrics.config.pin_memory)
            if target not in self._failed_configs:
                est_trans = estimate_transition_cost_s(
                    metrics.config,
                    target,
                    observed_worker_startup_s=metrics.worker_startup_estimate_s,
                    observed_teardown_s=metrics.teardown_s,
                    is_spawn_platform=self._is_spawn,
                )
                decision = evaluate_adaptation_economics(
                    current_config=metrics.config,
                    candidate_config=target,
                    current_epoch_wall_s=metrics.epoch_wall_s,
                    data_wait_fraction=metrics.data_wait_fraction,
                    predicted_loader_speedup=1.0,
                    estimated_transition_cost_s=est_trans,
                    cumulative_overhead_s=self._cumulative_overhead_s(),
                    total_training_wall_s=self._total_training_wall_s(),
                    adaptations_performed=self._adaptations_performed,
                    current_epoch=metrics.epoch,
                    constraints=self._constraints,
                    memory_pressure_rescue=True,
                )
                self._finalize_decision(
                    metrics=metrics,
                    candidate_config=target,
                    predicted_speedup=1.0,
                    decision=decision,
                    uncertainty=prediction.uncertainty,
                    trigger=trigger,
                )
                return

        if chosen_cand is None:
            self._set_state(metrics.epoch, "observing", "No eligible alternative candidate found.")
            return

        # Re-calibrate predicted speedup conservatively if we already observed this candidate before
        predicted_speedup = max(0.05, float(chosen_cand.predicted_relative_throughput))
        if chosen_cand.config in self._observed_config_wall_s:
            obs_wall = float(median(self._observed_config_wall_s[chosen_cand.config]) or 0.0)
            if obs_wall > 0.0 and metrics.epoch_wall_s > 0.0:
                empirical_speedup = metrics.epoch_wall_s / obs_wall
                predicted_speedup = min(predicted_speedup, empirical_speedup)

        est_trans = estimate_transition_cost_s(
            metrics.config,
            chosen_cand.config,
            observed_worker_startup_s=metrics.worker_startup_estimate_s,
            observed_teardown_s=metrics.teardown_s,
            predicted_startup_s=chosen_cand.estimated_startup_s,
            is_spawn_platform=self._is_spawn,
        )
        decision = evaluate_adaptation_economics(
            current_config=metrics.config,
            candidate_config=chosen_cand.config,
            current_epoch_wall_s=metrics.epoch_wall_s,
            data_wait_fraction=metrics.data_wait_fraction,
            predicted_loader_speedup=predicted_speedup,
            estimated_transition_cost_s=est_trans,
            cumulative_overhead_s=self._cumulative_overhead_s(),
            total_training_wall_s=self._total_training_wall_s(),
            adaptations_performed=self._adaptations_performed,
            current_epoch=metrics.epoch,
            constraints=self._constraints,
            memory_pressure_rescue=memory_rescue,
            speedup_already_end_to_end=(fp.benchmark_mode == "training"),
        )
        self._finalize_decision(
            metrics=metrics,
            candidate_config=chosen_cand.config,
            predicted_speedup=predicted_speedup,
            decision=decision,
            uncertainty=prediction.uncertainty,
            trigger=trigger,
        )

    def _finalize_decision(
        self,
        *,
        metrics: EpochMetrics,
        candidate_config: LoaderConfig,
        predicted_speedup: float,
        decision: AdaptationEconomicDecision,
        uncertainty: Any,
        trigger: str,
    ) -> None:
        will_apply = decision.approved and self._effective_mode == "adaptive"
        rec = RuntimeRecommendation(
            epoch=metrics.epoch,
            current_config=metrics.config,
            recommended_config=candidate_config,
            trigger=trigger,
            applied=will_apply,
            reason=decision.reason,
            predicted_loader_speedup=predicted_speedup,
            economic_decision=decision,
            uncertainty=uncertainty,
            timestamp=_now_iso(),
        )
        self._recommendations.append(rec)

        if will_apply:
            # Capture pre-transition baseline from recent clean epochs on current config
            recent_same = [
                e.epoch_wall_s
                for e in self._epochs[-3:]
                if e.completed_cleanly and e.config == metrics.config
            ]
            self._pre_transition_epoch_wall_s = (
                float(median(recent_same)) if recent_same else metrics.epoch_wall_s
            )
            self._pre_transition_throughput = metrics.sample_throughput
            self._pre_transition_mem_pressure = metrics.host_memory_pressure_fraction
            self._last_safe_config = metrics.config
            self._pending_config = candidate_config
            self._pending_kind = "adaptation"
            self._pending_trigger = trigger
            self._pending_reason = decision.reason
            self._set_state(
                metrics.epoch,
                "transition_pending",
                f"Scheduled {candidate_config.describe()} for next epoch ({trigger}).",
            )
        else:
            self._set_state(
                metrics.epoch,
                "observing",
                (
                    f"Recommended {candidate_config.describe()} without applying "
                    f"(mode={self._effective_mode}, approved={decision.approved})."
                ),
            )

    def _monitoring_overhead_s(self) -> float:
        return sum(e.monitoring_overhead_s for e in self._epochs)

    def _total_training_wall_s(self) -> float:
        return sum(e.epoch_wall_s for e in self._epochs)

    def _cumulative_overhead_s(self) -> float:
        return (
            self._monitoring_overhead_s()
            + self._prediction_overhead_s
            + self._transition_overhead_s
            + self._rollback_cost_s
        )

    def _build_economics(self) -> RuntimeEconomicsSummary:
        mon_s = self._monitoring_overhead_s()
        wall_s = self._total_training_wall_s()
        total_ov = (
            mon_s
            + self._prediction_overhead_s
            + self._transition_overhead_s
            + self._rollback_cost_s
        )
        mon_frac = (mon_s / wall_s) if wall_s > 0.0 else None
        tot_frac = (total_ov / wall_s) if wall_s > 0.0 else None

        # Observational counterfactual savings vs initial config clean epoch median
        init_walls = [
            e.epoch_wall_s
            for e in self._epochs
            if e.completed_cleanly and e.config == self._manager.initial_config
        ]
        adapted_epochs = [
            e
            for e in self._epochs
            if e.completed_cleanly and e.config != self._manager.initial_config
        ]
        est_gross: float | None = None
        est_net: float | None = None
        proj_rem_net: float | None = None
        if init_walls and adapted_epochs:
            base_ep_s = float(median(init_walls) or init_walls[0])
            est_gross = sum(base_ep_s - e.epoch_wall_s for e in adapted_epochs)
            est_net = est_gross - total_ov
            if self._constraints.planned_epochs is not None:
                rem = max(0, self._constraints.planned_epochs - len(self._epochs))
                last_wall = adapted_epochs[-1].epoch_wall_s
                proj_rem_net = est_net + rem * (base_ep_s - last_wall)

        return RuntimeEconomicsSummary(
            monitoring_overhead_s=mon_s,
            prediction_overhead_s=self._prediction_overhead_s,
            transition_overhead_s=self._transition_overhead_s,
            exploration_cost_s=self._exploration_cost_s,
            regression_loss_s=self._regression_loss_s,
            rollback_cost_s=self._rollback_cost_s,
            total_runtime_overhead_s=total_ov,
            total_training_wall_s=wall_s,
            monitoring_overhead_fraction=mon_frac,
            total_overhead_fraction=tot_frac,
            adaptations_performed=self._adaptations_performed,
            rollbacks_performed=self._rollbacks_performed,
            estimated_realized_gross_savings_s=est_gross,
            estimated_realized_net_savings_s=est_net,
            projected_remaining_net_savings_s=proj_rem_net,
            observational_caveat=(
                "Realized savings compare adapted epochs against initial-configuration epochs "
                "within the same training run and may be confounded by runtime drift; use "
                "alternating independent full-training runs for causal confirmation."
            ),
        )

    def _persist_runtime_knowledge(self) -> int:
        if (
            self._knowledge_store is None
            or self._constraints.knowledge_policy not in {"write", "read_write"}
            or not self._epochs
        ):
            return 0
        try:
            written = self._knowledge_store.record_runtime_observations(
                epochs=self._epochs,
                transitions=self._transitions,
                drift_events=self._drift_events,
                failed_configs=tuple(self._failed_configs),
                rejected_configs=tuple(self._rejected_configs),
                environment=self._environment,
                device=self._device,
                input_kind=self._manager.input_kind,
                dataset_size=self._manager.dataset_size,
                batch_size=self._manager.batch_size,
                expected_batches=self._manager.expected_batches,
                sampler_type=self._manager.sampler_type,
                drop_last=self._manager.drop_last,
                has_custom_collate=self._manager.has_custom_collate,
                planned_epochs=self._constraints.planned_epochs,
                initial_config=self._manager.initial_config,
            )
            self._knowledge_records_written += written
            return written
        except Exception as exc:
            self._warnings.append(f"Failed to write runtime knowledge records: {exc}")
            return 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._manager.close()
        self._persist_runtime_knowledge()

    def report(self) -> RuntimeReport:
        return RuntimeReport(
            schema_version=RUNTIME_SCHEMA_VERSION,
            apdo_version=__version__,
            benchmark_protocol_version=BENCHMARK_PROTOCOL_VERSION,
            requested_mode=self._requested_mode,
            effective_mode=self._effective_mode,
            final_state=self._state,
            device=str(self._device),
            environment=self._environment,
            constraints=self._constraints,
            safety=self._manager.safety_report,
            initial_config=self._manager.initial_config,
            final_config=self._manager.active_config,
            epochs=tuple(self._epochs),
            drift_events=tuple(self._drift_events),
            recommendations=tuple(self._recommendations),
            transitions=tuple(self._transitions),
            state_history=tuple(self._state_history),
            economics=self._build_economics(),
            total_samples_processed=sum(e.samples_processed for e in self._epochs),
            total_batches_processed=sum(e.batches_processed for e in self._epochs),
            total_optimizer_steps_recorded=sum(e.optimizer_steps_recorded for e in self._epochs),
            knowledge_records_written=self._knowledge_records_written,
            warnings=tuple(self._warnings),
            created_at=_now_iso(),
        )

    def summary(self) -> str:
        return self.report().summary()

    def to_json(self, path: str | Path) -> Path:
        return self.report().to_json(path)

    def to_html(self, path: str | Path) -> Path:
        return self.report().to_html(path)
