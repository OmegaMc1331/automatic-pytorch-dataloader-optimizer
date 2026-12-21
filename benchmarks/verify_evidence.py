from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

EXPECTED_SCHEMA = 5
EXPECTED_PROTOCOL = "6.0"
EXPECTED_DISTRIBUTED_PROTOCOL = "1.4"
REQUIRED_DOCUMENTS = (
    "search-grid/summary.json",
    "search-adaptive/summary.json",
    "economics/summary.json",
    "training/training.json",
    "training/summary.json",
    "distributed_qualification_long.json",
    "distributed_strict_rejection.json",
)
V091_DOCUMENTS = (
    "distributed_four_rank.json",
    "stress20.json",
)
V1_DOCUMENTS = (
    "training/training.json",
    "training/summary.json",
    "economics/summary.json",
    "distributed_two_rank.json",
    "stress20.json",
)
V110_DOCUMENTS = (
    "candidate-pruning/nw0_dominant_grid.json",
    "candidate-pruning/nw0_dominant_adaptive.json",
    "candidate-pruning/nw0_dominant_efficient.json",
    "candidate-pruning/cpu_heavy_efficient.json",
    "budget/efficient_budget_45s.json",
    "compute-bound/compute_bound_efficient.json",
    "compute-bound/compute_bound_adaptive.json",
    "stress/stress20.json",
)
V111_DOCUMENTS = (
    "root-cause/v110_reproductions.json",
    "root-cause/v111_after_fixes.json",
    "lifecycle/coverage_matrix.json",
    "economics/controlled_profitable_adoption.json",
    "budget/controlled_budget_60s.json",
    "representativeness/controlled_capped_profitable.json",
    "external-projects/project_c_timeseries/apdo_efficient_profitable_25ep.json",
    "external-projects/project_c_timeseries/apdo_efficient_profitable_3ep.json",
    "external-projects/project_a_cv/apdo_capped64_profitable.json",
    "external-projects/project_b_nlp/apdo_real_mrpc_training.json",
    "external-projects/project_d_lightning/apdo_efficient_profitable.json",
    "stress/stress20.json",
)
V120_DOCUMENTS = (
    "controlled-workloads/cpu_heavy_transform_instrumented.json",
    "controlled-workloads/cpu_heavy_transform_uninstrumented_negative.json",
    "controlled-workloads/compute_heavy_training.json",
    "controlled-workloads/transfer_heavy_cuda.json",
    "diagnostics/controlled_summary.json",
    "latency/latency_distributions.json",
    "lifecycle/persistent_comparison.json",
    "instrumentation/stage_breakdown_samples.json",
    "resources/resource_snapshots.json",
    "overhead/overhead_summary.json",
    "external-projects/project_c_timeseries/summary.json",
    "external-projects/project_b_nlp/summary.json",
    "external-projects/project_a_cv/summary.json",
    "external-projects/project_d_lightning/summary.json",
    "stress/profiler_stress20.json",
    "compatibility/hardware_inventory.json",
    "compatibility/pip-audit-project.json",
)
V130_DOCUMENTS = (
    "training-data/corpus_summary.json",
    "training-data/corpus_export.json",
    "model-evaluation/lowfo_evaluation.json",
    "search-comparison/comparison_summary.json",
    "external-projects/project_a_cv/summary.json",
    "external-projects/project_b_nlp/summary.json",
    "external-projects/project_c_timeseries/summary.json",
    "external-projects/project_d_lightning/summary.json",
    "stress/predictive_stress20.json",
    "compatibility/hardware_inventory.json",
    "compatibility/pip-audit-project.json",
    "release_gates.json",
)
V140_DOCUMENTS = (
    "drift/drift_comparison.json",
    "overhead/monitoring_overhead.json",
    "controlled/controlled_summary.json",
    "external-projects/project_a_cv/summary.json",
    "external-projects/project_b_nlp/summary.json",
    "external-projects/project_c_timeseries/summary.json",
    "stress/runtime_stress20.json",
    "compatibility/hardware_inventory.json",
    "compatibility/pip-audit-project.json",
    "release_gates.json",
)
V150_DOCUMENTS = (
    "controlled/controlled_summary.json",
    "batched/batched_qualification.json",
    "external-projects/project_a_cv/summary.json",
    "external-projects/project_b_nlp/summary.json",
    "external-projects/project_c_timeseries/summary.json",
    "stress/pipeline_stress20.json",
    "compatibility/hardware_inventory.json",
    "compatibility/pip-audit-project.json",
    "release_gates.json",
)


def _load(path: Path, errors: list[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"{path}: invalid JSON: {type(exc).__name__}: {exc}")
        return None


def _check_report(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    if payload.get("schema_version") != EXPECTED_SCHEMA:
        errors.append(f"{path}: schema_version is not {EXPECTED_SCHEMA}")
    protocol = payload.get("protocol") or {}
    if protocol.get("protocol_version") != EXPECTED_PROTOCOL:
        errors.append(f"{path}: protocol_version is not {EXPECTED_PROTOCOL}")


def _check_training(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    settings = payload.get("settings") or {}
    environment = payload.get("environment") or {}
    training = payload.get("training") or {}
    requested = settings.get("requested_device")
    resolved = settings.get("device")
    if requested != resolved:
        errors.append(
            f"{path}: requested device {requested!r} does not match resolved {resolved!r}"
        )
    if resolved == "cuda" and not environment.get("cuda_available"):
        errors.append(f"{path}: device is cuda but cuda_available is false")
    if resolved == "cuda" and not environment.get("cuda_devices"):
        errors.append(f"{path}: device is cuda but no CUDA devices are recorded")
    natural_batches = settings.get("dataset_size", 0) // max(1, settings.get("batch_size", 1))
    expected = settings.get("expected_batches")
    if not isinstance(expected, int) or expected < 1:
        errors.append(f"{path}: expected_batches is not a positive integer")
    elif expected < natural_batches:
        for label in ("baseline", "selected"):
            summary = (training.get(label) or {}).get("summary") or {}
            if summary.get("full_epoch") is True:
                errors.append(f"{path}: {label} claims a full epoch but measurements are capped")
    for label in ("baseline", "selected"):
        summary = (training.get(label) or {}).get("summary") or {}
        if summary.get("full_epoch") is False and expected == natural_batches:
            errors.append(f"{path}: {label} reports a partial epoch despite a full batch plan")
    _check_profitability(path, training.get("profitability") or {}, errors)


def _check_profitability(path: Path, estimate: dict[str, Any], errors: list[str]) -> None:
    status = estimate.get("status")
    net = estimate.get("net_savings_s")
    if status == "not_profitable" and isinstance(net, (int, float)) and net > 0:
        errors.append(f"{path}: not_profitable status has positive net savings")
    if status == "profitable" and isinstance(net, (int, float)) and net <= 0:
        errors.append(f"{path}: profitable status has non-positive net savings")
    conservative = estimate.get("conservative_net_savings_s")
    optimistic = estimate.get("optimistic_net_savings_s")
    if all(isinstance(item, (int, float)) for item in (net, conservative, optimistic)):
        if net > optimistic + 1e-9:
            errors.append(f"{path}: net savings exceed the optimistic bound")
        if net < conservative - 1e-9:
            errors.append(f"{path}: net savings are below the conservative bound")
    if isinstance(net, (int, float)) and not math.isfinite(net):
        errors.append(f"{path}: net savings is not finite")


def _check_summary(path: Path, payload: list[dict[str, Any]], errors: list[str]) -> None:
    if not isinstance(payload, list) or not payload:
        errors.append(f"{path}: summary is not a non-empty list")
        return
    for index, item in enumerate(payload):
        valid = item.get("validation_valid_pairs")
        planned = item.get("validation_planned_pairs")
        if isinstance(valid, int) and isinstance(planned, int) and valid > planned:
            errors.append(f"{path}: entry {index} has more valid pairs than planned")
        confirmed = item.get("validation_status") == "confirmed"
        if confirmed and item.get("validation_incomplete") is True:
            errors.append(f"{path}: entry {index} is confirmed but validation is incomplete")
        _check_profitability(path, item.get("profitability") or {}, errors)


def _check_distributed(
    path: Path,
    payload: dict[str, Any],
    errors: list[str],
    *,
    world_size: int,
) -> None:
    _check_report(path, payload, errors)
    distributed = payload.get("distributed") or {}
    if distributed.get("protocol_version") != EXPECTED_DISTRIBUTED_PROTOCOL:
        errors.append(f"{path}: distributed protocol is not {EXPECTED_DISTRIBUTED_PROTOCOL}")
    if distributed.get("world_size") != world_size:
        errors.append(f"{path}: world_size is not {world_size}")
    if distributed.get("backend") != "gloo":
        errors.append(f"{path}: backend is not gloo")
    if distributed.get("device") != "cpu":
        errors.append(f"{path}: device is not cpu")
    if not distributed.get("single_node_verified"):
        errors.append(f"{path}: single-node topology is not verified")
    if distributed.get("sample_accounting_verified") is not True:
        errors.append(f"{path}: sample accounting is not verified")


def _check_four_rank(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    _check_distributed(path, payload, errors, world_size=4)


def _check_two_rank(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    _check_distributed(path, payload, errors, world_size=2)


def _check_stress(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    runs = payload.get("runs")
    successes = payload.get("successes")
    failures = payload.get("failures")
    records = payload.get("records")
    if not isinstance(runs, int) or runs < 20:
        errors.append(f"{path}: fewer than 20 planned stress runs")
    if not isinstance(successes, int) or not isinstance(failures, int):
        errors.append(f"{path}: stress success/failure counts are missing")
    elif runs != successes + failures:
        errors.append(f"{path}: stress counts do not add up")
    if failures:
        errors.append(f"{path}: stress qualification contains failures")
    if not isinstance(records, list) or len(records) != runs:
        errors.append(f"{path}: stress records do not match the planned run count")
        return
    for record in records:
        if record.get("success") is not True:
            errors.append(f"{path}: stress run {record.get('run')} did not succeed")
        duration = record.get("duration_s")
        if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            errors.append(f"{path}: stress run {record.get('run')} has an invalid duration")


def _check_v110_report(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    _check_report(path, payload, errors)
    _check_profitability(path, payload.get("profitability") or {}, errors)

    trace = payload.get("search_trace") or {}
    stages = trace.get("stages") or []
    recalc_measured = sum(
        1
        for stage in stages
        for cand in stage.get("candidates") or ()
        if cand.get("status") in {"screened", "promoted", "not_promoted", "finalist", "validated"}
    )
    if trace.get("measured_count") != recalc_measured:
        errors.append(
            f"{path}: search_trace.measured_count={trace.get('measured_count')} "
            f"!= recalculated {recalc_measured}"
        )
    pruned = trace.get("pruned_candidates") or []
    if trace.get("pruned_count") != len(pruned):
        errors.append(
            f"{path}: search_trace.pruned_count={trace.get('pruned_count')} != {len(pruned)}"
        )
    for item in pruned:
        if item.get("measured_rounds") != 0 or item.get("selection_value") is not None:
            errors.append(f"{path}: pruned candidate has fabricated measurement values")

    val = payload.get("validation") or {}
    obs = val.get("observations") or []
    valid_obs = [item for item in obs if item.get("valid") is True]
    if val.get("completed_pairs") != len(obs):
        errors.append(
            f"{path}: validation.completed_pairs={val.get('completed_pairs')} != {len(obs)}"
        )
    if val.get("valid_pairs") != len(valid_obs):
        errors.append(
            f"{path}: validation.valid_pairs={val.get('valid_pairs')} != {len(valid_obs)}"
        )
    if val.get("status") == "confirmed" and val.get("valid_pairs", 0) < 8:
        errors.append(f"{path}: confirmed status with fewer than 8 valid pairs")

    budget = payload.get("budget") or {}
    budget_s = budget.get("budget_s")
    elapsed_s = budget.get("elapsed_s")
    overrun_s = budget.get("budget_overrun_s")
    if isinstance(budget_s, (int, float)) and isinstance(elapsed_s, (int, float)):
        expected_overrun = max(0.0, elapsed_s - budget_s)
        if isinstance(overrun_s, (int, float)) and abs(overrun_s - expected_overrun) > 1e-3:
            errors.append(
                f"{path}: budget_overrun_s={overrun_s} != "
                f"max(0, elapsed - budget)={expected_overrun}"
            )

    prof = payload.get("profitability") or {}
    gross = prof.get("gross_future_savings_s")
    cost = prof.get("optimization_cost_s")
    net = prof.get("net_savings_s")
    if (
        all(isinstance(v, (int, float)) for v in (gross, cost, net))
        and abs((gross - cost) - net) > 1e-3
    ):
        errors.append(f"{path}: net_savings_s={net} != gross({gross}) - cost({cost})")

    pred_v = budget.get("predicted_validation_cost_s")
    act_v = budget.get("actual_validation_cost_s")
    err_v = budget.get("validation_reservation_error_s")
    if (
        all(isinstance(v, (int, float)) for v in (pred_v, act_v, err_v))
        and abs((act_v - pred_v) - err_v) > 1e-3
    ):
        errors.append(
            f"{path}: validation_reservation_error_s={err_v} != "
            f"actual({act_v}) - predicted({pred_v})"
        )


def _check_v111_aux(path: Path, relative: str, payload: dict[str, Any], errors: list[str]) -> None:
    if relative.endswith("v110_reproductions.json"):
        repros = payload.get("reproductions") or {}
        if not repros or not all(v.get("bug_confirmed") is True for v in repros.values()):
            errors.append(f"{path}: expected all v1.1.0 baseline defect reproductions confirmed")
    elif relative.endswith("v111_after_fixes.json"):
        repros = payload.get("reproductions") or {}
        if not repros or not all(v.get("bug_confirmed") is False for v in repros.values()):
            errors.append(
                f"{path}: expected all v1.1.1 post-fix checks to report bug_confirmed=False"
            )
    elif relative.endswith("coverage_matrix.json"):
        rows = payload.get("rows") or []
        if len(rows) < 25:
            errors.append(f"{path}: expected at least 25 coverage matrix evaluations")
        for row in rows:
            actual = row.get("actual_full_epoch_s")
            proj = row.get("projected_first_epoch_s")
            bias = row.get("signed_bias_s")
            if (
                all(isinstance(v, (int, float)) for v in (actual, proj, bias))
                and abs((proj - actual) - bias) > 1e-4
            ):
                errors.append(f"{path}: signed_bias_s mismatch in {row.get('scenario')}")


def _check_v120_document(
    path: Path, relative: str, payload: dict[str, Any], errors: list[str]
) -> None:
    import statistics

    if relative.startswith("controlled-workloads/"):
        if payload.get("report_type") != "apdo_profile":
            errors.append(f"{path}: report_type is not 'apdo_profile'")
        if payload.get("schema_version") != "1.0":
            errors.append(f"{path}: schema_version is not '1.0'")
        metrics = payload.get("metrics") or {}
        bl = metrics.get("batch_latency") or {}
        if bl.get("count", 0) < 1:
            errors.append(f"{path}: batch_latency.count < 1")
        p50, p95, p99 = bl.get("p50_s"), bl.get("p95_s"), bl.get("p99_s")
        if all(isinstance(v, (int, float)) for v in (p50, p95, p99)) and not (
            p50 <= p95 <= p99 + 1e-12
        ):
            errors.append(f"{path}: percentile ordering violated ({p50}, {p95}, {p99})")
        if (
            payload.get("mode") == "loader"
            and (payload.get("bottlenecks") or {}).get("classification") == "compute_bound"
        ):
            errors.append(f"{path}: loader-only profile must never classify as compute_bound")
    elif relative == "diagnostics/controlled_summary.json":
        if not payload or any(not item.get("passed") for item in payload.values()):
            errors.append(f"{path}: one or more controlled diagnostic cases failed")
    elif relative == "overhead/overhead_summary.json":
        for key in ("cpu_transform_workload", "cuda_representative_training_workload"):
            block = payload.get(key)
            if not isinstance(block, dict):
                continue
            raw = block.get("raw_runs_s") or {}
            base_vals = raw.get("unprofiled") or []
            if len(base_vals) < 3:
                errors.append(f"{path}: {key} has fewer than 3 unprofiled repetitions")
                continue
            calc_base = statistics.median(base_vals)
            if abs(calc_base - float(block.get("baseline_median_s", -1.0))) > 1e-4:
                errors.append(f"{path}: {key} baseline_median_s mismatch")
            modes = block.get("modes") or {}
            for m_name, vals in raw.items():
                if m_name not in modes:
                    continue
                calc_med = statistics.median(vals)
                if abs(calc_med - float(modes[m_name]["median_s"])) > 1e-4:
                    errors.append(f"{path}: {key}.{m_name} median_s mismatch")
                calc_rel = ((calc_med - calc_base) / calc_base) * 100.0 if calc_base > 0 else 0.0
                if abs(calc_rel - float(modes[m_name]["rel_overhead_percent"])) > 0.05:
                    errors.append(f"{path}: {key}.{m_name} rel_overhead_percent mismatch")
    elif relative == "stress/profiler_stress20.json":
        if payload.get("runs_passed") != 20 or payload.get("failures") != 0:
            errors.append(f"{path}: expected 20/20 passed stress runs with 0 failures")
        if payload.get("max_lingering_children", 1) != 0:
            errors.append(f"{path}: lingering worker child processes detected")
        runs = payload.get("runs") or []
        if len(runs) != 20:
            errors.append(f"{path}: expected 20 individual run records")
    elif relative.startswith("external-projects/") and relative.endswith("/summary.json"):
        stats_key = next((k for k in payload if k.startswith("independent_paired_stats")), None)
        pairs_key = next((k for k in payload if k.endswith("_pairs")), None)
        if stats_key is None or pairs_key is None:
            errors.append(f"{path}: missing independent paired training records")
            return
        pairs = payload[pairs_key]
        stats = payload[stats_key]
        if len(pairs) < 3 or stats.get("pair_count") != len(pairs):
            errors.append(f"{path}: expected >= 3 independent pairs")
    elif relative == "compatibility/pip-audit-project.json":
        deps = payload.get("dependencies") or []
        vulns = [d["name"] for d in deps if d.get("vulns")]
        if vulns:
            errors.append(f"{path}: pip-audit reported vulnerabilities in {vulns}")


def _check_v130_document(
    path: Path,
    relative: str,
    payload: dict[str, Any],
    errors: list[str],
) -> None:
    if relative == "training-data/corpus_summary.json":
        if int(payload.get("total_records") or 0) < 50:
            errors.append(f"{path}: expected >= 50 corpus records")
    elif relative == "training-data/corpus_export.json":
        if payload.get("schema_version") != "1.0":
            errors.append(f"{path}: corpus_export schema_version != 1.0")
        if len(payload.get("records") or ()) < 50:
            errors.append(f"{path}: expected >= 50 exported records")
    elif relative == "model-evaluation/lowfo_evaluation.json":
        models = payload.get("models") or {}
        for req in ("heuristic", "learned_ridge", "learned_gbdt", "hybrid", "random_control"):
            if req not in models:
                errors.append(f"{path}: missing model {req!r}")
    elif relative == "search-comparison/comparison_summary.json":
        if int(payload.get("workload_count") or 0) < 4:
            errors.append(f"{path}: expected >= 4 comparative workloads")
    elif relative == "stress/predictive_stress20.json":
        if payload.get("runs_completed") != 20 or payload.get("runs_passed") != 20:
            errors.append(f"{path}: stress20 did not complete 20/20")
        if payload.get("max_lingering_children") != 0:
            errors.append(f"{path}: lingering worker processes detected")
    elif relative.startswith("external-projects/") and relative.endswith("/summary.json"):
        for key in ("efficient", "predictive"):
            if key not in payload:
                errors.append(f"{path}: missing {key!r} section")
        pairs = (
            payload.get("independent_3ep_pairs")
            or payload.get("independent_full_epoch_pairs")
            or payload.get("independent_trainer_fit_2ep_pairs")
            or ()
        )
        if len(pairs) < 3:
            errors.append(f"{path}: expected >= 3 independent paired runs")
    elif relative == "release_gates.json" and (
        not isinstance(payload.get("gates"), dict) or not payload["gates"]
    ):
        errors.append(f"{path}: missing release gates dictionary")


def verify_evidence(
    root: Path,
    required: Sequence[str] = REQUIRED_DOCUMENTS,
    *,
    release: str = "v1.0.0",
) -> list[str]:
    errors: list[str] = []
    for relative in required:
        path = root / relative
        if not path.exists():
            errors.append(f"{path}: missing")
            continue
        payload = _load(path, errors)
        if payload is None:
            continue
        if release == "v1.5.0" and isinstance(payload, dict):
            if relative == "stress/pipeline_stress20.json" and (
                not payload.get("all_passed") or payload.get("max_lingering_children") != 0
            ):
                errors.append(f"{path}: pipeline stress test failed or left lingering children")
            elif relative == "controlled/controlled_summary.json" and not (
                payload.get("all_correctness_verified") and payload.get("all_cache_bounded")
            ):
                errors.append(f"{path}: controlled pipeline suite correctness/boundedness failed")
        elif release == "v1.4.0" and isinstance(payload, dict):
            if relative == "stress/runtime_stress20.json" and (
                not payload.get("all_passed") or payload.get("max_lingering_children") != 0
            ):
                errors.append(f"{path}: runtime stress test failed or left lingering children")
            elif relative == "controlled/controlled_summary.json" and not (
                payload.get("all_sample_accounting_exact")
                and payload.get("all_step_accounting_exact")
            ):
                errors.append(f"{path}: controlled suite accounting mismatch")
        elif release == "v1.3.0" and isinstance(payload, dict):
            _check_v130_document(path, relative, payload, errors)
        elif release == "v1.2.0" and isinstance(payload, dict):
            _check_v120_document(path, relative, payload, errors)
        elif relative.endswith("stress20.json"):
            _check_stress(path, payload, errors)
        elif release == "v1.1.1" and relative in {
            "root-cause/v110_reproductions.json",
            "root-cause/v111_after_fixes.json",
            "lifecycle/coverage_matrix.json",
        }:
            _check_v111_aux(path, relative, payload, errors)
        elif release in {"v1.1.0", "v1.1.1"} and isinstance(payload, dict):
            _check_v110_report(path, payload, errors)
        elif relative == "distributed_four_rank.json":
            _check_four_rank(path, payload, errors)
        elif relative == "distributed_two_rank.json":
            _check_two_rank(path, payload, errors)
        elif relative.startswith("training/"):
            if isinstance(payload, dict):
                _check_report(path, payload, errors)
                _check_training(path, payload, errors)
            else:
                _check_summary(path, payload, errors)
        elif relative.endswith("summary.json"):
            _check_summary(path, payload, errors)
        elif isinstance(payload, dict):
            _check_report(path, payload, errors)
            _check_profitability(path, payload.get("profitability") or {}, errors)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify APDO evidence documents.")
    parser.add_argument(
        "--evidence-directory",
        type=Path,
        default=Path("benchmarks/evidence-v1.0.0"),
    )
    parser.add_argument(
        "--release",
        choices=(
            "v0.9.0",
            "v0.9.1",
            "v1.0.0",
            "v1.1.0",
            "v1.1.1",
            "v1.2.0",
            "v1.3.0",
            "v1.4.0",
            "v1.5.0",
        ),
        default="v1.0.0",
    )
    args = parser.parse_args()
    if args.release == "v0.9.0":
        required = REQUIRED_DOCUMENTS
    elif args.release == "v0.9.1":
        required = V091_DOCUMENTS
    elif args.release == "v1.1.0":
        required = V110_DOCUMENTS
    elif args.release == "v1.1.1":
        required = V111_DOCUMENTS
    elif args.release == "v1.2.0":
        required = V120_DOCUMENTS
    elif args.release == "v1.3.0":
        required = V130_DOCUMENTS
    elif args.release == "v1.4.0":
        required = V140_DOCUMENTS
    elif args.release == "v1.5.0":
        required = V150_DOCUMENTS
    else:
        required = V1_DOCUMENTS
    errors = verify_evidence(args.evidence_directory, required, release=args.release)
    if errors:
        for error in errors:
            print(error)
        return 1
    print(
        f"verified {len(required)} {args.release} evidence documents in {args.evidence_directory}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
