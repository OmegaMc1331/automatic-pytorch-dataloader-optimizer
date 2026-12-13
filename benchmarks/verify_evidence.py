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
V120_DOCUMENTS = (
    "hardware/inventory.json",
    "efficient-search/gloo_w2_grid.json",
    "efficient-search/gloo_w2_adaptive.json",
    "efficient-search/gloo_w2_efficient.json",
    "economics/gloo_w2_profitable.json",
    "global-measurement/gloo_w2_rank_imbalance.json",
    "ddp/gloo_w2_ddp_training.json",
    "ddp/gloo_w2_ddp_continuation.json",
    "stress/gloo_w2_stress20.json",
    "gloo/summary_w2.json",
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
    "hardware/inventory.json",
    "efficient-search/gloo_w2_grid.json",
    "efficient-search/gloo_w2_adaptive.json",
    "efficient-search/gloo_w2_efficient.json",
    "economics/gloo_w2_profitable.json",
    "global-measurement/gloo_w2_rank_imbalance.json",
    "ddp/gloo_w2_ddp_training.json",
    "ddp/gloo_w2_ddp_continuation.json",
    "stress/gloo_w2_stress20.json",
    "gloo/summary_w2.json",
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


def _check_v120_distributed_report(path: Path, payload: dict[str, Any], errors: list[str]) -> None:
    _check_v110_report(path, payload, errors)
    dist_info = payload.get("distributed")
    if not isinstance(dist_info, dict):
        errors.append(f"{path}: missing distributed section")
        return
    if dist_info.get("protocol_version") != "1.6":
        errors.append(
            f"{path}: distributed protocol_version={dist_info.get('protocol_version')} != '1.6'"
        )
    world_size = int(dist_info.get("world_size") or 0)
    if world_size < 2:
        errors.append(f"{path}: world_size={world_size} < 2")
        return
    rec_cfg = (payload.get("recommended") or {}).get("config") or {}
    expected_total_workers = int(rec_cfg.get("num_workers", 0)) * world_size
    if dist_info.get("total_dataloader_workers") != expected_total_workers:
        errors.append(
            f"{path}: total_dataloader_workers={dist_info.get('total_dataloader_workers')} "
            f"!= {expected_total_workers}"
        )
    rank_diag = dist_info.get("rank_diagnostics") or {}
    for cfg_name, entries in rank_diag.items():
        if not isinstance(entries, list) or len(entries) != world_size:
            count = len(entries) if isinstance(entries, list) else "invalid"
            errors.append(f"{path}: rank_diagnostics[{cfg_name}] count={count} != {world_size}")
            continue
        ranks = sorted(int(e.get("rank", -1)) for e in entries)
        if ranks != list(range(world_size)):
            errors.append(f"{path}: rank_diagnostics[{cfg_name}] ranks={ranks}")
    gm = (dist_info.get("global_measurement") or {}).get("recommended")
    if isinstance(gm, dict):
        fastest = gm.get("fastest_rank_s")
        slowest = gm.get("slowest_rank_s")
        ratio = gm.get("rank_imbalance_ratio")
        if (
            isinstance(fastest, (int, float))
            and isinstance(slowest, (int, float))
            and isinstance(ratio, (int, float))
            and fastest > 0.0
            and abs((slowest / fastest) - ratio) > 1e-4
        ):
            errors.append(
                f"{path}: rank_imbalance_ratio={ratio} != slowest({slowest})/fastest({fastest})"
            )


def _check_v120_aux(path: Path, relative: str, payload: dict[str, Any], errors: list[str]) -> None:
    if relative == "hardware/inventory.json":
        gate = payload.get("hardware_availability_gate") or {}
        if gate.get("status") not in {"PASS", "BLOCKED"}:
            errors.append(f"{path}: invalid hardware_availability_gate.status={gate.get('status')}")
    elif relative.endswith("ddp_continuation.json"):
        if payload.get("parameters_synchronized") is not True:
            errors.append(f"{path}: DDP continuation parameters_synchronized is not True")
    elif relative.endswith("stress20.json"):
        if payload.get("completed_runs") != 20 or payload.get("failures") != 0:
            errors.append(
                f"{path}: expected 20/20 completed stress runs with 0 failures, got "
                f"{payload.get('completed_runs')} / failures={payload.get('failures')}"
            )
        if payload.get("all_groups_usable_after") is not True:
            errors.append(f"{path}: caller-owned process group usability failed in stress20")
    elif relative.endswith("summary_w2.json"):
        if payload.get("stress20_completed") != 20:
            errors.append(f"{path}: stress20_completed != 20")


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
        if release == "v1.2.0" and isinstance(payload, dict):
            if relative in {
                "hardware/inventory.json",
                "ddp/gloo_w2_ddp_continuation.json",
                "stress/gloo_w2_stress20.json",
                "gloo/summary_w2.json",
            }:
                _check_v120_aux(path, relative, payload, errors)
            else:
                _check_v120_distributed_report(path, payload, errors)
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
        choices=("v0.9.0", "v0.9.1", "v1.0.0", "v1.1.0", "v1.1.1", "v1.2.0"),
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
