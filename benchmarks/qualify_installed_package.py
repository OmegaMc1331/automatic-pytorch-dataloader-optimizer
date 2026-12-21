from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Any


def _load_extra(extra: str) -> dict[str, str]:
    imports: dict[str, str] = {}
    if extra in {"lightning", "integrations"}:
        imports["lightning"] = importlib.import_module("lightning").__version__
        adapter = importlib.import_module("apdo.integrations").optimize_datamodule
        imports["apdo.integrations.optimize_datamodule"] = adapter.__name__
    if extra in {"transformers", "integrations"}:
        imports["transformers"] = importlib.import_module("transformers").__version__
        adapter = importlib.import_module("apdo.integrations").optimize_training_arguments
        imports["apdo.integrations.optimize_training_arguments"] = adapter.__name__
    return imports


def _module_path_allowed(module_path: Path, forbidden: list[Path]) -> bool:
    resolved = module_path.resolve()
    return all(
        resolved != path.resolve() and path.resolve() not in resolved.parents for path in forbidden
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-version", default="1.0.0")
    parser.add_argument(
        "--extra",
        choices=("none", "lightning", "transformers", "integrations"),
        default="none",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--forbid-path", action="append", default=[], type=Path)
    args = parser.parse_args()

    import torch
    from torch.utils.data import TensorDataset

    import apdo

    distribution_version = importlib.metadata.version("apdo")
    module_path = Path(apdo.__file__).resolve()
    if apdo.__version__ != args.expected_version:
        raise RuntimeError(f"unexpected apdo.__version__: {apdo.__version__}")
    if distribution_version != args.expected_version:
        raise RuntimeError(f"unexpected distribution version: {distribution_version}")
    if not _module_path_allowed(module_path, args.forbid_path):
        raise RuntimeError(f"apdo was imported from a forbidden path: {module_path}")

    extra_imports = _load_extra(args.extra)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    features = torch.randn(256, 16)
    labels = torch.randint(0, 10, (256,))
    dataset = TensorDataset(features, labels)
    cpu_count = os.cpu_count() or 1
    result = apdo.optimize(
        dataset,
        batch_size=32,
        device="cpu",
        max_batches=12,
        rounds=2,
        validation_rounds=8,
        warmup_runs=1,
        max_workers=min(2, cpu_count),
        seed=42,
        search_strategy="grid",
        cache_policy="off",
        planned_epochs=10,
    )
    json_path = output_dir / "benchmark.json"
    html_path = output_dir / "benchmark.html"
    result.to_json(json_path)
    result.to_html(html_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if payload["schema_version"] != 5:
        raise RuntimeError(f"unexpected report schema: {payload['schema_version']}")
    if payload["apdo_version"] != args.expected_version:
        raise RuntimeError(f"unexpected report version: {payload['apdo_version']}")
    if "recommended" not in payload or "config" not in payload["recommended"]:
        raise RuntimeError("report is missing the recommended configuration")
    if not html_path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>"):
        raise RuntimeError("HTML report does not start with a document declaration")

    efficient_result = apdo.optimize(
        dataset,
        batch_size=32,
        device="cpu",
        max_batches=8,
        rounds=2,
        validation_rounds=8,
        warmup_runs=1,
        max_workers=min(2, cpu_count),
        seed=42,
        search_strategy="efficient",
        recommendation_policy="profitable",
        planned_epochs=10,
        cache_policy="off",
    )
    if efficient_result.initial_config != efficient_result.settings.initial_config:
        raise RuntimeError("OptimizationResult.initial_config mismatch")
    if efficient_result.workload_diagnostic is None:
        raise RuntimeError("efficient optimization missing workload_diagnostic")

    profile_result = apdo.profile(
        dataset,
        batch_size=32,
        device="cpu",
        max_batches=8,
    )
    prediction_result = apdo.predict_configurations(
        profile_result,
        knowledge_directory=output_dir / "empty-knowledge",
        max_workers=min(2, cpu_count),
    )
    if not prediction_result.is_predicted or not prediction_result.candidates:
        raise RuntimeError("predict_configurations returned invalid PredictionResult")

    predictive_result = apdo.optimize(
        dataset,
        batch_size=32,
        device="cpu",
        max_batches=8,
        rounds=2,
        validation_rounds=8,
        warmup_runs=1,
        max_workers=min(2, cpu_count),
        seed=42,
        search_strategy="predictive",
        knowledge_policy="off",
        cache_policy="off",
        planned_epochs=10,
    )
    if predictive_result.prediction is None:
        raise RuntimeError("predictive optimization missing prediction metadata")

    from torch.utils.data import DataLoader

    runtime_loader = DataLoader(dataset, batch_size=32, num_workers=0)
    with apdo.RuntimeOptimizer(
        dataloader=runtime_loader,
        mode="adaptive",
        device="cpu",
        max_workers=min(2, cpu_count),
        planned_epochs=3,
    ) as runtime_ctrl:
        for ep in range(3):
            with runtime_ctrl.epoch(ep) as ep_loader:
                for batch in ep_loader:
                    with runtime_ctrl.step():
                        _ = batch[0].shape[0]
        runtime_report = runtime_ctrl.report()
    runtime_json = output_dir / "runtime.json"
    runtime_html = output_dir / "runtime.html"
    runtime_report.to_json(runtime_json)
    runtime_report.to_html(runtime_html)
    if runtime_report.schema_version != "1.0" or runtime_report.total_samples_processed != 256 * 3:
        raise RuntimeError("RuntimeOptimizer qualification failed accounting/schema check")

    # Qualify v1.5.0 Dataset Pipeline Optimization surface
    def _pipe_source(idx: int):
        return (features[idx], labels[idx])

    def _pipe_preprocess(item):
        x, y = item
        return (x * 1.5 + 0.1, y)

    pipe_spec = apdo.DatasetPipelineSpec(
        name="installed_pkg_pipeline",
        dataset_version="1.0",
        source_fn=_pipe_source,
        stages=(
            apdo.PipelineStage(
                name="norm",
                kind="deterministic_preprocess",
                fn=_pipe_preprocess,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
        ),
    )
    staged_ds = apdo.StagedDataset(pipe_spec, length=len(dataset))
    staged_loader = DataLoader(staged_ds, batch_size=32, num_workers=0)
    pipe_analysis = apdo.analyze_pipeline(
        staged_loader, device="cpu", max_batches=8, planned_epochs=10
    )
    pipe_plan = apdo.optimize_pipeline(
        staged_loader,
        pipeline=pipe_spec,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=16 * 1024 * 1024,
        planned_epochs=10,
        max_batches=8,
        validation_rounds=2,
    )
    pipe_json = output_dir / "pipeline_plan.json"
    pipe_html = output_dir / "pipeline_plan.html"
    pipe_plan.to_json(pipe_json)
    pipe_plan.to_html(pipe_html)
    if pipe_analysis.schema_version != "1.0" or pipe_plan.schema_version != "1.0":
        raise RuntimeError("Pipeline qualification failed schema check")
    _ = list(pipe_plan.create_dataloader())

    summary: dict[str, Any] = {
        "status": "passed",
        "apdo_version": apdo.__version__,
        "distribution_version": distribution_version,
        "module_path": str(module_path),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "extra": args.extra,
        "extra_imports": extra_imports,
        "optimization": {
            "validation_status": result.validation.status,
            "recommended_num_workers": result.best_config.num_workers,
            "report_schema": payload["schema_version"],
            "json_bytes": json_path.stat().st_size,
            "html_bytes": html_path.stat().st_size,
        },
        "efficient_profitable": {
            "validation_status": efficient_result.validation.status,
            "adoption_decision": efficient_result.adoption_decision,
            "workload_class": efficient_result.workload_diagnostic.get("classification"),
            "pruned_count": (
                efficient_result.search_trace.pruned_count
                if efficient_result.search_trace is not None
                else 0
            ),
        },
        "predictive": {
            "profile_bottleneck": profile_result.bottlenecks.primary.classification,
            "prediction_model": prediction_result.effective_model_kind,
            "prediction_candidates": len(prediction_result.candidates),
            "validation_status": predictive_result.validation.status,
            "adoption_decision": predictive_result.adoption_decision,
        },
        "runtime": {
            "schema_version": runtime_report.schema_version,
            "effective_mode": runtime_report.effective_mode,
            "total_samples": runtime_report.total_samples_processed,
            "total_steps": runtime_report.total_optimizer_steps_recorded,
            "json_bytes": runtime_json.stat().st_size,
            "html_bytes": runtime_html.stat().st_size,
        },
        "pipeline": {
            "schema_version": pipe_plan.schema_version,
            "recommended_strategy": pipe_plan.recommended_strategy,
            "validated": pipe_plan.validated,
            "json_bytes": pipe_json.stat().st_size,
            "html_bytes": pipe_html.stat().st_size,
        },
    }
    (output_dir / "qualification.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
