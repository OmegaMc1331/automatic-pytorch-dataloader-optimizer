from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import apdo
from apdo import (
    FINGERPRINT_SCHEMA_VERSION,
    KNOWLEDGE_STORE_SCHEMA_VERSION,
    MODEL_SCHEMA_VERSION,
    PREDICTION_SCHEMA_VERSION,
    BoostedTreePerformanceModel,
    HeuristicRanker,
    HybridPredictiveModel,
    KnowledgeRecord,
    KnowledgeStore,
    LoaderConfig,
    RidgePerformanceModel,
    WorkloadFingerprint,
    extract_fingerprint_from_profile,
    optimize,
    predict_configurations,
    profile,
)
from apdo.cli import main as cli_main
from apdo.predictive.engine import predict_from_fingerprint, update_rankings_online
from apdo.predictive.store import compute_record_id
from tests.helpers import make_measurement


def _synthetic_fingerprint(
    *,
    workload_tag: str = "w0",
    env_sig: str = "env-win-cpu-16",
    os_name: str = "windows",
    start_method: str = "spawn",
    device_type: str = "cpu",
    mode: str = "loader",
    batch_latency_s: float = 0.002,
    expected_batches: int = 64,
    batch_size: int = 32,
    baseline_nw: int = 0,
    startup_frac: float | None = 0.05,
    data_wait_frac: float | None = None,
    planned_epochs: int | None = 10,
    bottleneck: str | None = None,
) -> WorkloadFingerprint:
    base_cfg = LoaderConfig(num_workers=baseline_nw)
    payload = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "environment_signature": env_sig,
        "workload_signature": f"wl-{workload_tag}-{env_sig}",
        "cpu_architecture": "AMD64",
        "cpu_count": 16,
        "effective_cpu_count": 16,
        "total_memory_bytes": 16 * 1024**3,
        "available_memory_bytes": 8 * 1024**3,
        "cuda_available": device_type == "cuda",
        "gpu_name": "Test GPU" if device_type == "cuda" else None,
        "gpu_total_memory_bytes": (8 * 1024**3) if device_type == "cuda" else None,
        "device_type": device_type,
        "os_name": os_name,
        "multiprocessing_start_method": start_method,
        "python_version_minor": "3.14",
        "torch_version_minor": "2.14",
        "apdo_version": apdo.__version__,
        "benchmark_protocol_version": apdo.BENCHMARK_PROTOCOL_VERSION,
        "input_kind": "dataset",
        "dataset_size": expected_batches * batch_size,
        "batch_size": batch_size,
        "expected_batches": expected_batches,
        "measured_batches": expected_batches,
        "full_epoch": True,
        "coverage_ratio": 1.0,
        "sampler_type": "SequentialSampler",
        "drop_last": False,
        "has_custom_collate": False,
        "observed_batch_bytes": batch_size * 1024,
        "baseline_config": base_cfg.to_dict(),
        "benchmark_mode": mode,
        "epochs": 1,
        "planned_epochs": planned_epochs,
        "planned_sessions": 1,
        "baseline_sustained_throughput": batch_size / max(1e-6, batch_latency_s),
        "baseline_amortized_throughput": batch_size / max(1e-6, batch_latency_s * 1.1),
        "baseline_median_batch_latency_s": batch_latency_s,
        "baseline_p95_batch_latency_s": batch_latency_s * 1.3,
        "baseline_p99_batch_latency_s": batch_latency_s * 1.5,
        "baseline_latency_cv": 0.12,
        "baseline_tail_p95_p50_ratio": 1.3,
        "worker_startup_s": 0.005 if baseline_nw == 0 else 2.2,
        "worker_shutdown_s": 0.001 if baseline_nw == 0 else 0.1,
        "startup_and_teardown_fraction": startup_frac,
        "first_epoch_wall_s": batch_latency_s * expected_batches
        + (0.005 if baseline_nw == 0 else 2.2),
        "subsequent_epoch_wall_s": None,
        "worker_pids_persisted": None,
        "persistent_workers_observed": None,
        "stages_instrumented": False,
        "storage_share": None,
        "decode_share": None,
        "transform_share": None,
        "collate_share": None,
        "cpu_preprocessing_ms_per_batch": batch_latency_s * 1000.0,
        "data_wait_fraction": data_wait_frac,
        "transfer_fraction": 0.05 if device_type == "cuda" else None,
        "step_wall_ms": (batch_latency_s * 1000.0 * 1.5) if mode == "training" else None,
        "cuda_execution_ms": None,
        "sampled_gpu_utilization_percent": None,
        "bottleneck_classification": bottleneck,
        "bottleneck_confidence": "medium" if bottleneck else None,
        "memory_pressure_fraction": 0.45,
    }
    return WorkloadFingerprint.from_dict(payload)


def _synthetic_history(n_workloads: int = 6) -> list[KnowledgeRecord]:
    records: list[KnowledgeRecord] = []
    for i in range(n_workloads):
        heavy = i % 2 == 1
        lat = 0.020 if heavy else 0.0005
        fp = _synthetic_fingerprint(
            workload_tag=f"hist-{i}",
            batch_latency_s=lat,
            expected_batches=40 + i * 8,
            bottleneck="transform_bound" if heavy else "worker_startup_bound",
        )
        family = "cpu_heavy" if heavy else "in_memory"
        cfgs = [
            (LoaderConfig(0), 1.0),
            (LoaderConfig(1), 1.6 if heavy else 0.35),
            (LoaderConfig(2), 2.5 if heavy else 0.25),
            (LoaderConfig(4), 3.4 if heavy else 0.18),
            (LoaderConfig(4, persistent_workers=True), 3.6 if heavy else 0.20),
        ]
        for cfg, rel in cfgs:
            rec_id = compute_record_id(
                provenance="optimization",
                campaign_id=f"camp-{i}",
                protocol_version=apdo.BENCHMARK_PROTOCOL_VERSION,
                environment_signature=fp.environment_signature,
                workload_signature=fp.workload_signature,
                config=cfg,
                baseline_config=fp.baseline_config,
                outcome="succeeded",
                selection_metric="sustained",
            )
            records.append(
                KnowledgeRecord(
                    record_id=rec_id,
                    created_at=f"2026-01-0{i + 1}T00:00:00+00:00",
                    provenance="optimization",
                    campaign_id=f"camp-{i}",
                    workload_family=family,
                    protocol_version=apdo.BENCHMARK_PROTOCOL_VERSION,
                    apdo_version=apdo.__version__,
                    environment_signature=fp.environment_signature,
                    workload_signature=fp.workload_signature,
                    fingerprint=fp,
                    config=cfg,
                    baseline_config=fp.baseline_config,
                    outcome="succeeded",
                    validation_status="confirmed"
                    if cfg.num_workers == (4 if heavy else 0)
                    else "search_only",
                    selection_metric="sustained",
                    sustained_throughput=(fp.baseline_sustained_throughput or 100.0) * rel,
                    amortized_throughput=(fp.baseline_amortized_throughput or 100.0)
                    * (rel * 0.9 if cfg.num_workers else 1.0),
                    relative_sustained_throughput=rel,
                    relative_amortized_throughput=rel * (0.85 if cfg.num_workers else 1.0),
                    median_batch_latency_s=lat / rel,
                    trial_duration_s=(fp.first_epoch_wall_s or 1.0) / rel
                    + (1.5 if cfg.num_workers else 0.0),
                    worker_startup_s=1.5 if cfg.num_workers else 0.005,
                    peak_process_rss_bytes=200 * 1024**2,
                    peak_cuda_reserved_bytes=None,
                )
            )
    return records


def test_fingerprint_extraction_and_privacy_from_profile() -> None:
    ds = TensorDataset(torch.randn(128, 16), torch.randint(0, 4, (128,)))
    loader = DataLoader(ds, batch_size=16, num_workers=0)
    prof = profile(loader, device="cpu", max_batches=8)
    fp = extract_fingerprint_from_profile(prof, planned_epochs=20)
    assert fp.schema_version == FINGERPRINT_SCHEMA_VERSION
    assert fp.device_type == "cpu"
    assert fp.batch_size == 16
    assert fp.planned_epochs == 20
    assert fp.observed_feature_count > 20
    assert "cuda_execution_ms" in fp.missing_features
    assert "not guarantee equivalent" in fp.equivalence_disclaimer

    # Round-trip JSON serialization
    roundtrip = WorkloadFingerprint.from_dict(fp.to_dict())
    assert roundtrip.workload_signature == fp.workload_signature
    assert roundtrip.environment_signature == fp.environment_signature

    # Privacy: no raw tensor values or user home directory path leak
    serialized = json.dumps(fp.to_dict())
    assert str(Path.home()) not in serialized


def test_knowledge_store_crud_corruption_concurrency_and_malformed_imports(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "store", max_records=20)
    records = _synthetic_history(5)  # 25 records -> bounded pruning to 20
    added = store.add_records(records)
    assert added == 25
    summary = store.inspect()
    assert summary.schema_version == KNOWLEDGE_STORE_SCHEMA_VERSION
    assert summary.total_records == 20
    assert summary.succeeded_records == 20

    # Deduplication on repeat add of records still retained in store
    retained = store.list_records()
    assert store.add_records(retained[:3]) == 0

    # Inject corrupted JSON line and incompatible schema version directly into records.jsonl
    with store.records_path.open("a", encoding="utf-8") as handle:
        handle.write("{corrupted json line\n")
        handle.write(json.dumps({"schema_version": "99.0", "record_id": "old"}) + "\n")
        handle.write(
            json.dumps({"schema_version": "1.0", "record_id": "bad", "outcome": "nope"}) + "\n"
        )

    loaded, corrupted, incompatible = store.load_all()
    assert len(loaded) == 20
    assert corrupted == 2
    assert incompatible == 1

    # Export and safe re-import
    export_path = tmp_path / "export.json"
    assert store.export_json(export_path) == 20
    store2 = KnowledgeStore(tmp_path / "store2")
    imp = store2.import_json(export_path)
    assert imp.imported == 20
    assert imp.rejected_malformed == 0
    assert imp.rejected_incompatible == 0

    # Adversarially malformed import payload (NaN/invalid bounds/bad types/bad schema)
    bad_export = tmp_path / "bad_import.json"
    bad_payload = {
        "schema_version": KNOWLEDGE_STORE_SCHEMA_VERSION,
        "records": [
            "not-an-object",
            {"schema_version": "0.1", "record_id": "old"},
            {
                **records[0].to_dict(),
                "config": {
                    "num_workers": 9999,
                    "pin_memory": False,
                    "prefetch_factor": 2,
                    "persistent_workers": False,
                },
            },
            {
                **records[0].to_dict(),
                "relative_sustained_throughput": -5.0,
            },
            records[0].to_dict(),
        ],
    }
    bad_export.write_text(json.dumps(bad_payload), encoding="utf-8")
    bad_report = store2.import_json(bad_export)
    assert bad_report.rejected_malformed == 3
    assert bad_report.rejected_incompatible == 1

    # Delete and concurrent writes
    first_id = store2.list_records()[0].record_id
    assert store2.delete([first_id]) == 1

    conc_store = KnowledgeStore(tmp_path / "concurrent")
    errors: list[Exception] = []

    def _writer(chunk: list[KnowledgeRecord]) -> None:
        try:
            conc_store.add_records(chunk)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_writer, args=(records[i : i + 5],))
        for i in range(0, len(records), 5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert conc_store.inspect().total_records == len(records)
    assert conc_store.clear() == len(records)
    assert conc_store.inspect().total_records == 0


def test_models_determinism_serialization_and_uncertainty() -> None:
    history = _synthetic_history(6)
    query_heavy = _synthetic_fingerprint(
        workload_tag="q-heavy", batch_latency_s=0.025, bottleneck="transform_bound"
    )
    query_fast = _synthetic_fingerprint(
        workload_tag="q-fast", batch_latency_s=0.0003, bottleneck="worker_startup_bound"
    )

    # Heuristic distinguishes fast vs heavy workloads
    heur = HeuristicRanker()
    h_fast_0 = heur.predict_one(query_fast, LoaderConfig(0), selection_metric="amortized")
    h_fast_4 = heur.predict_one(query_fast, LoaderConfig(4), selection_metric="amortized")
    assert h_fast_0.predicted_relative_throughput > h_fast_4.predicted_relative_throughput

    h_heavy_0 = heur.predict_one(query_heavy, LoaderConfig(0), selection_metric="sustained")
    h_heavy_4 = heur.predict_one(query_heavy, LoaderConfig(4), selection_metric="sustained")
    assert h_heavy_4.predicted_relative_throughput > h_heavy_0.predicted_relative_throughput

    # Ridge, GBDT, Hybrid: deterministic fit, JSON roundtrip, empirical bands with >= 5 workloads
    ridge = RidgePerformanceModel.fit(history, selection_metric="sustained")
    assert ridge.is_fitted
    assert ridge.cv_log_q90 is not None
    ridge2 = RidgePerformanceModel.from_dict(ridge.to_dict())
    assert ridge.to_dict()["schema_version"] == MODEL_SCHEMA_VERSION
    p1 = ridge.predict_one(query_heavy, LoaderConfig(4))
    p2 = ridge2.predict_one(query_heavy, LoaderConfig(4))
    assert math.isclose(
        p1.predicted_relative_throughput, p2.predicted_relative_throughput, rel_tol=1e-12
    )
    assert p1.predicted_relative_throughput_low is not None
    assert p1.predicted_relative_throughput_high is not None

    gbdt = BoostedTreePerformanceModel.fit(history, selection_metric="sustained")
    assert gbdt.is_fitted
    gbdt2 = BoostedTreePerformanceModel.from_dict(gbdt.to_dict())
    g1 = gbdt.predict_one(query_heavy, LoaderConfig(4))
    g2 = gbdt2.predict_one(query_heavy, LoaderConfig(4))
    assert math.isclose(
        g1.predicted_relative_throughput, g2.predicted_relative_throughput, rel_tol=1e-12
    )

    hybrid = HybridPredictiveModel.fit(history, selection_metric="sustained")
    assert hybrid.is_fitted
    hybrid2 = HybridPredictiveModel.from_dict(hybrid.to_dict())
    hy1 = hybrid.predict_one(query_heavy, LoaderConfig(4))
    hy2 = hybrid2.predict_one(query_heavy, LoaderConfig(4))
    assert math.isclose(
        hy1.predicted_relative_throughput, hy2.predicted_relative_throughput, rel_tol=1e-12
    )

    # Cold-start falls back transparently to heuristic without fabricating empirical error bands
    cold = predict_from_fingerprint(query_heavy, records=(), model_kind="hybrid")
    assert cold.schema_version == PREDICTION_SCHEMA_VERSION
    assert cold.is_predicted is True
    assert cold.effective_model_kind == "heuristic"
    assert cold.uncertainty.cold_start is True
    assert cold.uncertainty.level == "cold_start"
    assert all(c.predicted_relative_throughput_low is None for c in cold.candidates)

    # Protocol mismatch detection
    old_proto_rec = KnowledgeRecord.from_dict({**history[0].to_dict(), "protocol_version": "4.0"})
    incompat = predict_from_fingerprint(query_heavy, records=(old_proto_rec,), model_kind="hybrid")
    assert incompat.uncertainty.protocol_incompatible is True
    assert incompat.uncertainty.fallback_recommended is True

    # Environment change detection
    linux_fp = _synthetic_fingerprint(
        workload_tag="q-linux", env_sig="env-linux-fork", os_name="linux", start_method="fork"
    )
    env_diff = predict_from_fingerprint(linux_fp, records=history, model_kind="hybrid")
    assert env_diff.uncertainty.environment_changed is True

    # Unseen workload family detection
    unseen = predict_from_fingerprint(
        query_heavy, records=history, model_kind="hybrid", workload_family="audio_streaming"
    )
    assert unseen.uncertainty.unseen_workload_family is True

    # Online contradiction detection triggers fallback
    warm = predict_from_fingerprint(query_heavy, records=history, model_kind="hybrid")
    top_mw = next(c.config for c in warm.candidates if c.config.num_workers > 0)
    obs = [
        make_measurement(query_heavy.baseline_config, (1000.0, 1000.0, 1000.0)),
        make_measurement(top_mw, (300.0, 300.0, 300.0)),  # predicted >1.1x, actually 0.3x!
    ]
    updated, contradictory, reason = update_rankings_online(warm, obs, selection_metric="sustained")
    assert contradictory is True
    assert reason is not None
    assert updated.uncertainty.contradictory_predictions is True
    assert updated.uncertainty.fallback_recommended is True


def test_optimize_predictive_loader_training_profitability_and_cli(tmp_path: Path) -> None:
    ds = TensorDataset(torch.randn(192, 32), torch.randint(0, 4, (192,)))
    know_dir = tmp_path / "knowledge"

    # 1. Cold-start predictive optimization (no validation -> retains baseline safely!)
    res_no_val = optimize(
        ds,
        batch_size=16,
        device="cpu",
        max_batches=8,
        max_workers=2,
        rounds=2,
        validation=False,
        search_strategy="predictive",
        knowledge_directory=know_dir,
    )
    assert res_no_val.best_config == res_no_val.initial_config
    assert res_no_val.prediction is not None
    assert res_no_val.prediction["is_predicted"] is True
    assert res_no_val.prediction["uncertainty"]["cold_start"] is True
    assert res_no_val.prediction["measured_candidates_count"] >= 2

    # Schema 5 preserved + HTML report renders safely + knowledge stored locally
    json_path = tmp_path / "pred_opt.json"
    html_path = tmp_path / "pred_opt.html"
    res_no_val.to_json(json_path)
    res_no_val.to_html(html_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 5
    assert payload["protocol"]["search_strategy"] == "predictive"
    assert payload["prediction"]["is_predicted"] is True
    assert "Predictive search (predicted vs measured)" in html_path.read_text(encoding="utf-8")
    assert "Predictive ranking (predicted, not measured)" in res_no_val.summary()

    store = KnowledgeStore(know_dir)
    assert store.inspect().total_records >= 2

    # 2. Training mode with compute-bound / profitable policy
    def _make_step():
        model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 4))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = nn.CrossEntropyLoss()

        def _step(batch):
            x, y = batch
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

        return _step

    res_train = optimize(
        ds,
        batch_size=16,
        device="cpu",
        mode="training",
        epochs=1,
        max_batches=6,
        max_workers=2,
        rounds=2,
        training_rounds=2,
        validation=False,
        training_step_factory=_make_step,
        search_strategy="predictive",
        recommendation_policy="profitable",
        planned_epochs=10,
        knowledge_directory=know_dir,
    )
    assert res_train.settings.search_strategy == "predictive"
    assert res_train.profitability is not None

    # 3. predict_configurations from ProfileResult + CLI knowledge & predict commands
    prof = profile(ds, batch_size=16, device="cpu", max_batches=8)
    pred = predict_configurations(prof, knowledge_directory=know_dir, max_workers=2)
    assert pred.is_predicted is True
    assert len(pred.candidates) >= 2
    fp_json = tmp_path / "fp.json"
    fp_json.write_text(json.dumps(pred.fingerprint.to_dict()), encoding="utf-8")
    pred_out = tmp_path / "cli_pred.json"
    assert (
        cli_main(
            [
                "predict",
                "--fingerprint-json",
                str(fp_json),
                "--knowledge-dir",
                str(know_dir),
                "--max-workers",
                "2",
                "--json",
                str(pred_out),
            ]
        )
        == 0
    )
    assert json.loads(pred_out.read_text(encoding="utf-8"))["is_predicted"] is True

    assert cli_main(["knowledge", "inspect", "--directory", str(know_dir)]) == 0
    assert cli_main(["knowledge", "list", "--directory", str(know_dir)]) == 0
    exp_cli = tmp_path / "cli_exp.json"
    assert cli_main(["knowledge", "export", str(exp_cli), "--directory", str(know_dir)]) == 0
    assert cli_main(["knowledge", "import", str(exp_cli), "--directory", str(tmp_path / "k2")]) == 0
    assert cli_main(["knowledge", "clear", "--directory", str(tmp_path / "k2")]) == 2
    assert cli_main(["knowledge", "clear", "--directory", str(tmp_path / "k2"), "--yes"]) == 0


@pytest.mark.cuda
def test_predictive_cuda_execution(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    ds = TensorDataset(torch.randn(192, 32), torch.randint(0, 4, (192,)))
    res = optimize(
        ds,
        batch_size=16,
        device="cuda",
        max_batches=8,
        max_workers=2,
        rounds=2,
        validation=False,
        search_strategy="predictive",
        knowledge_directory=tmp_path / "cuda_know",
    )
    assert res.prediction is not None
    assert res.prediction["fingerprint"]["device_type"] == "cuda"


def test_corrupted_store_and_failed_record_penalization_and_legacy_isolation(
    tmp_path: Path,
) -> None:
    know_dir = tmp_path / "corrupt_know"
    know_dir.mkdir(parents=True, exist_ok=True)
    (know_dir / "records.jsonl").write_text(
        "{not valid json\n" + json.dumps({"schema_version": "0.9", "record_id": "old"}) + "\n",
        encoding="utf-8",
    )

    ds = TensorDataset(torch.randn(128, 16), torch.randint(0, 4, (128,)))
    res = optimize(
        ds,
        batch_size=16,
        device="cpu",
        max_batches=6,
        max_workers=1,
        rounds=2,
        validation=False,
        search_strategy="predictive",
        knowledge_directory=know_dir,
    )
    assert res.prediction is not None
    assert res.prediction["knowledge_corrupted_skipped"] == 1
    assert res.prediction["knowledge_incompatible_skipped"] == 1
    assert any("corrupted" in w.lower() for w in res.warnings)

    # Legacy strategy must not create or write to knowledge directory by default
    untouched = tmp_path / "untouched_know"
    res_eff = optimize(
        ds,
        batch_size=16,
        device="cpu",
        max_batches=6,
        max_workers=1,
        rounds=2,
        validation=False,
        search_strategy="efficient",
        knowledge_directory=untouched,
    )
    assert res_eff.prediction is None
    assert res_eff.settings.knowledge_policy == "off"
    assert not untouched.exists()

    # Historical failed observations penalize failing candidate configs
    fp = _synthetic_fingerprint(workload_tag="fail-test", batch_latency_s=0.020)
    history = _synthetic_history(4)
    bad_cfg = LoaderConfig(4)
    failed_rec = KnowledgeRecord(
        record_id="failed-nw4-rec",
        created_at="2026-01-10T00:00:00+00:00",
        provenance="optimization",
        campaign_id="camp-fail",
        workload_family="cpu_heavy",
        protocol_version=apdo.BENCHMARK_PROTOCOL_VERSION,
        apdo_version=apdo.__version__,
        environment_signature=fp.environment_signature,
        workload_signature="wl-failed",
        fingerprint=fp,
        config=bad_cfg,
        baseline_config=fp.baseline_config,
        outcome="failed",
        validation_status="failed",
        selection_metric="sustained",
        sustained_throughput=None,
        amortized_throughput=None,
        relative_sustained_throughput=None,
        relative_amortized_throughput=None,
        median_batch_latency_s=None,
        trial_duration_s=None,
        worker_startup_s=None,
        peak_process_rss_bytes=None,
        peak_cuda_reserved_bytes=None,
        error_category="resource_exhaustion",
    )
    clean_pred = predict_from_fingerprint(fp, records=history, model_kind="hybrid")
    penalized_pred = predict_from_fingerprint(
        fp, records=(*history, failed_rec, failed_rec), model_kind="hybrid"
    )
    clean_score = next(c.score for c in clean_pred.candidates if c.config == bad_cfg)
    pen_cand = next(c for c in penalized_pred.candidates if c.config == bad_cfg)
    assert pen_cand.historical_failure_count == 2
    assert pen_cand.score < clean_score
