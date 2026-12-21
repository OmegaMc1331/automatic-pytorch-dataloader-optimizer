# Changelog

All notable changes to this project are documented in this file.

## [Unreleased — 1.5.0 Candidate]

### Added

- **Advanced Dataset Pipeline Optimization (`src/apdo/pipeline/`)**:
  - **Structured Pipeline Specification (`spec.py`)**: `PipelineStage`, `DatasetPipelineSpec`, `StagedDataset`, `STAGE_KINDS`, `DETERMINISM_MODES`, and `PIPELINE_SCHEMA_VERSION = "1.0"`. Determinism is never inferred from outputs; unknown stages default to non-cacheable; mutable dataset sources require an explicit `dataset_version` or `invalidation_token`.
  - **Profiler-Backed Pipeline Analyzer (`analyzer.py`)**: `apdo.analyze_pipeline()` reusing `apdo.profile()` and `record_stage_timing()` to isolate storage, decode, transform, and collate costs, estimate per-sample and dataset footprints, and surface explainable findings and recommendations without mutating caller datasets or loaders.
  - **Bounded Deterministic Stage Caching (`cache.py`)**: Strictly separated from `ConfigCache` and `KnowledgeStore`. `BoundedSampleCache` (LRU/FIFO eviction, `always`/`cost_threshold` admission, copy-on-store & copy-on-read mutation isolation, worker-replicated `CacheMemoryAccounting`, host memory pressure shrinking), opt-in `SafeDiskSampleCache` (mandatory `allow_disk_cache=True` + explicit `dataset_namespace`, cross-process OS file locking via `msvcrt.locking`/`fcntl.flock`, atomic quota enforcement & failed-eviction refusal, orphaned temp cleanup, hardened non-pickle `APDOCACHE1` binary+JSON format with shape/numel/blob-uniqueness/SHA-256 checks, namespace-scoped cleanup), deterministic cross-process `compute_dataset_identity()`, persistent-worker invalidation enforcement (`shutdown_workers=True`), and spawn-safe `CachedPipelineDataset` (caches only `deterministic_prefix()`, always executing stochastic post-cache stages freshly).
  - **Explicit Batched Dataset Retrieval (`batched.py`)**: `BatchedPipelineDataset` leveraging PyTorch's native `DataLoader` `__getitems__(indices)` interface (zero monkey-patching, zero auto-vectorization, preserving samplers/labels/order/`drop_last`/`collate_fn`, supporting pre-collated and `cached_batched` modes).
  - **Pipeline Economics & Independent Paired Validation (`economics.py`, `optimizer.py`)**: `PipelineEconomics`, `apdo.optimize_pipeline()`, and `PipelineOptimizationPlan` modeling analysis, validation, cache population/retrieval/eviction, memory/disk, worker lifecycle, Amdahl-gated end-to-end training savings, and post-reoptimization profitability rejection, backed by alternating paired validation (`validation_rounds=6` default, exact two-sided sign-test p-value separating `statistical_paired_sign_test` from `paired_screening_only`), explicit 5-state `equivalence_status` (including deterministic-prefix + live stochastic execution verification on stochastic pipelines), and explicit capped-window coverage reporting.
  - **Ecosystem Integration**: Automatic `apdo_pipeline_signature` propagation into `ConfigCache` identities (`src/apdo/optimizer.py`) and `WorkloadFingerprint.workload_signature` (`src/apdo/predictive/fingerprint.py`), preventing stale exact matches after pipeline changes.
  - **Reports, CLI & Examples (`report.py`, `cli.py`, `examples/`)**: Pipeline Schema `1.0` JSON export, terminal `summary()`, XSS-escaped offline SVG HTML reports, `apdo pipeline-analyze` & `apdo pipeline-report` CLI subcommands, `examples/pipeline_analyze_and_cache.py`, and `examples/pipeline_batched_retrieval.py`.

### Verified highlights

- **Controlled pipeline suite (12 workloads, 6-pair validation)**: `+37.46%` median net training time improvement on qualifying workloads (`>= 20%` target met), `0` spurious adoptions on negative controls (`+1.33%` median execution-only overhead `<= 3%` target met; `+44.71%` total end-to-end overhead on `0.04 s`–`1.3 s` synthetic horizons due to fixed one-time analysis cost), `12/12` exact correctness & bounded cache (`+47.03%` net CPU transforms, `+36.80%` net with verified deterministic-prefix + live stochastic augmentation, `+28.89%` net opt-in cross-process locked `SafeDiskSampleCache`, `+57.51%` net explicit `__getitems__` batched retrieval).
- **Three real-world external ML projects (RTX 4060 CUDA, 3 alternating pairs each)**: `+25.58%` net (`84.56 s -> 54.58 s`, `+21.63 s` net savings, `87.5%` hit rate, verified deterministic prefix + active stochastic augmentation `3/3`, `p=0.03125`) on `kuangliu/pytorch-cifar` CIFAR-10 ResNet18; safe `none` non-adoption (`dwf = 1.26%`, `+0.11%` execution-only overhead, `+6.89%` total end-to-end overhead including `10.76 s` training-mode analysis) on `huggingface/accelerate` GLUE MRPC `bert-base-cased`; and `+71.43%` net vs `orig_nw2` (`93.43 s -> 25.74 s`) / `+6.14%` additional net vs `v1.4.0 nw=0` (`28.44 s -> 25.74 s`, `p=0.03125`) with exact loss `0.289337` on `thuml/Time-Series-Library` DLinear.
- **20-run real pipeline stress suite**: `20/20` passed (including real cross-process `spawn` disk-cache quota + orphan temp cleanup stress, `0` lingering children, zero leftover temporary files), zero new mandatory dependencies, zero global PyTorch monkey-patching, zero `pickle`.

## [1.4.0] - 2026-12-19

### Added

- **Runtime Adaptive Optimization (`src/apdo/runtime/`)**:
  - **Runtime Controller & State Machine (`controller.py`, `config.py`)**: Opt-in `apdo.RuntimeOptimizer` supporting explicit `observe`, `recommend`, and `adaptive` modes, `RuntimeConstraints`, and a 9-state lifecycle (`observing`, `evaluating`, `transition_pending`, `adapted`, `stabilizing`, `regression_detected`, `rollback_pending`, `safe_fallback`, `disabled`).
  - **Low-Overhead Monitoring (`monitor.py`)**: `MonitoredEpochLoader` with zero hidden training steps, zero forced per-batch CUDA sync, bounded latency stats, lightweight background resource sampling, explicit per-metric provenance (`directly_observed`, `estimated`, `unavailable`), and `extract_fingerprint_from_runtime()`.
  - **Workload Drift Detection (`drift.py`)**: `WorkloadDriftDetector` comparing `ewma`, `rolling_robust`, `page_hinkley`, and default `hybrid` modes with hysteresis, minimum observation windows, and cooldown.
  - **Safe Epoch-Boundary Transitions (`transitions.py`)**: `EpochLoaderManager` enforcing epoch-boundary-only reconstruction, preserved `dataset`/`batch_size`/`drop_last`/`collate_fn`/sampler invariants, persistent worker reuse across unchanged epochs, default stochastic-transform refusal (`allow_stochastic_adaptation=False`), and recoverable failure fallback.
  - **Runtime Economics (`economics.py`)**: Amdahl's-law data-wait gating, transition/monitoring/prediction/rollback overhead accounting, horizon-aware net-benefit checks, and anti-oscillation caps.
  - **Online Observational Knowledge (`src/apdo/predictive/store.py`)**: Additive `record_runtime_observations()` storing runtime records distinctly as `runtime_observational`, `runtime_confounded`, `runtime_rejected`, or `runtime_failed` (never `confirmed`), excluding confounded records from predictive training.
  - **Reports, CLI & Examples (`report.py`, `cli.py`, `examples/`)**: Runtime Schema `1.0` JSON export, terminal `summary()`, offline SVG HTML timeline (`to_html()`), `apdo runtime-report` CLI command, `examples/runtime_adaptive_quickstart.py`, and `examples/runtime_observe_and_report.py`.

### Verified highlights

- **Monitoring overhead (5 alternating pairs)**: `+0.78%` median on CPU and `+0.11%` median on RTX 4060 CUDA (meeting the `<= 3%` target).
- **Drift detection**: Default `hybrid` achieved `0.0%` false-positive rate, `100%` detection, and `0.0` epoch median latency across 6 controlled streams.
- **Controlled qualification (12 scenarios)**: `+37.21%` median net improvement on qualifying dynamic/data-bound workloads (`+45.4%` data-bound, `+82.8%` CPU contention, `+46.9%` long horizon), `12/12` exact sample & optimizer-step accounting, and `0` lingering child worker processes.
- **Real-world external ML projects (RTX 4060 CUDA)**: `-49.1%` (`+101.95%` speedup, `103.64 s -> 52.73 s`) across `3/3` alternating pairs with bit-for-bit identical final loss on `thuml/Time-Series-Library` DLinear; `0/3` spurious adaptations on `huggingface/accelerate` GLUE MRPC `bert-base-cased`; `0/2` adaptations (`-0.06%` overhead) on stable `kuangliu/pytorch-cifar` ResNet18 and live epoch-3 rollback protection on the dynamic augmentation curriculum.
- **20-run stress suite & compatibility**: `20/20` passed (`0` lingering children), zero new mandatory dependencies, zero global PyTorch monkey-patching, and full preservation of all `v1.x` schemas, protocols, and defaults.

## [1.3.0] - 2026-12-16

### Added

- **Predictive Configuration Engine (`src/apdo/predictive/`)**:
  - **Workload Fingerprinting (`fingerprint.py`)**: 58-field schema `1.0` `WorkloadFingerprint` extracted from `ProfileResult` (`extract_fingerprint_from_profile`) or baseline `ConfigMeasurement` with explicit `missing_features`, `environment_signature`, `workload_signature`, strict privacy boundaries, and explicit non-equivalence disclaimer.
  - **Optional Local Knowledge Store (`store.py`)**: Schema `1.0` local JSONL store (`KnowledgeStore`, `KnowledgeRecord`, `KnowledgeStoreSummary`, `ImportReport`) under `~/.apdo/knowledge` (kept strictly separate from exact `ConfigCache`), cross-process file locking (`msvcrt`/`fcntl`) + atomic `os.replace()` writes, separate `succeeded`/`failed`/`rejected` outcomes, bounded storage (`max_records=5000`), deduplication, graceful corruption handling, and safe schema-validated JSON import/export (zero telemetry, zero `pickle`).
  - **Predictive Models (`models.py`)**: Pure-Python deterministic CPU models with safe JSON serialization (`MODEL_SCHEMA_VERSION = "1.0"`): `HeuristicRanker`, `RidgePerformanceModel`, `BoostedTreePerformanceModel`, and default `HybridPredictiveModel` (heuristic prior + shrinkage-blended Ridge residual with leave-one-workload-out 90% empirical error bands gated by sample size and feature support distance).
  - **Uncertainty & Fallback Engine (`engine.py`)**: `predict_configurations()`, `PredictionResult` (`is_predicted=True`, schema `1.0`), `CandidatePrediction`, `PredictionUncertainty` detecting cold starts, insufficient history, unseen workload families, environment changes, incompatible protocols, out-of-support feature distance, and live directional contradictions (`update_rankings_online()`).
  - **Opt-In Predictive Search (`search_strategy="predictive"`)**: Additive `apdo.optimize()` options (`knowledge_policy`, `knowledge_directory`, `predictive_model`) integrating baseline fingerprinting, historical lookup, validation budget reservation, conservative multi-worker dominance pruning, online re-ranking, contradiction-triggered safe fallback, and profitability accounting without ever bypassing independent statistical validation or altering `grid`/`adaptive`/`efficient`.
  - **Reports & CLI**: Additive Schema `5` `"prediction"` section with explicit predicted-vs-measured separation in JSON, `summary()`, and XSS-escaped HTML reports; new CLI commands `apdo predict` and `apdo knowledge {inspect,list,export,import,clear}`, plus `--search-strategy predictive`, `--knowledge-policy`, `--knowledge-dir`, and `--predictive-model` on `benchmark` and `stability`.
  - **Examples**: Added `examples/predictive_quickstart.py`, `examples/predict_from_profile.py`, and `examples/knowledge_store_workflow.py`.

### Verified highlights

- **Controlled held-out qualification (6 workloads, CPU + RTX 4060 CUDA)**: Median total optimization time reduction **`-33.27%`** vs `efficient` (search phase `-52.30%`, vs `grid` `-65.16%`), including **`-69.00%`** on `cuda_data_bound` (`83.81 s` vs `270.35 s`, `0.0%` regret, `+209.7%` confirmed `8/8`).
- **Leakage-free LOWFO model evaluation (8 loader families)**: `hybrid` achieved best `log_mae` (`0.4628`), `top1_recall` (`50.0%`), and `pairwise_accuracy` (`66.9%` vs `50.4%` random control), with `75.0%` within-5% Top-3 regret (`87.5%` Top-3 recall for heuristic; `>= 90%` offline Top-3 target partial due to uninstrumented disk-seek contention).
- **Four real-world external ML projects (zero external leakage, RTX 4060)**: `-74.8%` on CIFAR-10 ResNet18 (`75.56 s` vs `299.97 s` with live contradiction fallback), `-73.9%` on BERT GLUE MRPC (`127.08 s` vs `487.08 s`), `-69.6%` on Lightning MNIST (`63.21 s` vs `207.95 s`), and `+13.8%` honest OOD fallback on Time-Series-Library DLinear (`218.70 s` vs `192.26 s`, preserving `retained_unprofitable`).
- **Stress & compatibility**: `20/20` stress runs passed (`0` lingering child worker processes), zero new mandatory dependencies, and full preservation of Optimization Schema `5`, Benchmark Protocol `6.0`, Distributed Protocol `1.5`, Integration Protocol `2`, and Profiler Schema `1.0`.

## [1.2.0] - 2026-12-15

### Added

- **Standalone DataLoader Profiler & Bottleneck Analyzer (`src/apdo/profiler/`)**:
  - Top-level additive API: `apdo.profile()`, `apdo.compare_profiles()`, `ProfileResult`, `ProfileMetrics`, `BatchLatencyStats`, `LifecycleBreakdown`, `ResourceSummary`, `PipelineTimeline`, `StageBreakdown`, `BottleneckFinding`, `BottleneckReport`, `ProfileRecommendation`, `ProfileComparison`, `BOTTLENECK_CLASSES`, and `PROFILER_SCHEMA_VERSION = "1.0"`.
  - Supports both `mode="loader"` and explicit `mode="training"` (via `training_step_factory`) without modifying DataLoader configuration or duplicating optimizer search logic.
  - Non-overlapping lifecycle accounting reusing `v1.1.1` `project_pass_lifecycle()` and `assess_representativeness()`, plus multi-epoch first-vs-subsequent deltas and worker PID persistence verification.
  - Exact running statistics (Welford mean/stdev/min/max) combined with bounded reservoir percentiles (`P50`, `P90`, `P95`, `P99`, CV, tail ratios, slow-batch counts, small-sample caveats) and bounded timeline storage.
  - Explicit, optional, spawn-safe pipeline stage instrumentation (`instrument_dataset`, `instrument_transform`, `instrument_collate`, `instrument_stages=True`) with bounded inline worker telemetry envelopes (`worker_id`, `worker_pid`, cumulative worker CPU time). Zero global monkey-patching of PyTorch classes.
  - Extended resource monitoring (`ProfilerResourceMonitor`, additive `src/apdo/resources.py` helpers): parent + owned worker RSS/PSS, memory retained across epochs, CPU utilization ratio, external vs APDO-owned memory pressure separation, non-destructive CUDA memory snapshots (never resetting global peak counters), and optional sampled GPU utilization.
  - Conservative 12-class bottleneck engine (`data_loading_bound`, `storage_bound`, `decode_bound`, `transform_bound`, `collate_bound`, `worker_startup_bound`, `transfer_bound`, `compute_bound`, `memory_constrained`, `latency_instability`, `mixed`, `unknown`) with primary/secondary/uncertain separation, `unobserved_phases`, negative-control resilience, and non-fabricated explainable recommendations.
  - Offline interactive HTML dashboard (XSS-escaped, timeline zoom, epoch/metric filters, batch inspection, histogram, JSON summary export, optional before/after comparison, zero CDN) and Perfetto/Chrome Trace Event export (`to_chrome_trace()`).
  - Optional PyTorch Profiler integration (`torch_profiler=True`) and `ProfileResult.suggest_optimize_kwargs()`.
- **CLI & Framework Integrations**:
  - Added `apdo profile` subcommand (`--dataset`/`--factory`, `--mode`, `--epochs`, `--timing-profile`, `--instrument-stages`, `--torch-profiler`, `--json`, `--html`, `--trace`).
  - Added loader-only `apdo.integrations.profile_datamodule()` and `apdo.integrations.profile_training_arguments()` preserving Integration Protocol `2`.
- **Examples**: Added `examples/profile_quickstart.py`, `examples/profile_training.py`, `examples/profile_transforms.py`, `examples/profile_persistent_workers.py`, and `examples/profile_before_after.py`.

### Roadmap Note

- Multi-GPU NCCL qualification remains deferred on branch `feat/v1.2.0-multi-gpu-distributed` (commit `faaecc6836a16c18be5489916bad1a73da16d832`, Draft PR #2) pending access to a Linux host with at least two distinct physical NVIDIA GPUs. Stable `v1.2.0` preserves Distributed Protocol `1.5`, Benchmark Protocol `6.0`, Optimization JSON Schema `5`, and Integration Protocol `2` unchanged.

### Verified highlights

- **Controlled diagnostics (`11/11` passed)** and **20-run stress suite (`20/20` passed, `0` lingering worker processes)**.
- **Overhead (5 alternating reps)**: CPU transforms `-2.16%`, short CUDA training `+1.35%`, representative CUDA training `+2.16%` standard / `+2.45%` detailed CUDA events (vs `+7.18%` opt-in `sync_per_batch=True`).
- **Four external ML projects (`12` alternating paired full-training runs on RTX 4060 Laptop GPU)**: Time-Series-Library (`ETTm1`/`DLinear`, `27.97 s -> 8.43 s`, `-61.4%` aggregate RSS), Hugging Face Accelerate (real GLUE MRPC/`bert-base-cased`, `compute_bound` diagnosed in `7.61 s`, retaining `nw=0` `39.84 s` vs `nw=2` `52.56 s`), `kuangliu/pytorch-cifar` (real CIFAR-10/`ResNet18`, isolated `47.3%` PNG decode + `47.3%` transform and `0.72% -> 38.5%` training data-wait jump explaining `-6.17%` `nw=0` regression), and PyTorch Lightning (`MNIST`, `profile_datamodule` + `Trainer.fit` `4.31 s` vs `11.76 s`).
- **Security**: `pip-audit` reported `0` known vulnerabilities; zero new mandatory dependencies.

## [1.1.1] - 2026-12-13

### Fixed

- **Lifecycle accounting & unknown epoch length (`src/apdo/lifecycle.py`, `src/apdo/profitability.py`)**:
  - Unknown epoch lengths on capped windows no longer fall back to `measured_batches` or fabricate `coverage_ratio=1.0`; `project_pass_lifecycle` returns `None` and representativeness flags `unknown_epoch_length`.
  - Multi-epoch consistency validation now checks all cycles (`all(c.full_epoch)`, `c.batches >= 2`, and consistent batch/sample counts) and detects unexpected worker PID changes under `persistent_workers=True`.
  - Training-mode steady-batch scaling now divides by `measured_batches` and multiplies by `expected_batches` (matching `benchmark._run_cycle` where `training_step(first_batch)` runs after `cycle_start`), fixing the systematic `+9.94%` training projection overestimate.
- **Workload diagnostics (`src/apdo/workload.py`)**:
  - Removed `worker_startup_overhead_s` double-counting from `_startup_fraction` on multi-epoch non-persistent passes (`0.60 -> 0.40` exact).
  - Missing `startup_fraction`, `tail_stall_ratio`, or active CUDA `transfer_fraction` are no longer treated as favorable for `compute_bound`; missing required signals now return `classification="unknown"`, `confidence="low"`, and block `compute_bound_diagnostic` early stopping.
- **Budget reservation accuracy (`src/apdo/budget.py`)**:
  - Zero validation reservations (`0.0 s`) are no longer treated as sufficient/free under finite budgets.
  - Removed redundant `cleanup_s * 2.0` double-counting in `estimate_pair_validation_cost` (trial durations already include `loader_cleanup_s`).
  - Added `predicted_validation_cost_s`, `actual_validation_cost_s`, and `validation_reservation_error_s` telemetry to budget reports.
- **Representativeness & summary clarity (`src/apdo/lifecycle.py`, `src/apdo/optimizer.py`, `src/apdo/report.py`)**:
  - Added structured `assess_representativeness()` inside `lifecycle_projection["representativeness"]` detecting low coverage, startup dominance, sustained-vs-amortized ranking inversion, non-stationary latency drift, and unverified persistent workers, gating `recommendation_policy="profitable"` adoption while preserving `validation.status` and `recommendation_policy="performance"`.
  - `OptimizationResult.summary()` now explicitly distinguishes rejected counterfactual candidate gains (`validated candidate gain: ... [not adopted: ...]`) from adopted gains.

### Verified highlights

- **External Project C (`thuml/Time-Series-Library`, `ETTm1`, `DLinear`, 25-epoch horizon)**: `search_strategy="efficient"` + `recommendation_policy="profitable"` confirmed (`10/10`, `p=0.00098`) and **adopted** `num_workers=0` in `159.04 s` (`-21.65%` vs `v1.1.0` full-epoch `202.98 s`); independent 3×25-epoch paired GPU training improved from `229.80 s` to `68.94 s` (`+160.86 s` gross, **`+1.82 s` observed `NET_POSITIVE` savings**). Short 3-epoch control (`160.37 s`) conservatively retained baseline (`retained_unprofitable`).
- **External Project A (`kuangliu/pytorch-cifar`, `ResNet18`, CIFAR-10)**: Capped64 loader-only + `profitable` (`186.23 s`) flagged `low_epoch_coverage`, `startup_dominated_window`, and `sustained_amortized_inversion` and safely retained `num_workers=2`; `mode="training"` ran cleanly via `dataloader_factory` (`37.50 s`).
- **External Project B (`huggingface/accelerate`, real 3,668-pair GLUE MRPC, `bert-base-cased`)**: Training-aware diagnostic stopped early as `compute_bound` (`confidence="high"`, `data_wait=0.2%`, `transfer=0.1%`, `tail_stall=1.18x`) in **`54.31 s`** (`-93.4%` vs `v1.0.0`'s `823.69 s`), retaining `num_workers=0` (avoiding `+21.12 s` manual `nw=2` slowdown).
- **External Project D (`Lightning-AI/pytorch-lightning`, MNIST `optimize_datamodule`)**: Completed in `141.23 s` (`-33.8%` vs `v1.1.0`), safely retaining `num_workers=0` (independent 2-epoch `Trainer.fit`: `28.97 s` vs `62.99 s` for historical `nw=2` regression).
- **Controlled 25-point lifecycle coverage matrix (`5%–100%` across 5 workloads)** and **20-run stress suite (`20/20` passed, `0` failures)** verified; `pip-audit` reported `0` vulnerabilities.

### Known limitations

- Completing 10-pair Windows `spawn` validation on DLinear inside a hard `120 s` budget remains `FAIL` (`23.76 s`, `0 s` overrun, `predicted_val=100.54 s`); under `180 s`, `10/10` confirmed validation completed in `112.30 s` actual wall (`0 s` overrun).
- Multi-GPU NCCL qualification, multi-node distributed support, FSDP, and DeepSpeed remain out of scope (`v1.2.0`+).

## [1.1.0] - 2026-12-12

### Added

- `search_strategy="efficient"` (`SEARCH_STRATEGIES = ("grid", "adaptive", "efficient")`)
  with baseline-first screening, conservative multi-worker family pruning
  (`should_prune_multiworker_family`, `PRUNING_REASONS`), and traceable
  `SearchTrace.pruned_candidates` (zero fabricated metrics for pruned configs).
- Dynamic worker-tier and configuration-specific trial cost estimation and
  pair-specific validation budget reservation in `BudgetController`
  (`estimate_trial_cost`, `estimate_pair_validation_cost`).
- Full-epoch lifecycle and multi-epoch `persistent_workers` modeling
  (`src/apdo/lifecycle.py`: `FullEpochProjection`,
  `project_pass_lifecycle`, `project_measurement_lifecycle`,
  `compare_lifecycle_projections`), strictly separating measured vs. projected
  results and warning when `selection_metric="amortized"` runs on capped
  windows (`< 50%` of epoch batches).
- Conservative workload and compute-bound diagnostics (`src/apdo/workload.py`:
  `WORKLOAD_CLASSES`, `WorkloadDiagnostic`, `EARLY_STOP_REASONS`,
  `EarlyStopDecision`) with training-aware multi-signal compute-bound and
  marginal-cost economic early stopping (`early_stopping` parameter). Loader-only
  mode never classifies a workload as `compute_bound`.
- Profitability-aware recommendation policy (`recommendation_policy="profitable"`,
  default `"performance"` preserving `v1.0.1` behavior) and separated result
  surfaces on `OptimizationResult`: `initial_config`, `validated_config`,
  `economically_preferred_config`, `adoption_decision`,
  `candidate_profitability`, `workload_diagnostic`, `lifecycle_projection`, and
  `early_stop`.
- Explicit paired statistics separation in `ProfitabilityEstimate.paired_statistics`
  (`mean_paired_diff_s`, `median_paired_diff_s`, `diff_of_medians_s`,
  `median_relative_improvement_percent`, `aggregate_duration_ratio`).
- CLI flags `--search-strategy efficient`, `--recommendation-policy`, and
  `--early-stopping` / `--no-early-stopping` on `apdo benchmark` and
  `apdo stability`.
- Bounded PyPI Simple API visibility verifier (`benchmarks/wait_pypi_simple.py`)
  integrated into `.github/workflows/publish.yml`, plus patched pre-install of
  `filelock>=4.3.0` and `setuptools>=84.1.0` ahead of PyTorch CPU wheels in
  publication qualification environments.
- Executable example `examples/efficient_profitable.py`, `v1.1.0` regression
  and fault-injection tests (`tests/test_v110_efficiency.py`), independent
  evidence recalculation checks (`benchmarks/verify_evidence.py --release v1.1.0`),
  controlled & external qualification evidence (`benchmarks/evidence-v1.1.0/`),
  and technical reports (`docs/V1.1.0_*.md`).

### Changed

- All `v1.0.1` defaults (`search_strategy="grid"`, `selection_metric="sustained"`,
  `validation_policy="minimum"`, `recommendation_policy="performance"`),
  statistical validation invariants (minimum 8 valid pairs, alpha 0.05 exact
  one-sided sign test, 95% paired bootstrap CI), JSON schema (`5`), benchmark
  protocol (`6.0`), distributed protocol (`1.5`), and integration protocol (`2`)
  remain backward-compatible.
- `apdo.distributed.optimize_distributed` explicitly rejects single-node
  `search_strategy="efficient"` with `ConfigurationError`.
- `apdo.integrations.optimize_training_arguments` proposes `TrainingArguments`
  updates only when `result.validation.confirmed` and
  `result.best_config != original_config`.

### Verified highlights

- External Project C (`thuml/Time-Series-Library`, `ETTm1`, `DLinear`,
  predeclared 15-epoch horizon): with `recommendation_policy="performance"`,
  optimization cost dropped `-78.78%` (`717.77 s -> 152.28 s` vs `v1.0.0`),
  confirming and adopting `num_workers=0` (`10/10` valid pairs) and yielding
  **`+61.60 s` observed `NET_POSITIVE` savings** across 3 independent
  alternating 15-epoch training pairs (`366.99 s -> 153.11 s`; projected
  break-even derived from measurements reduced from `36.15` to `10.68` epochs).
  Under `recommendation_policy="profitable"` on loader-only full-epoch runs
  (`202.98 s` / `221.63 s`), `num_workers=0` was statistically confirmed
  (`10/10`) but rejected as `retained_unprofitable` (`adoption_benefit = 0 s`).
- External Project B (`bert-base-cased`, RTX 4060, `mode="training"`):
  compute-bound early stopping completed in `106.67 s` (`-87.05%` vs `v1.0.0`'s
  `823.69 s`, noting that `v1.1.0` ran `mode="training"` on `1,024`
  deterministic tokenized pairs rather than `v1.0.0`'s `3,668`-example GLUE MRPC
  loader-only campaign).
- External Project A (`kuangliu/pytorch-cifar`, `ResNet18`, CIFAR-10): emitted
  capped-window (`64/391`) and sustained-divergence warnings (`573.26 s`,
  `-27.72%` vs `v1.0.0`); no new independent `ResNet18` training pairs were
  executed, so the `v1.0.0` capped loader-only regression is not claimed to be
  resolved without user opt-in to `max_batches=None` or `mode="training"` with
  a `dataloader_factory`.
- External Project D (`Lightning` MNIST `optimize_datamodule`): optimization
  cost reduced `-72.02%` vs `v1.0.0` (`762.22 s -> 213.28 s`), retaining
  `num_workers=0`.
- Controlled 20-run stress suite: `20/20` passed with `all_cleanup_verified=True`.

### Known limitations

- On Windows `spawn`, completing 10-pair independent validation on Project C
  (`DLinear`) inside a `120 s` budget remains infeasible (`FAIL` on the `120 s`
  completion gate) because 11 `num_workers=2` spawns alone require `~125–150 s`;
  `v1.1.0` stops early at `32.42 s` (`0 s` overrun) rather than exhausting the
  full budget.
- External qualification baselines are compared against archived `v1.0.0`
  measurements rather than an exhaustive four-project `v1.0.1` rerun.
- Multi-GPU NCCL qualification, multi-node distributed support, and FSDP /
  DeepSpeed remain out of scope (`v1.2.0`+).
- Published and verified on GitHub Releases (`v1.1.0`), TestPyPI (`49042047926`,
  Attempt 2), and Production PyPI (`49051328032`, Attempt 1, `15/15` jobs,
  `6/6` isolated installation variants, `0` `pip-audit` vulnerabilities).

## [1.0.1] - 2026-12-12

### Added

- Deterministic canonical recursive type-tagged code hashing (`_code_digest`) in
  `src/apdo/distributed/contract.py`, covering nested `types.CodeType`
  constants, `frozenset` constants independent of `PYTHONHASHSEED`, and
  source-path independence.
- Internal multiprocessing failure diagnostics (`src/apdo/diagnostics.py`)
  classifying candidate trial failures into explicit categories
  (`pickling_failure`, `worker_init_failure`, `dataset_exception`,
  `collator_exception`, `worker_unexpected_exit`, `resource_exhaustion`,
  `unknown_multiprocessing_failure`) with tailored hints while preserving
  original exception types and messages verbatim.
- `Failure diagnostics` summary section in `OptimizationResult.summary()`,
  specific multi-worker failure warnings in `result.warnings`, additive
  `category` and `hint` fields in JSON `failures`, and HTML-escaped diagnostic
  columns in HTML reports (preserving JSON schema `5`).
- Cross-process determinism tests (`tests/test_distributed_contract.py`),
  two-rank Gloo positive and negative nested-factory DDP regression tests
  (`tests/test_distributed_multiprocess.py`), real `spawn` failure diagnostics
  tests (`tests/test_spawn_diagnostics.py`), and `examples/ddp_training_nested_factory.py`.
- Release audit, contract-fix, developer-experience, compatibility/security,
  and delivery documentation under `docs/V1.0.1_*.md`, plus before-and-after
  evidence under `benchmarks/evidence-v1.0.1/`.
- Verified TestPyPI (`48988736350`) and production PyPI (`48993444775`, attempt
  2, `15/15` executed jobs and `6/6` install variants) publication of the
  immutable `apdo==1.0.1` wheel and sdist over GitHub OIDC trusted publishing,
  with matching SHA-256 digests and cryptographically verified, subject-matched
  Sigstore provenance attestations.

### Changed

- Distributed protocol advances from `1.4` to `1.5` because canonical code and
  contract hashing computes digests incompatible with `v1.0.0` (`1.4`). All
  ranks must run the same APDO version; mixed `1.4`/`1.5` peers are rejected
  explicitly during contract consensus and `TrialSpec` validation.
- Benchmark protocol (`6.0`), JSON schema (`5`), integration protocol (`2`),
  all stable public API signatures, default values, statistical validation
  gates, and search/profitability behaviors remain unchanged.
- `docs/API_STABILITY.md`, `docs/MIGRATION.md`, and
  `docs/adoption/INTEGRATION_GUIDE.md` updated for `v1.0.1`, protocol `1.5`,
  and the capped `max_batches` + `amortized` representativeness caveat.

### Fixed

- Non-deterministic `DistributedContractError` on `callbacks.training_step.code_sha256`
  across spawned ranks when `training_step_factory` defines a nested
  `def step(batch):` function.
- Non-deterministic memory addresses in callable `__defaults__`,
  `__kwdefaults__`, and `multiprocessing_context` objects (`mp.get_context(...)`)
  in distributed contracts; added `functools.partial` args/keywords,
  `@functools.wraps` (`__wrapped__`), and bound-method owner type inspection.
- `generator_contract()` failure (`RuntimeError: Numpy is not available`) when
  NumPy is not installed; generator RNG state bytes are now extracted directly
  from PyTorch tensors without NumPy.
- Stale `"IterableDataset is not supported in v0.4.0"` error text in
  `src/apdo/loader.py` replaced with `"IterableDataset is not supported by APDO"`.

### Known limitations

- No search-overhead reduction, adaptive candidate pruning, compute-bound early
  stopping, profitability-aware selection, or `OptimizationResult.initial_config`
  alias is introduced in `v1.0.1`; those remain planned for `v1.1.0`.
- Distributed training (`allow_experimental_training=True`) remains
  experimental. Multi-GPU NCCL qualification and multi-node distributed support
  remain out of scope (`NOT_TESTED`).
- Upstream PyTorch emits `UserWarning: Failed to initialize NumPy` during
  `import torch` when NumPy is absent; APDO does not depend on NumPy and does
  not globally suppress warnings.
- Isolated Linux qualification environments using the PyTorch CPU wheel index
  (`torch==2.15.0+cpu`) inherit upstream transitive `filelock==4.2.4` (`30`
  advisories) and `setuptools==78.1.0` (`5` advisories); standard PyPI
  resolution reports `0` advisories (`filelock==4.5.1`), and `apdo` and its
  optional extras introduce `0` advisories.
- During production PyPI run `48993444775` attempt 1, `Qualify PyPI core` and
  `Qualify PyPI integrations` encountered transient PyPI Simple API index
  propagation lag (~40–45 s after upload); re-running failed jobs in attempt 2
  succeeded (`15/15` executed jobs, `6/6` variants) without rebuilding or
  re-uploading any distribution.

## [1.0.0] - 2026-12-08

### Added

- Frozen public API snapshot covering the complete `apdo` and
  `apdo.distributed` exports, documented signatures, and protocol versions.
- Two-rank evidence-integrity verification for distributed reports.
- v1.0.0 training, economic, 20-run stress, and two-rank distributed evidence
  bundle under `benchmarks/evidence-v1.0.0/`.
- v1.0.0 baseline audit and collective-safety reports.
- PyPI publication of `apdo==1.0.0` on `2026-12-11` through GitHub OIDC trusted
  publishing. The published wheel and sdist match the immutable GitHub release
  hashes and have verified, subject-matched attestations.

### Changed

- Package classifier advances from Beta to Production/Stable for the frozen
  documented scope.
- The package version advances to `1.0.0` without a protocol-version change.

### Fixed

- Control-tensor and receive-buffer allocation failures now fail closed before
  any peer can be stranded by a mismatched collective.
- Fatal distributed transport failures are re-raised before any new collective
  starts.
- Supervisor startup uses a barrier so the initial process identity snapshot
  cannot race child target execution.
- Supervisor cleanup no longer reports a false inspection failure when a
  process exits between liveness and snapshot checks.

### Known limitations

- The supported stable scope remains automatic `DataLoader` optimization for
  map-style datasets, optional single-process framework adapters, and
  single-node standard-`DistributedSampler` distributed optimization.
- Multi-node, subgroup, heterogeneous per-rank, FSDP, DeepSpeed, elastic,
  tensor/pipeline parallelism, and `IterableDataset` remain out of scope.
- NCCL/CUDA DDP is not qualified on the release host because NCCL is
  unavailable and only one CUDA device is present.
- Representative v1.0.0 CUDA training was inconclusive: +16.2% median sustained
  candidate gain across 10 valid pairs with an exact sign-test p-value of
  0.0547, so the initial configuration was retained. The `cpu-heavy` economics
  result confirmed a +312.5% sustained loader gain but remained not profitable
  after lifecycle costs.
- TestPyPI publication completed and passed verification on 2026-12-10;
  production PyPI publication completed and passed verification on 2026-12-11.
  The `apdo` name is claimed on both indexes for `1.0.0`.

## [0.9.1] - 2026-12-08

### Added

- Preparation and decode status consensus around distributed broadcast and
  all-gather payloads.
- `DistributedFatalError` for transport failures where process-group usability
  is uncertain.
- Identity-checked supervisor cleanup with `verified_clean`, `cleanup_failed`,
  `not_verified`, and `not_applicable` outcomes.
- `benchmarks/verify_evidence.py` for schema, protocol, device, epoch, stress,
  four-rank, and profitability consistency checks.
- `benchmarks/stress_qualification.py` and a 20-run stress evidence document.
- Four-rank Gloo regression coverage and Ubuntu CI execution.
- Public API snapshot tests for the documented `optimize`,
  `evaluate_stability`, and `optimize_distributed` signatures.
- v0.9.1 baseline, collective-safety, reliability, training/economic, evidence
  integrity, API-freeze, and packaging/security reports.

### Changed

- Distributed protocol advances from `1.3` to `1.4` because collective failure
  coordination semantics changed.
- Distributed payload conversion and qualification fingerprints are NumPy-free.
- The package classifier advances from Alpha to Beta.
- The Windows full test suite skips the four-rank qualification by default;
  Ubuntu CI and `APDO_RUN_FOUR_RANK=1` run it explicitly.
- The sdist includes the stress and evidence verification tools.

### Fixed

- A local payload allocation or conversion failure can no longer strand peers
  after a successful status exchange.
- Transport failures are no longer misclassified as recoverable collective
  failures.
- Supervisor cleanup is no longer reported as clean without identity-checked
  verification.
- The v0.9.0 training report now has an erratum correcting its CPU and
  full-epoch claims against the retained CUDA/partial-epoch JSON.
- The distributed API example now matches the keyword-only callable signature.

### Known limitations

- Distributed support remains single-node only and requires the standard
  `DistributedSampler` and map-style datasets.
- NCCL/CUDA DDP is not qualified on this release host because NCCL is
  unavailable and only one CUDA device is present.
- The four-rank Windows run completed the collective baseline but its worker
  configurations failed under host resource limits; the Ubuntu CI job covers
  the four-rank test path.
- The v0.9.0 training benchmark remains inconclusive; no end-to-end training
  gain is claimed.
- The qualified `cpu-heavy` sustained gain remains economically negative for the
  short planned horizon.
- PyPI/TestPyPI publication is not authorized and `apdo` name ownership remains
  unverified.

## [0.9.0] - 2026-12-06

### Added

- Status-first distributed collectives that exchange success, serialization,
  malformed-payload, and size-rejection status before variable-size payloads.
- Expected samples per rank and expected total samples in the authoritative
  `TrialSpec`, with local sample-accounting verification in distributed reports.
- Aggregate all-gather payload limit of `256 MiB` alongside the existing
  `64 MiB` single-payload limit.
- `benchmarks/supervisor.py` with a deadline-bound `ProcessSupervisor` for
  spawned multiprocess qualification tests, including owned-process
  termination, descendant cleanup, log capture, and queue draining.
- Two-rank failure-injection tests for preflight construction, unpicklable
  payloads, malformed payloads, oversized payloads, aggregate payload growth,
  and coordinator decisions.
- v0.9.0 baseline, collective-safety, benchmark, training, economic,
  reliability, search-efficiency, API-freeze, security, delivery, and
  v1.0.0-readiness reports.

### Changed

- Distributed protocol advances to `1.3`.
- Distributed measurement rejects missing expected sample counts unless a custom
  `sample_count_fn` makes independent counting unavailable.
- Distributed reports record sample-accounting verification metadata.
- The sdist includes the benchmark process supervisor.

### Fixed

- Initial-loader and batch-plan preflight failures can no longer strand peers in
  a later collective.
- Broadcast and all-gather serialization failures now produce coordinated
  failures on every rank.
- Aggregate all-gather payload growth is bounded before large allocation.
- Blocked spawned qualification tests can no longer leave orphaned children
  after the deadline.

### Known limitations

- Distributed support remains single-node only and requires the standard
  `DistributedSampler` and map-style datasets.
- The process group, device placement, and DDP state remain caller-owned.
- NCCL/CUDA DDP is not qualified on this release host because NCCL is
  unavailable and only one CUDA device is present.
- Four-rank Windows Gloo qualification remains environment-limited by pagefile
  pressure; two-rank Gloo CPU is qualified.
- The v0.9.0 training benchmark was inconclusive and retained the initial
  configuration; no end-to-end training gain is claimed.
- The qualified `cpu-heavy` sustained gain was economically negative for the
  short planned horizon.

## [0.8.0] - 2026-12-05

### Added

- Collective contract consensus for loader, sampler, callable, generator,
  cache-context, and resolved-argument state; disagreements fail every rank
  with `DistributedContractError`.
- Authoritative coordinator `TrialSpec` broadcast with protocol, pair, mode,
  batch-plan, contribution-count, comparability, and fingerprint metadata.
- Pre-collective failure envelopes and coordinator decision envelopes so local
  validation, context, cache, budget, environment, and final-decision failures
  cannot strand peers.
- Work-accounting checks for expected total batches, epochs, processed samples,
  and local durations.
- Explicit distributed sustained-throughput unavailability, amortized default
  selection, and `insufficient_data` distributed profitability.
- Experimental distributed training gate via
  `allow_experimental_training=True` and fatal training-failure classification.
- Two-process Gloo regression tests for collective contracts and mismatch
  handling.
- Distributed protocol `1.2`.

### Changed

- `optimize_distributed` defaults `selection_metric` to amortized throughput;
  explicit sustained selection is rejected.
- Distributed global passes mark sustained throughput unavailable.
- Broadcast and all-gather payloads are bounded at 64 MiB.
- Progress callback exceptions are isolated from collective control flow.

### Fixed

- Contract construction no longer fails on absent multiprocessing contexts or
  non-JSON metadata.
- Coordinator-side construction errors now reach every rank instead of leaving
  peers in a later collective.
- Distributed validation now runs when no global time budget is configured and
  reserves budget from the baseline elapsed time instead of passing a
  measurement object into the budget estimator.
- Coordinator decision size checks now cover the full serialized envelope, and
  collective error text is bounded before transport.

## [0.7.1] - 2026-12-04

### Added

- Coordinator-owned `TrialSpec` seed domains and experiment IDs. Compared
  configurations at the same phase and round now use the same shared sampler
  order and epoch base independent of configuration or position.
- Distributed preflight consensus for backend, host fingerprint, local ranks,
  CUDA device identity, dataset class, shard shape, and visible CPU counts.
- Per-rank sample and structural comparability checks over matching paired
  trial rounds, including strict-policy rejection when fingerprints are absent.
- Distributed protocol `1.1` with experiment, topology, preflight,
  comparability, sample-fingerprint, and measurement-window metadata.
- Qualification options for fingerprints and comparability policy.

### Changed

- Distributed global throughput now uses total processed samples divided by the
  coordinator's synchronized collective wall time instead of the slowest local
  elapsed time.
- The coordinator broadcasts the final decision to every rank; non-coordinator
  ranks cannot diverge on the recommendation.
- Reconstructed production loaders expose a real `DistributedSampler` whose
  `set_epoch` state is preserved. Benchmark-only epoch proxies remain private.
- Strict distributed worker limits reject an initial configuration that exceeds
  the declared per-rank cap.
- Distributed reports and method text describe coordinator timing, per-rank
  comparability, and fingerprint requirements.

### Fixed

- Paired distributed seeds no longer depend on configuration or schedule
  position.
- Distributed comparability no longer forces the policy to `off`.
- Recoverable local failures are returned as rank diagnostics instead of
  leaving peers waiting in a later collective.
- Distributed collective preflight now validates host and device topology
  rather than trusting environment variables alone.
- Production loader sampling now honors the caller's `set_epoch()` calls.

### Known limitations

- Distributed support remains single-node only and requires the standard
  `DistributedSampler` and map-style datasets.
- The process group, device placement, and DDP state remain caller-owned.
- NCCL/CUDA DDP is not qualified on this release host because NCCL is
  unavailable and only one CUDA device is present.
- Four-rank Windows Gloo qualification is environment-limited by pagefile
  pressure; two-rank Gloo CPU is qualified.

## [0.7.0] - 2026-12-04

### Added

- `apdo.distributed.optimize_distributed` for native single-node PyTorch DDP
  DataLoader optimization on user-owned Gloo CPU or NCCL CUDA process groups.
- Standard `DistributedSampler` validation and per-trial reconstruction with a
  `set_epoch` proxy and explicit global sample/batch accounting.
- Global trial aggregation: processed samples are summed across ranks and
  divided by the slowest rank's elapsed time; local throughputs are never
  summed.
- Distributed preflight consensus for backend, world size, local world size,
  dataset, input kind, batch size, sampler shape, and initial configuration.
- Coordinator-owned cache decisions, global wall-clock budget checks,
  validation reservation, and coordinated stop boundaries.
- Distributed validation using one global coordinated observation per pair,
  alternating baseline/candidate order, and the existing paired sign-test and
  bootstrap rules.
- Per-rank diagnostics and explicit distributed protocol version `1.0` in
  JSON and HTML reports.
- `examples/distributed_quickstart.py`, `examples/ddp_training_quickstart.py`,
  and `benchmarks/qualify_distributed.py`.

### Changed

- JSON schema remains `5` with additive distributed fields. Benchmark protocol
  remains `6.0`; integration protocol remains `2`.
- Reports add distributed scope, sampler ownership, and global metric method
  text instead of presenting distributed results as single-process results.
- The package version advances to `0.7.0`.

### Fixed

- Transformers recommendations that were not confirmed by validation are no
  longer applied to `TrainingArguments`.
- Transformers loader alignment mismatches are rejected before measurement.
- Distributed training-finalist budget checks use the valid
  `training_finalist` budget category.

### Known limitations

- Distributed support is single-node only and requires the standard
  `DistributedSampler` and map-style datasets.
- The process group, device placement, and DDP state remain caller-owned.
- NCCL/CUDA DDP is not qualified on this release host because NCCL is
  unavailable and only one CUDA device is present.
- Multi-node groups, subgroups, FSDP, DeepSpeed, tensor/pipeline parallelism,
  elastic training, `IterableDataset` streaming, custom samplers, and
  heterogeneous per-rank configurations are out of scope.
- Windows worker startup can fail under page-file pressure; qualification must
  use bounded worker counts and finite external timeouts.

## [0.6.1] - 2026-12-02

### Added

- Transformers baseline alignment checks before measurement, including required batch size, `drop_last`, sampler class, and sampling strategy, plus recorded generator, data seed, gradient accumulation, world size, and effective train batch size context.
- Transformers `pipeline_contract` verification for loader batch size, `drop_last`, sampler class, dataset length, collate function, shuffle, and `remove_unused_columns`, with explicit `user_asserted`, `structural_only`, and `mismatch` states.
- Report metadata for baseline alignment, pipeline fidelity, runtime application, unsupported features, evaluation scope, and evaluation side effects.
- `IntegrationResult.record_runtime_application` for recording whether the recommended or controlled loader settings were observed in a real framework runtime.
- Optional `OptimizationResult.build_dataloader(config)` for constructing a loader from an explicit `LoaderConfig`.
- Qualification scenarios for worker-bound loading, persistent workers, dynamic padding, controlled loader application, and column-removal regression detection on CPU and CUDA.

### Changed

- Integration protocol advances to `2`. JSON schema remains `5` with additive fields.
- Transformers integration is explicitly loader-only, rejects training mode and `auto_find_batch_size`, and never mutates the supplied `TrainingArguments`.
- Transformers `dataloader_prefetch_factor=None` is normalized to the framework default before comparison and proposal.
- `build_training_arguments()` returns the original `TrainingArguments` object when no supported field changes are needed.
- Lightning integration rejects active trainers, active distributed samplers, and DataModules that define `setup()` but are not prepared unless `datamodule_prepared=True`.
- Lightning and Transformers reports distinguish train-loader measurement from evaluation-loader effects and structural pipeline fidelity from fully verified pipeline semantics.
- Framework qualification runs deterministic sequential sampling so paired loader evidence has verified batch structure and sample identity.

### Fixed

- TrainingArguments settings that differ from the measured loader no longer produce misleading update suggestions or silently changed loader semantics.
- Transformers batch-size, `drop_last`, and sampler mismatches are rejected before benchmarking instead of being measured as if baseline-aligned.
- Transformers evaluation-loader side effects are reported rather than omitted from loader-only conclusions.
- Lightning `setup()` and distributed-sampler behavior no longer causes an unsafe measurement claim.
- Zero-cost break-even no longer forces an immediate break-even for a slower candidate.
- Zero-cost break-even now handles delayed fixed overhead and equal-first-epoch recurring savings correctly.
- Qualification runtime verification unwraps Accelerate `DataLoaderShard` loaders and observes batches through framework callbacks that exist in the qualified versions.

### Known limitations

- Integrations remain single-process and single-device. DDP, FSDP, DeepSpeed, multi-GPU launches, and Accelerate-prepared loaders are rejected.
- Pipeline verification is structural or user-asserted; arbitrary collate, dataset, and model-input semantics cannot be proven.
- Evaluation loaders are out of scope, and Transformers `dataloader_*` settings also affect evaluation loaders.
- CUDA qualification on Windows uses `--rounds 2 --max-workers 1` to avoid intermittent worker startup hangs; the full worker search is qualified on CPU.
- Real-framework qualification uses controlled micro-workloads and is not a general performance benchmark.

## [0.6.0] - 2026-12-01

### Added

- Optional `apdo[lightning]`, `apdo[transformers]`, and `apdo[integrations]` adapters for `LightningDataModule` and Transformers `TrainingArguments`.
- `apdo.integrations.optimize_datamodule` and `apdo.integrations.optimize_training_arguments`, both delegating to the core optimizer without duplicating search, validation, or profitability logic.
- Framework integration metadata in JSON and HTML reports: framework and version, compatibility and application status, measurement scope, original and recommended loader configuration, proposed framework-setting changes, shared settings, unmodified settings, and warnings.
- Framework-aware cache identity through the public `cache_identity_context` option.
- A real-framework qualification runner at `benchmarks/qualify_integrations.py` that measures controlled loaders and executes Lightning `Trainer.fit` and Transformers `Trainer.train` with the recommended settings on CPU and CUDA.
- CI job for the optional integration extras and qualification smoke path.

### Changed

- Economic central estimates and gross future savings now use the mean paired lifecycle savings.
- Economic uncertainty now uses a percentile bootstrap interval of the mean paired lifecycle savings instead of a median interval forced to contain the point estimate.
- Break-even derivation handles fixed, first-epoch, and recurring deltas independently of current-horizon profitability.
- Benchmark protocol advances to `6.0`. JSON schema remains `5` with additive integration fields.
- The core package imports without Lightning or Transformers; distributed and multi-device training remain out of scope.

### Fixed

- Economic intervals are no longer artificially widened to include the central estimate.
- Break-even no longer assumes uniformly positive recurring savings or a one-epoch minimum horizon.
- Integration failures distinguish a missing optional dependency from a broken framework installation.

### Known limitations

- Integrations support one process and one device. DDP, FSDP, DeepSpeed, multi-GPU launches, and Accelerate-prepared loaders are rejected.
- Adapters measure DataLoader behavior only; they do not measure framework training throughput and do not start training automatically.
- Framework versions are constrained to the locally qualified ranges: Lightning `2.6.x` and Transformers `5.14.x`.
- Real-framework qualification uses a controlled micro-workload and is not a general performance benchmark.

## [0.5.1] - 2026-12-01

### Added

- Lifecycle-aware profitability with fixed setup, first-epoch, and subsequent-epoch costs, planned session multiplication, gross and net future savings, adoption benefit, continuous break-even epochs, minimum whole epochs, and break-even sessions.
- Paired validation observations for economic uncertainty, with conditional single-epoch assumptions and explicit insufficient-data handling.
- Search-trace selection metric, selection value, sustained and amortized throughput, actual stage rounds, total trials, unique candidates, and truthful `not_promoted` and `promoted` statuses.
- Budget `blocked` state, priority baseline trial, per-category trial cost, and `budget_overrun_s`.
- Protocol version 5.1 and additive schema-5 profitability, search-trace, and budget fields.

### Changed

- Baseline retention and unconfirmed gains now report zero gross savings and a negative net equal to the optimization cost.
- Profitability requires a lifecycle model for multi-epoch projections; truncated epochs and unsupported summary extrapolations report `insufficient_data`.
- `selection_metric="amortized"` now selects and records amortized throughput instead of sustained throughput.
- Cache `hint` prioritizes a cached candidate but still runs the configured search; `revalidate` compares the cached candidate directly with the baseline and skips fallback search.
- Cache entries are accepted only when confirmed, and cache identity includes resource limits, timing profile, selection metric, comparability policy, search strategy, and an optional explicit key.
- Budget checks cover the first measured trial and warmup boundaries while a documented minimal baseline trial preserves safe fallback.
- Text and HTML reports show gross savings, lifecycle evidence, assumptions, and break-even sessions; report method text describes protocol 5.1.

### Fixed

- Net savings no longer omit optimization cost.
- Multi-session fixed costs no longer disappear from projections.
- Break-even epochs no longer assume uniform savings from the first epoch.
- Search traces no longer report sustained throughput when amortized selection was requested.
- Insufficient trial estimates no longer mark a budget exhausted while time remains.

### Known limitations

- Lifecycle projections remain estimates and do not model workload drift, thermal changes, or non-linear training costs.
- A conditional single-epoch projection is explicitly labeled; it is not equivalent to measured multi-epoch evidence.
- Cache identity is structural and cannot prove dataset content identity without a user-supplied cache key or fingerprint.
- The time budget remains cooperative.
- Windows worker startup can fail under pagefile or memory pressure; qualifications record thread caps and incidents.

## [0.5.0] - 2026-11-29

### Added

- Adaptive search strategy with deterministic screening, reduced exploratory rounds, one-worker refinement, and a recorded search trace. The default remains grid search.
- Cooperative time-budget categories for search, training finalists, validation, cleanup, and overhead, with validation reservation, skipped-trial accounting, and budget-aware stage boundaries.
- Profitability estimates for loader-only and end-to-end training scopes, including conservative and optimistic net savings, break-even epochs, and `result.estimate_profitability(...)`.
- Opt-in local JSON recommendation cache with `off`, `hint`, and `revalidate` policies, deterministic identities, atomic writes, bounded pruning, corruption tolerance, and `apdo cache list`/`apdo cache clear`.
- `search_strategy`, `planned_epochs`, `planned_sessions`, `cache_policy`, `cache_key`, and `cache_directory` options in the Python API and benchmark CLI.
- Search trace, budget, profitability, and cache sections in text, JSON schema 5, and self-contained HTML reports.
- Resource diagnostics for effective CPU count, CPU affinity, cgroup memory and CPU limits, and the multiprocessing start method, with worker search capped by effective CPU availability.
- Benchmark protocol version 5.0 and JSON schema version 5.
- Tests for budget accounting and reservation, cache safety and identity checks, profitability states, adaptive search traces, CLI cache commands, and v0.5 report sections.

### Changed

- `OptimizationResult` now exposes `budget`, `search_trace`, `profitability`, and `cache` fields.
- Budget checks occur at measured round boundaries; completed observations are retained, while zero-pass trials are reported as budget-skipped.
- Adaptive search screens worker counts with fewer rounds and refines a single worker finalist before independent validation.
- Cache hits may bias search but never replace fresh validation evidence.
- README, examples, and report method text now describe v0.5.0 behavior.

### Fixed

- A baseline recommendation now reports zero saved time per epoch instead of inheriting a different candidate measurement.
- Budget category timing is recorded for search, training finalists, and validation.
- CLI cache clearing requires explicit `--yes` confirmation.

### Known limitations

- Adaptive screening reduces trials but can eliminate a candidate that would have benefited from more rounds.
- The time budget is cooperative, not a hard process timeout.
- The cache is local and opt-in; cached evidence is historical and must still pass current validation.
- Profitability estimates depend on the supplied future horizon and observed throughput.
- The memory limit remains sampled and advisory.
- macOS is not covered by CI in this release.

## [0.4.1] - 2026-11-25

### Added

- Exact one-sided paired sign test in validation, with `SIGN_TEST_EPSILON` handling so a gain exactly at the threshold is not counted as a success.
- Explicit validation payload fields for planned, completed, and valid pairs, rejected observations with reasons, statistical constants, and the sign-test p-value.
- Confirmed-only stability gain statistics, fallback counts, candidate agreement, and warning conditions for insufficient validation pairs, absent confirmed gains, and high agreement without evidence.
- Multi-epoch loader support in the startup-bound workload through `--loader-epochs`.

### Changed

- Validation now requires at least eight valid paired observations and the sign test to pass in addition to the selected policy's observed-median and interval conditions.
- Loader validation observations that are incomparable, incomplete, non-finite, or non-positive are rejected and reported instead of being replaced with zero gains.
- A time budget that truncates validation before all planned pairs complete now retains the completed observations and records the validation as `not_possible` and incomplete.
- Worker finalists, training candidates, search selection, ranking, report values, and HTML output now consistently use the selected `sustained` or `amortized` metric.
- Default validation rounds increased from 5 to 10 for benchmark and stability runs and for the Python API.
- Compute-bound benchmark now performs real MLP training over cheap input; startup-bound now exercises multiple loader epochs.
- Stability reports distinguish confirmed gains from fallback or initial-configuration agreement and clarify that qualification describes validation coverage, not evidence strength.
- Validation policy documentation now describes the exact sign test, invalid-observation handling, and the eight-pair minimum.

### Fixed

- Validation conclusions can no longer be confirmed from fewer than eight paired observations or from a failed sign test.
- Sustained and amortized selection no longer diverge between finalist generation, training candidate selection, reporting, and ranking.
- Budget-truncated validation no longer discards completed observations or substitutes zero gains.
- Stability no longer presents high recommendation agreement as evidence when no run confirmed a gain.
- The compute-bound and startup-bound workloads now measure the behavior their descriptions claim.

### Known limitations

- The sign test is exact and conservative for small samples; eight successes out of ten observations cannot reach `p < 0.05`.
- A single strong outlier can move the observed median gain and bootstrap interval; the sign test counters this but can make the result inconclusive rather than confirmed.
- The memory limit remains sampled and advisory.
- macOS is not covered by CI in this release.

## [0.4.0] - 2026-11-18

### Added

- Explicit lifecycle timing for loader construction, iterator initialization, first-batch acquisition, worker shutdown, loader cleanup, and complete trial wall.
- `sustained` (default) and `amortized` selection metrics. Amortized throughput divides all samples in a trial by the complete trial wall.
- `standard` and `detailed` timing profiles. Standard uses whole-cycle CUDA Events; detailed adds transfer and per-step device events without per-batch synchronization.
- Batch structure and optional sample-fingerprint comparability diagnostics with `off`, `warn`, and `strict` policies.
- `evaluate_stability` API and `apdo stability` CLI command for repeated independent optimizations with partial-failure retention, recommendation agreement, gain intervals, throughput spread, and failure coverage.
- JSON schema version 4 and benchmark protocol version 4.0 with lifecycle, timing, and comparability fields.
- Dedicated timing-breakdown and batch-comparability sections in HTML reports.
- `startup-bound` and `compute-bound` benchmark workloads alongside the existing in-memory, disk-backed, CPU-heavy, and training workloads.
- Tests for fake-clock lifecycle accounting, training first-batch accounting, sample fingerprints, comparability statuses, selection metrics, strict comparability gating, stability reports, and CLI stability output.

### Changed

- Loader cycle throughput still excludes the first loader batch, but the new amortized metric now makes construction, worker startup, transitions, shutdown, and cleanup visible and selectable.
- Validation decisions use the configured selection metric and comparability policy; strict comparisons require verified sample identity.
- Training first-batch samples are counted in total sample accounting, while the first training step remains inside the execution timer.
- README, examples, and workload documentation now describe protocol 4.0, lifecycle timing, comparability, and stability analysis.

### Fixed

- CUDA Events now record against the current CUDA stream, restoring compatibility with PyTorch 2.14.
- Training-mode sample accounting includes first-batch samples without double-counting epoch totals.
- Early validation exits preserve the selected comparability policy and comparison result.

### Known limitations

- Comparability fingerprints detect differences they are given; arbitrary dataset or transform state cannot be proven equivalent.
- Detailed CUDA event timing can perturb very short transfers or training steps.
- The memory limit remains sampled and advisory.
- macOS is not covered by CI in this release.

## [0.3.0] - 2026-11-17

### Added

- Explicit end-to-end training mode with `training_step_factory`, forward/backward/optimizer execution, and training-throughput ranking.
- Config-aware `dataloader_factory` input with contract validation and factory-managed reproducibility reporting.
- Multi-epoch loader and training trials with cold-start, first-epoch, sustained, and per-cycle throughput.
- Cycle metrics for worker process IDs, epoch-transition overhead, RSS, data wait, host-to-device transfer, and training-step latency.
- Loader state isolation for supported generators, samplers, and batch samplers, plus Python/Torch/NumPy/CUDA RNG restoration.
- Reproducibility statuses (`verified`, `partial`, `factory_managed`, `not_guaranteed`) and dataset/transform risk diagnostics.
- Progressive training finalists covering the initial, fastest, and highest-ranked loader configurations.
- `validation_policy` with `minimum` (default) and `positive` paired-bootstrap policies.
- `epochs`, `training_rounds`, `training_validation_rounds`, `max_training_candidates`, and `mode` options in the Python API and CLI.
- JSON schema version 3 and protocol version 3.0 with per-cycle, training, reproducibility, factory, and count-field data.
- Dedicated training and reproducibility sections in HTML reports.
- A real MLP training workload in `benchmarks/` and a training example in `examples/`.
- Tests for multi-epoch cycles, worker reuse, RNG restoration, isolation, training mode, factories, validation policies, reports, and CLI training.

### Changed

- Benchmark trials now construct one loader and run multiple epochs instead of measuring only one steady-state pass.
- Loader mode defaults to one epoch, preserving the previous loader benchmark semantics.
- Training mode defaults to three epochs and selects candidates by sustained end-to-end training throughput.
- The default validation policy now requires the lower 95% interval bound to reach `min_improvement`; the previous behavior corresponds to `positive`.
- The CLI now uses mutually exclusive `--dataset` and `--factory` inputs and exposes training and validation-policy options.
- Reports use schema version 3 instead of schema version 2.
- README and workload documentation now cover loader mode, training mode, factories, isolation, and the new report fields.

### Fixed

- Isolated loader construction keeps custom samplers and batch samplers when they cannot be cloned instead of replacing them with `None`.
- Independent validation now uses an explicitly supplied loader source, so factory-backed loaders are not silently reconstructed as templates.
- Partially capped epochs are marked as non-full-epoch measurements.
- Factory-backed results can rebuild a loader through the original factory.
- Loader conflicts report a single actionable dataset/loader/factory error.
- Non-persistent worker teardown is excluded from steady-state throughput instead of being charged to the measured epoch.

### Known limitations

- Map-style datasets only; `IterableDataset` is not supported.
- Training mode is single-device; distributed training and gradient accumulation orchestration are not managed by APDO.
- Arbitrary mutable state hidden inside datasets, transforms, worker initialization, or factories cannot be fully inspected.
- Training mode refuses detected unreproducible loader state and requires fresh training state from the user factory.
- The memory limit is sampled and advisory, not a strict system limit.
- macOS is not covered by CI in this release.

## [0.2.0] - 2026-11-16

### Added

- Seeded balanced execution rounds with recorded execution order and per-round metrics.
- `optimize(dataloader=...)` support for existing `DataLoader` objects, including loader reconstruction through `result.build_dataloader()`.
- Preserved dataset, batch size, sampler, batch sampler, collate function, `drop_last`, timeout, worker initialization, generator, multiprocessing context, `in_order`, and `pin_memory_device`.
- Independent paired validation with paired bootstrap intervals and `confirmed`, `inconclusive`, `regression`, `not_needed`, and `not_possible` outcomes.
- Safe fallback to the initial configuration unless validation confirms the configured minimum improvement.
- `seed`, `rounds`, `validation_rounds`, `min_improvement`, `time_budget_s`, and `sample_count_fn` options.
- Custom sample counting for variable-size and non-tensor batch structures.
- Expanded HTML validation section, loader preservation details, and JSON schema version 2.
- Three deterministic local benchmark workloads for in-memory, disk-backed, and CPU-heavy data pipelines.
- New tests for balanced ordering, loader preservation, sample counting, validation outcomes, custom loaders, budget exhaustion, reports, and workloads.

### Changed

- The search now selects a candidate for independent validation instead of treating search intervals as confirmation.
- The final recommendation is the initial configuration when validation does not confirm a gain.
- `repetitions` remains supported as a legacy alias for measured search rounds.
- JSON reports now use schema version 2 and protocol version 2.0.

### Fixed

- Custom `DataLoader` instances no longer lose their batch size, sampler, or configured batching behavior during reconstruction.
- Worker scans now always include `num_workers=0` even when the initial loader uses workers.
- Balanced benchmark execution order is reproducible from the configured seed.
- Bootstrap intervals are used consistently for search ranking and paired validation.
- Validation truncated by the time budget cannot confirm a candidate; the initial configuration is retained.

### Known limitations

- Map-style datasets only; `IterableDataset` is not supported.
- Loading throughput only; no model training or inference is measured.
- The memory limit is sampled and advisory, not a strict system limit.
- macOS is not covered by CI in this release.

## [0.1.0] - 2026-11-15

### Added

- `apdo.optimize()` API with a recommended `LoaderConfig` and direct `DataLoader` keyword export.
- Two-stage grid search over `num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers`.
- Warmup passes, repeated steady-state measurements, first-batch startup timing, per-batch latency, and sample throughput.
- Parent-process RSS and system available-memory sampling with a soft `max_ram_gb` guard.
- CUDA host-to-device tensor copies when benchmarking a CUDA device, with peak CUDA allocation reporting.
- Bootstrap confidence intervals and simplicity-aware configuration selection.
- JSON report export and a self-contained HTML report.
- `apdo benchmark` CLI with dataset factories, resource limits, report paths, and Windows multiprocessing support.
- CPU and CUDA integration tests, Ruff configuration, and GitHub Actions CI.
- Packaging metadata for PyPI distribution.

### Known limitations

- Map-style datasets only; `IterableDataset` is not supported.
- Loading throughput only; no model training or inference is measured.
- The memory limit is sampled and advisory, not a strict system limit.
- macOS is not covered by CI in this release.
