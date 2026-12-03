# APDO v0.6.1 Baseline Audit

This audit records the v0.6.0 baseline, the confirmed integration and economic gaps that v0.6.1 addresses, and the evidence used to accept the fixes. The audit was performed against the v0.6.0 release commit (`cfd6e3c`) and the post-release verification commit on `main` (`c88c2aa`).

The release is a reliability correction. It does not claim a new general speedup, a new framework version range, or a change to the v0.4.1 statistical confirmation gate.

## 1. Preserved baseline

The following behavior is intentionally retained:

- Grid search remains the default search strategy.
- The v0.4.1 confirmation gate remains unchanged: at least eight valid fresh paired observations, complete planned validation, an exact one-sided paired sign test at alpha 0.05, independent validation, `minimum` and `positive` policies, explicit invalid-observation handling, and safe fallback to the initial configuration.
- Loader, training, adaptive, budget, cache, comparability, stability, and CLI behavior remain available.
- Map-style datasets and standard `DataLoader` construction remain the supported core path.
- Core import and use do not require Lightning or Transformers.
- DDP, FSDP, DeepSpeed, multi-node execution, and distributed training remain out of scope.
- Distribution remains GitHub Releases only. PyPI publication is not authorized.
- Public APIs remain `apdo.optimize`, `optimize_datamodule`, `optimize_training_arguments`, `result.best_config`, `validation`, `profitability`, `build_dataloader()`, `build_training_arguments()`, `summary()`, `to_json()`, and `to_html()`.

## 2. Transformers baseline alignment

v0.6.0 measured the loader obtained from the caller's `DataLoader` but did not require it to match the loader that `TrainingArguments` requested. A Trainer configured for a different batch size, `drop_last`, sampling strategy, or effective world size could therefore be benchmarked as if the measured loader were its baseline.

v0.6.1 rejects the measurement before benchmarking when the measured loader and the requested Trainer baseline disagree on:

- Batch size.
- `drop_last`.
- Sampler class.
- Sampling strategy.

The adapter also records gradient accumulation and world size as an effective train batch size, and reports when a data seed may seed a sampler whose generator it cannot inspect. These are reported as alignment context rather than silently treated as identical.

Transformers 5.14.1 does not expose `dataloader_shuffle` or `dataloader_class`. Its `train_sampling_strategy` is `"random"` by default. A `dataloader_prefetch_factor` of `None` is normalized to the framework default of `2` when workers are present before comparison and before any proposed update.

Regression coverage: `tests/test_integrations.py::test_transformers_rejects_batch_size_mismatch_before_benchmarking`, `test_transformers_rejects_sampler_mismatch_before_benchmarking`, and `test_transformers_applies_only_changed_normalized_fields`.

## 3. Loader-only scope and unsupported features

v0.6.0 could imply that an adapter recommendation governed framework training. The adapters measure data loading only. v0.6.1 makes that boundary explicit:

- Transformers optimization rejects training mode and `auto_find_batch_size`.
- Transformers unsupported or unmeasured fields are reported instead of silently inferred.
- Lightning optimization rejects active training, an attached `Trainer` that is training, and `use_distributed_sampler=True`.
- A Lightning DataModule that defines `setup()` must be prepared, or the caller must pass `datamodule_prepared=True`.
- Evaluation loaders remain out of scope. Transformers `dataloader_*` settings also affect evaluation loaders, so the report records that effect without measuring it.

Regression coverage: `test_transformers_rejects_training_scope`, `test_lightning_rejects_training_scope`, `test_lightning_rejects_active_trainer`, and `test_lightning_requires_explicit_datamodule_preparation`.

## 4. Pipeline fidelity

v0.6.0 reported loader isolation but did not distinguish a structurally aligned loader from a fully verified training pipeline. Dynamic padding, column removal, dataset identity, and collate behavior could differ without a report-level indication.

v0.6.1 adds an optional `pipeline_contract` with explicit states:

- `user_asserted` when the caller asserts the unverified semantics.
- `structural_only` when only loader structure and configuration were checked.
- `mismatch` when asserted values conflict with the measured loader.

The qualification compares batch keys and observes dynamic sequence lengths in a real framework runtime. It does not claim to prove arbitrary collate, dataset, or model-input semantics.

Regression coverage: `test_transformers_pipeline_contract_is_user_asserted` and `test_transformers_pipeline_contract_mismatch_is_rejected`.

## 5. Runtime application evidence

v0.6.0 could report an application status without observing the loader that the framework actually used. v0.6.1 adds `IntegrationResult.record_runtime_application` and reports `runtime_verified`, `runtime_mismatch`, and `not_applied`.

The qualification captures batches in the real training path. For Lightning it records batches after the framework has constructed and wrapped the loader. For Transformers it records batches in `TrainerWithObservation.compute_loss`, because Transformers 5.14 `TrainerCallback` has no `on_train_batch_start` or `on_train_batch_begin` hook.

Accelerate wraps the loader in `accelerate.data_loader.DataLoaderShard`, whose `batch_size` is `None`. v0.6.1 unwraps `base_dataloader` before comparison and falls back to `base.batch_sampler.batch_size` when the wrapper does not expose a batch size.

Regression coverage: `tests/test_integrations.py::test_integration_result_records_runtime_application` plus the runtime evidence in both qualification summaries.

## 6. Zero-cost break-even

v0.6.0 derived break-even from fixed, first-epoch, and recurring deltas, but zero optimization cost exposed three boundary errors:

- A never-slower zero-cost candidate did not break even immediately.
- Delayed fixed overhead did not amortize to a finite break-even.
- Equal first-epoch durations and positive recurring savings did not count the first positive epoch.

v0.6.1 corrects the zero-cost domain, keeps the threshold at or above epoch 1, and handles equal first-epoch savings with positive recurring savings. The general positive-cost formula is unchanged.

Regression coverage: `tests/test_profitability.py::test_zero_cost_never_slower_candidate_has_no_break_even`, `test_zero_cost_fixed_overhead_amortizes_to_a_finite_break_even`, and `test_zero_cost_equal_first_epoch_counts_first_positive_epoch`.

## 7. Qualification detectability

The v0.6.0 qualification used a no-op controlled workload. It demonstrated that the adapters, cache identity, reporting, and real framework training ran, but it did not prove that a changed loader reached the runtime.

v0.6.1 adds:

- Worker-bound and persistent-worker scenarios.
- A controlled application scenario that applies an explicit loader and verifies the runtime observation.
- A dynamic-padding scenario with variable sequence lengths.
- A column-removal negative control that must report `expected_mismatch` rather than a false pass.
- Deterministic sequential sampling for Lightning and Transformers so paired observations have verified batch structure and sample identity.

The qualification variable-length dataset uses block lengths `[8 + ((index // 16) % 5) * 4 for index in range(size)]`. Sequential batches therefore contain varying maximum lengths and exercise dynamic padding detection.

## 8. Qualification environment

Local qualification environment:

- Windows 11 x64, build 10.0.26200.
- Python 3.14.5.
- PyTorch 2.14.0+cu130.
- CUDA 13.0.
- NVIDIA GeForce RTX 4060 Laptop GPU.
- 16 logical CPUs.
- 15.7 GiB RAM.
- Lightning 2.6.6.
- Transformers 5.14.1.
- Accelerate 1.16.0.
- Thread caps `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.

CPU qualification used the full round and worker defaults (`--rounds 3 --max-workers 2`). CUDA qualification used `--rounds 2 --max-workers 1` after repeated worker startup hung on Windows. The reduced CUDA setting is an environmental mitigation, not a framework compatibility claim.

## 9. Environmental incidents

Windows worker startup remains susceptible to DLL and pagefile failures under memory pressure (`WinError 1114`, `WinError 1455`, OpenBLAS allocation failures). A full CUDA qualification with a larger repeated-worker search deadlocked in `torch/utils/data/dataloader.py` `_try_get_data`. The final CUDA run completed with `--max-workers 1` and `--rounds 2`.

The qualification runner also restricts controlled and column-removal scenarios to `search_workers=1` to avoid cumulative worker churn. These incidents are recorded as environmental limitations, not hidden test exclusions.

## 10. Protocol and reporting

- Integration protocol advances to `2`.
- JSON schema remains `5` because all new fields are additive.
- Benchmark protocol remains `6.0` because the release does not change benchmark measurement semantics.
- Reports distinguish loader-only measurement, structural or user-asserted pipeline fidelity, runtime application, unsupported features, evaluation scope, and evaluation side effects.

The integration metadata is included in JSON and HTML reports and in framework-aware cache identity.
