# APDO v0.6.0 Baseline Audit

This audit records the baseline used for v0.6.0 and the source-level gaps that the release addresses. It was performed against the v0.5.1 release commit (`e2a8bdc2ad99e8d0dc5e5d1f1be325488f54426a`) and the post-release verification commit on `main` (`6fa1178fc6912f859953de2bd9ccbdaf6bbb0117`).

The audit distinguishes confirmed defects from absent features and environmental incidents. It does not convert a missing performance gain into a software defect.

## 1. Preserved baseline

The following v0.5.1 behavior is intentionally retained:

- Grid search remains the default.
- The v0.4.1 confirmation gate remains unchanged: at least eight valid fresh paired observations, complete planned validation, an exact one-sided paired sign test at alpha 0.05, independent validation, `minimum` and `positive` policies, explicit invalid-observation handling, and safe fallback to the initial configuration.
- Loader, training, adaptive, budget, cache, comparability, stability, and CLI behavior remain available.
- Map-style datasets and standard `DataLoader` construction remain the supported core path.
- Core import and use do not require Lightning or Transformers.
- DDP, FSDP, DeepSpeed, multi-node execution, and distributed training are out of scope.
- Distribution remains GitHub Releases only; PyPI publication is not authorized.

## 2. Confirmed economic accounting issue

v0.5.1 calculated lifecycle durations with `statistics.median` and bootstrapped a median interval. It then forced each interval bound outward until it contained the median point estimate.

That produced inconsistent economic statements:

- `baseline_future_duration_s` and `optimized_future_duration_s` were medians, while the reported interval came from a separate bootstrap.
- The interval was not the uncertainty of the reported central estimate.
- Forcing containment hid the difference between the point estimate and the interval.
- A claim such as "savings are within the interval" was not supported by the paired lifecycle mean identity.

v0.6.0 uses the mean paired lifecycle savings for the central future durations and gross savings. The 95% interval is a percentile bootstrap of that mean. The interval is not widened to contain the point estimate, because the point estimate and interval are both estimates of the same mean.

Regression coverage: `tests/test_metrics.py::test_bootstrap_mean_interval_is_deterministic`, `tests/test_profitability.py::test_mean_paired_savings_define_the_economic_estimate`.

## 3. Confirmed break-even issue

v0.5.1 derived break-even from the planned-horizon future durations and then attempted a piecewise correction. The result was brittle:

- A negative subsequent-epoch delta could suppress a break-even that had already occurred at the first epoch.
- A first-epoch saving above the required amount could still produce a later threshold.
- The reported continuous threshold, minimum whole epoch, and session count could disagree.
- The planned horizon's profitability could incorrectly govern whether a smaller horizon had a break-even.

v0.6.0 derives break-even directly from the fixed, first-epoch, and recurring deltas:

- Domain starts at epoch 1.
- If first-epoch savings already reach the per-session cost allocation, break-even is epoch 1 and the minimum whole epoch is 1.
- If first-epoch savings are below the allocation and recurring savings are non-positive, no finite break-even exists.
- Otherwise the continuous threshold is `1 + (required - first_epoch_savings) / recurring_savings`.
- The minimum whole epoch is the ceiling of that threshold.
- Break-even sessions divide the optimization cost by savings at the planned session length and are omitted when that length is unprofitable.

A non-monotonic savings curve can therefore have an early break-even and an unprofitable longer horizon. The report preserves the planned-horizon status separately from the break-even field.

Regression coverage: `tests/test_profitability.py::test_break_even_handles_negative_recurring_savings`, `test_zero_recurring_savings_have_no_break_even`, `test_negative_recurring_savings_limit_the_profitable_horizon`.

## 4. Missing integration architecture

v0.5.1 exposed only the core optimizer and loader abstractions. There was no supported path for a Lightning `LightningDataModule` or a Transformers `TrainingArguments` object, and no way to record framework-specific cache identity or report metadata.

v0.6.0 adds optional adapters:

- `apdo.integrations.optimize_datamodule`.
- `apdo.integrations.optimize_training_arguments`.
- Lazy package dispatch so importing `apdo` does not import either framework.
- One `IntegrationResult` wrapper that delegates to the core `OptimizationResult` rather than duplicating its methods.
- Integration metadata in JSON and HTML reports.
- A public `cache_identity_context` mapping so framework-specific identity is included in cache keys.

The adapters call the same `optimize` function. They do not reimplement search, validation, lifecycle measurement, or profitability.

## 5. Boundary and compatibility decisions

- Lightning support is constrained to the locally qualified `2.6.x` range.
- Transformers support is constrained to the locally qualified `5.14.x` range.
- Accelerate is installed with the Transformers extra but is not imported by the adapter.
- Missing optional dependencies raise `IntegrationUnavailableError` with an install instruction.
- A missing transitive dependency in an otherwise installed framework raises `IntegrationError` instead of being reported as an absent extra.
- `DataLoader` subclasses, `IterableDataset`, `DistributedSampler`, custom batch samplers, distributed environments, multi-device trainers, and loaders whose sampler or dataset state cannot be isolated are rejected before measurement.
- Adapters do not mutate the DataModule or `TrainingArguments`; the recommendation is applied by the caller.
- Adapters measure data loading only. They do not claim framework training throughput and do not start training.

## 6. Framework qualification environment

Local qualification environment:

- Windows 11 x64.
- Python 3.14.5.
- PyTorch 2.14.0+cu130.
- CUDA 13.0.
- NVIDIA GeForce RTX 4060 Laptop GPU.
- 16 logical CPUs.
- 15.7 GiB RAM.
- Lightning 2.6.6.
- Transformers 5.14.1.
- Accelerate 1.16.0.

CPU qualification and CUDA qualification execute real training steps:

- Lightning: `Trainer.fit` with `max_steps=2` and `limit_train_batches=2`.
- Transformers: `Trainer.train` with `max_steps=2` and a tiny GPT-2 model.

Both use the recommended loader configuration where the result differs from the original. In the controlled micro-workload the recommended configuration was the original `num_workers=0, pin_memory=False`, so the application step was a no-op. The adapter application path is additionally covered by unit tests and by the Transformers `build_training_arguments` round trip.

## 7. Environmental incidents

Windows worker startup remains susceptible to DLL/pagefile failures under memory pressure (`WinError 1114`, `WinError 1455`, OpenBLAS allocation failures). An earlier v0.6.0 full run had one worker-based benchmark test fail once with `WinError 1114`; it passed immediately when rerun with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. The final full suite passed with 215 tests and one skip. This is recorded as an environmental incident, not a silent test exclusion.

A CUDA integration qualification run with a larger worker search hung during persistent-worker warmup on Windows. The final scoped qualification used one worker and completed on both CPU and CUDA. This is recorded as an environmental limitation, not a framework incompatibility.

The integration qualification runner uses bounded qualification settings, explicit thread caps, and a script entry point with the Windows `if __name__ == "__main__"` guard.

## 8. Protocol and reporting

Protocol 6.0 records the mean-based economic estimate, generalized break-even, optional integration measurement scope, and integration-aware cache identity. JSON schema remains version 5 because the new fields are additive and no existing field changes type.

The report method and limitation text now distinguishes:

- Loader-only integration measurement from framework training measurement.
- Median throughput uncertainty from validation median-gain uncertainty from economic mean-savings uncertainty.
- Manual application from automatic mutation.
