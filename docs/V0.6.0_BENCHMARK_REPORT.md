# APDO v0.6.0 Benchmark and Qualification Report

## A. Status

This report covers the v0.6.0 release candidate. It records software verification, framework integration qualification, CPU and CUDA real-training checks, economic regression coverage, and the limits of the evidence.

v0.6.0 is an integration and correctness release. It does not claim a new general speedup. The controlled integration workload recommended the original loader configuration, so the measured application was a no-op. The qualification demonstrates that the adapters, cache identity, reporting, and real framework training paths work; it does not demonstrate a performance gain.

## B. Release identity

| Field | Value |
| --- | --- |
| Package | `apdo` |
| Candidate version | `0.6.0` |
| Benchmark protocol | `6.0` |
| JSON schema | `5` (additive fields) |
| Integration protocol | `1` |
| Qualification date | 2026-12-01 |
| Distribution | GitHub Releases only; no PyPI publication |
| Evidence bundle | `benchmarks/evidence-v0.6.0/` |
| Release commit, tag, and CI run | Recorded in `docs/V0.6.0_DELIVERY.md` after publication |

## C. Environment

| Component | Value |
| --- | --- |
| OS | Windows 11, 64-bit |
| Python | 3.14.5 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| CPU | 16 logical processors |
| RAM | 15.7 GiB |
| Lightning | 2.6.6 |
| Transformers | 5.14.1 |
| Accelerate | 1.16.0 |
| Thread caps | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |

The runs were performed on one Windows laptop. Worker-startup failures and hangs under memory pressure are environmental incidents; they are recorded rather than converted into successful measurements.

## D. Full verification

| Gate | Command | Result |
| --- | --- | --- |
| Lint | `python -m ruff check src tests benchmarks examples` | Passed |
| Format | `python -m ruff format --check src tests benchmarks examples` | Passed; 60 files |
| Full test suite | `python -m pytest -q` with thread caps | 215 passed, 1 skipped in 840.59 s |
| Skip | `tests/test_optimizer.py:188` | No CUDA-only path to exercise |
| Integration unit tests | `python -m pytest -q tests/test_integrations.py` | Passed in targeted verification |
| Economic and metric regressions | Profitability, metrics, cache, and report tests | Passed |
| CPU framework qualification | `benchmarks/qualify_integrations.py --device cpu` | Both frameworks passed |
| CUDA framework qualification | `benchmarks/qualify_integrations.py --device cuda` | Both frameworks passed |
| Build | `python -m build --outdir dist-v0.6.0` | Wheel and sdist created |
| Metadata | `python -m twine check dist-v0.6.0/*` | Passed |
| Clean wheel install | Temporary venv, `pip install --no-deps` | Passed; import and CLI report `0.6.0` |

The full suite passed on the final candidate tree. An earlier long run had a Windows worker DLL-load failure in a single worker-based test; the test passed on retry and the final suite passed. No product assertion failed in the final run.

## E. Qualification settings

| Setting | Value |
| --- | --- |
| Frameworks | Lightning 2.6.6, Transformers 5.14.1 |
| Device | CPU and CUDA |
| Search strategy | Grid |
| Loader rounds | 2 |
| Validation rounds | 4 |
| Maximum workers | 1 |
| Batches per epoch | 2 |
| Loader epochs | 1 |
| Training steps | 2 |
| Training batches | 2 |
| Seed | 42 |
| Cache | Off |
| Planned epochs / sessions | 1 / 1 |

The settings were reduced from the runner defaults after a higher-worker CUDA search hung during a persistent-worker warmup. The final scoped configuration completed twice, once per device, and exercised the adapter, search, validation, report serialization, recommended loader rebuild, and real framework training.

## F. Results

| Device | Framework | Status | Compatibility | Recommended | Proposed changes | Training |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | Lightning 2.6.6 | Passed | Verified | `num_workers=0, pin_memory=False` | None | `Trainer.fit`, 2 steps, finished |
| CPU | Transformers 5.14.1 | Passed | Verified | `num_workers=0, pin_memory=False` | None | `Trainer.train`, 2 steps, loss 3.0261 |
| CUDA | Lightning 2.6.6 | Passed | Verified | `num_workers=0, pin_memory=False` | None | `Trainer.fit`, 2 steps, finished |
| CUDA | Transformers 5.14.1 | Passed | Verified | `num_workers=0, pin_memory=False` | None | `Trainer.train`, 2 steps, loss 3.0208 |

Both adapters reported:

- Measurement scope: `single_process_single_device_data_loading`.
- Loader isolation: `verified`; managed global RNG and sampler state.
- Application status: `manual`.
- Original and recommended loader: `num_workers=0, pin_memory=False`.
- Transformers supported fields: all four `dataloader_*` fields available in 5.14.1.
- Framework model, optimizer, scheduler, precision, device policy, and training arguments other than supported loader fields remained outside adapter mutation.

The no-op recommendation is a valid outcome for a small in-memory micro-workload. It also checks that the report does not fabricate a change when the optimizer finds none.

## G. What the framework qualification proves

The qualification proves that:

- Importing `apdo` works without importing Lightning or Transformers.
- The optional adapters load their frameworks lazily.
- Standard map-style DataLoader inputs are measured through the shared core optimizer.
- Framework version checks accept the qualified versions.
- Integration metadata is serialized into JSON and HTML reports.
- The recommended loader can be rebuilt and used.
- Lightning `Trainer.fit` and Transformers `Trainer.train` can run with the returned configuration.
- CPU and CUDA single-device paths both complete.

It does not prove that:

- The adapter improves framework training throughput.
- A recommendation generalizes beyond the recorded micro-workload.
- Distributed, multi-device, tensor-parallel, streaming, or custom-batch-sampler pipelines work.
- A loader-only recommendation captures model, optimizer, scheduler, or precision effects.

## H. Integration boundary

Supported:

- Standard `torch.utils.data.DataLoader`.
- Map-style datasets.
- Single process and single device.
- Lightning 2.6.x and Transformers 5.14.x.
- Loaders whose sampler and dataset state APDO can isolate.

Rejected before measurement:

- DataLoader subclasses.
- `IterableDataset` streaming loaders.
- `DistributedSampler`.
- Custom batch samplers other than a standard `BatchSampler`.
- Initialized multi-process `torch.distributed`.
- Distributed environment variables.
- Multi-device or distributed Lightning trainers.
- Multi-process Transformers `TrainingArguments`.
- Loaders whose sampler or dataset state cannot be isolated.

The adapters do not mutate the DataModule or `TrainingArguments`. The caller applies the result with `build_dataloader()` or `build_training_arguments()`.

## I. Economic correctness evidence

v0.6.0 changes the central lifecycle estimate from a median to the mean paired lifecycle savings and bootstraps that same mean. Interval widening was removed. Break-even now starts at epoch 1 and handles negative or zero recurring savings without suppressing a first-epoch break-even.

Regression coverage includes:

- `test_bootstrap_mean_interval_is_deterministic`.
- `test_mean_paired_savings_define_the_economic_estimate`.
- `test_break_even_handles_negative_recurring_savings`.
- `test_zero_recurring_savings_have_no_break_even`.
- `test_negative_recurring_savings_limit_the_profitable_horizon`.

The economic tests are deterministic software checks, not market or training-cost measurements.

## J. Cache identity evidence

The public `cache_identity_context` mapping is normalized to a JSON object, sorted, and included in cache identity and cache payload. Framework adapters inject framework name, version, loader class, dataset class, sampler class, batch settings, isolation status, CPU/CUDA mode, and supported argument values.

Covered by:

- `test_cache_identity_context_is_normalized`.
- `test_cache_identity_context_rejects_non_json_values`.
- Integration cache-context tests.
- Framework cache identity recorded in the qualification reports.

## K. Evidence artifacts

| Artifact | SHA-256 |
| --- | --- |
| `qualification-cpu/summary-cpu.json` | `4607eb6bab223a0a0d63ca05626ee7e77955d33e61c8ac78ac960e429cf2b7b5` |
| `qualification-cpu/lightning-cpu.json` | `7b161527aefa3e5d4a39384017da1b55d92b0e158a03f4445befe2a2d9382cf1` |
| `qualification-cpu/transformers-cpu.json` | `fae38869e25afd7e24d5f4f6196111bd8efe92e3b2f0e4c008c6ac7f3107e7f9` |
| `qualification-cuda/summary-cuda.json` | `fa91719d778080be4cfdef0bd056064f5d53d74923021a39d9873f2c0147331f` |
| `qualification-cuda/lightning-cuda.json` | `87e63619f17ed82b6dad1273e6bbddae00650da95717cdff6601b36107c921e0` |
| `qualification-cuda/transformers-cuda.json` | `fbe348fad28702259df45aceb60a882d1284398ff551112eb7582ac1042c2585` |

The bundle also contains the full test log, Ruff logs, documentation copies, and a manifest with per-file checksums.

## L. Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

python -m pytest -q

python benchmarks/qualify_integrations.py `
  --framework all `
  --device cpu `
  --rounds 2 `
  --validation-rounds 4 `
  --max-workers 1 `
  --max-batches 2 `
  --epochs 1 `
  --train-steps 2 `
  --limit-batches 2 `
  --seed 42 `
  --output-directory benchmarks/results/integrations-v0.6.0-cpu

python benchmarks/qualify_integrations.py `
  --framework all `
  --device cuda `
  --rounds 2 `
  --validation-rounds 4 `
  --max-workers 1 `
  --max-batches 2 `
  --epochs 1 `
  --train-steps 2 `
  --limit-batches 2 `
  --seed 42 `
  --output-directory benchmarks/results/integrations-v0.6.0-cuda
```

## M. Known limitations

- The integration qualification used a tiny in-memory workload and two training steps.
- The recommended configuration was unchanged, so the framework application path was exercised as a no-op in qualification.
- Loader application is covered by unit tests and the Transformers argument round trip.
- Worker search was limited to one worker because higher-worker Windows runs hung during persistent-worker warmup.
- The qualification does not establish a framework speedup.
- Distributed, streaming, and custom-sampler paths are rejected by design.
- Windows worker startup remains susceptible to DLL and pagefile failures under memory pressure.
- The full suite skipped one CUDA-only optimizer branch because no CUDA-only path was available in that test.
- CI coverage for the new optional integration job is recorded separately after the release commit is pushed.

## N. Conclusion

v0.6.0 passes the full software test suite, lint, format, and CPU/CUDA integration qualification. The framework adapters are optional, lazy, single-device, loader-only, and preserve the v0.4.1 statistical gate. The controlled qualification recommended no change; the release therefore claims a verified integration and correctness improvement, not a measured speedup.
