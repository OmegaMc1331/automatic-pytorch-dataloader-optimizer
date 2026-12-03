# APDO v0.6.1 Benchmark and Qualification Report

## A. Status

This report covers the v0.6.1 release candidate. It records software verification, real-framework integration qualification on CPU and CUDA, economic regression coverage, and the limits of the evidence.

v0.6.1 is a reliability release. It does not claim a new general speedup. The qualification demonstrates that changed loader configurations reach the real framework runtime, that baseline mismatches are rejected, that dynamic padding and column removal are detected, and that the optional adapters preserve their loader-only scope.

## B. Release identity

| Field | Value |
| --- | --- |
| Package | `apdo` |
| Candidate version | `0.6.1` |
| Baseline release | `0.6.0` at commit `cfd6e3c` |
| Benchmark protocol | `6.0` |
| JSON schema | `5` (additive fields) |
| Integration protocol | `2` |
| Qualification date | 2026-12-02 |
| Distribution | GitHub Releases only; no PyPI publication |
| CPU evidence | `benchmarks/results/integrations-v0.6.1-cpu/` |
| CUDA evidence | `benchmarks/results/integrations-v0.6.1-cuda/` |

## C. Environment

| Component | Value |
| --- | --- |
| OS | Windows 11, 64-bit, build 10.0.26200 |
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

The runs were performed on one Windows laptop. Worker-startup failures and hangs are recorded as environmental incidents rather than converted into successful measurements.

## D. Final candidate verification

| Gate | Command | Result |
| --- | --- | --- |
| Lint | `python -m ruff check src tests benchmarks examples` | Passed |
| Format | `python -m ruff format --check src tests benchmarks examples` | Passed |
| Full test suite | `python -m pytest -q -m "not cuda"` with thread caps | 228 passed, 1 skipped, 1 deselected in 498.50 s |
| Targeted post-metadata tests | `python -m pytest -q tests/test_report.py tests/test_integrations.py tests/test_profitability.py` | 45 passed in 13.66 s |
| CPU framework qualification | `python benchmarks/qualify_integrations.py --profile full --device cpu` | 7 records accepted; 0 incidents |
| CUDA framework qualification | `python benchmarks/qualify_integrations.py --profile full --device cuda --rounds 2 --max-workers 1` | 7 records accepted; 0 incidents |
| CI qualification smoke | `python benchmarks/qualify_integrations.py --profile smoke --framework all --device cpu --rounds 2 --validation-rounds 4 --max-workers 1 --max-batches 4 --epochs 1 --limit-batches 1` | Lightning and Transformers `runtime_verified` |
| Build | `python -m build --outdir dist-v0.6.1` | Wheel and sdist created |
| Metadata | `python -m twine check dist-v0.6.1/*` | Passed |
| Clean wheel install | Temporary venv with system site packages, `pip install --no-deps` | Passed; import path from venv; import and CLI report `0.6.1` |

The stripped test selection excludes the explicit CUDA-only test path. The skipped test is `tests/test_optimizer.py:188`, which has no CUDA-only path to exercise.

## E. Qualification settings

| Setting | CPU | CUDA |
| --- | --- | --- |
| Device | CPU | CUDA |
| Search strategy | Grid | Grid |
| Loader rounds | 3 | 2 |
| Validation rounds | 10 | 10 |
| Maximum workers | 2 | 1 |
| Loader epochs | 3 | 3 |
| Batches per epoch | Full dataset | Full dataset |
| Seed | 42 | 42 |
| Torch threads | 1 | 1 |
| Cache | Off | Off |
| Incidents | 0 | 0 |

The CUDA run uses fewer rounds and one search worker because repeated worker startup can hang on Windows under pagefile pressure. The CPU run exercises the full worker search. Neither run is a general performance benchmark.

## F. Integration scenarios

| Scenario | Purpose |
| --- | --- |
| `lightning_worker_bound` | Exercise a worker-bound Lightning loader and verify the runtime loader settings. |
| `lightning_persistent_workers` | Exercise persistent workers and verify runtime persistence. |
| `lightning_controlled_application` | Apply an explicit non-default loader and verify that the runtime observes it. |
| `transformers_fixed_length` | Exercise a fixed-length Transformers loader and verify training-argument alignment. |
| `transformers_dynamic_padding` | Exercise variable sequence lengths and detect dynamic padding behavior. |
| `transformers_controlled_application` | Apply an explicit non-default loader and verify it in `Trainer.train`. |
| `transformers_column_removal` | Negative control expecting a mismatch when columns are removed under incompatible settings. |

Lightning and Transformers scenarios use deterministic sequential sampling so paired observations have verified batch structure and sample identity.

## G. CPU results

| Scenario | Status | Validation | Runtime | Applied configuration |
| --- | --- | --- | --- | --- |
| `lightning_worker_bound` | Passed | Confirmed | `runtime_verified` | `num_workers=2, pin_memory=False, prefetch_factor=2, persistent_workers=True` |
| `lightning_persistent_workers` | Passed | Confirmed | `runtime_verified` | `num_workers=2, pin_memory=False, prefetch_factor=2, persistent_workers=True` |
| `lightning_controlled_application` | Passed | Not needed | `runtime_verified` | `num_workers=1, pin_memory=False, prefetch_factor=2, persistent_workers=True` |
| `transformers_fixed_length` | Passed | Confirmed | `runtime_verified` | `num_workers=2, pin_memory=False, prefetch_factor=2, persistent_workers=True` |
| `transformers_dynamic_padding` | Passed | Confirmed | `runtime_verified` | `num_workers=2, pin_memory=False, prefetch_factor=2, persistent_workers=True` |
| `transformers_controlled_application` | Passed | Not needed | `runtime_verified` | `num_workers=1, pin_memory=False, prefetch_factor=2, persistent_workers=True` |
| `transformers_column_removal` | Expected mismatch | Regression | `runtime_mismatch` | `num_workers=0, pin_memory=False` |

The two controlled CPU scenarios applied an explicit one-worker loader even though the optimizer selected the initial configuration. Independent validation was therefore not needed for the optimizer result. Runtime verification confirms that the explicit loader was the loader observed during training.

## H. CUDA results

| Scenario | Status | Validation | Runtime | Applied configuration |
| --- | --- | --- | --- | --- |
| `lightning_worker_bound` | Passed | Confirmed | `runtime_verified` | `num_workers=1, pin_memory=False, prefetch_factor=4, persistent_workers=False` |
| `lightning_persistent_workers` | Passed | Confirmed | `runtime_verified` | `num_workers=1, pin_memory=True, prefetch_factor=2, persistent_workers=False` |
| `lightning_controlled_application` | Passed | Confirmed | `runtime_verified` | `num_workers=1, pin_memory=True, prefetch_factor=2, persistent_workers=True` |
| `transformers_fixed_length` | Passed | Confirmed | `runtime_verified` | `num_workers=0, pin_memory=True` |
| `transformers_dynamic_padding` | Passed | Confirmed | `runtime_verified` | `num_workers=1, pin_memory=False, prefetch_factor=2, persistent_workers=False` |
| `transformers_controlled_application` | Passed | Confirmed | `runtime_verified` | `num_workers=1, pin_memory=True, prefetch_factor=2, persistent_workers=True` |
| `transformers_column_removal` | Expected mismatch | Confirmed | `runtime_mismatch` | `num_workers=1, pin_memory=True, prefetch_factor=2, persistent_workers=False` |

The column-removal negative control is accepted only because the runner expects a mismatch. It verifies that the qualification detects incompatible pipeline behavior instead of reporting a false pass.

## I. What the qualification proves

The qualification proves that:

- Importing `apdo` works without importing Lightning or Transformers.
- Optional adapters load their frameworks lazily.
- Standard map-style DataLoader inputs are measured through the shared core optimizer.
- Transformers baseline batch size, `drop_last`, and sampler mismatches are rejected before measurement.
- Loader changes reach the Lightning and Transformers runtime when applied.
- Accelerate `DataLoaderShard` wrapping is unwrapped for comparison.
- Dynamic padding detection observes variable sequence lengths.
- The column-removal negative control reports a mismatch.
- Integration metadata, including alignment, fidelity, runtime application, and evaluation effects, is serialized into JSON and HTML reports.
- Lightning `Trainer.fit` and Transformers `Trainer.train` complete on CPU and CUDA with the reported configuration.
- Independent validation confirms the CPU Lightning worker scenarios, the CPU Transformers fixed-length and dynamic-padding scenarios, and all non-control CUDA scenarios. The two CPU controlled scenarios did not require validation because the optimizer selected the initial configuration.

It does not prove that:

- The adapter improves framework training throughput.
- A recommendation generalizes beyond the recorded micro-workload.
- Distributed, multi-device, tensor-parallel, streaming, or custom-batch-sampler pipelines work.
- A loader-only recommendation captures model, optimizer, scheduler, or precision effects.
- Arbitrary collate, dataset, or model-input semantics are verified.

## J. Integration boundary

Supported:

- Standard `torch.utils.data.DataLoader`.
- Map-style datasets.
- Single process and single device.
- Lightning 2.6.x and Transformers 5.14.x.
- Loaders whose sampler and dataset state APDO can isolate.
- Explicit `user_asserted` or `structural_only` pipeline contracts.

Rejected before measurement:

- DataLoader subclasses.
- `IterableDataset` streaming loaders.
- `DistributedSampler`.
- Custom batch samplers other than a standard `BatchSampler`.
- Initialized multi-process `torch.distributed`.
- Distributed environment variables.
- Multi-device or distributed Lightning trainers.
- Active Lightning training or an unprepared DataModule that defines `setup()`.
- Multi-process Transformers `TrainingArguments`.
- Transformers training mode and `auto_find_batch_size`.
- Loaders whose sampler or dataset state cannot be isolated.

The adapters do not mutate the DataModule or `TrainingArguments`. The caller applies the result with `build_dataloader()` or `build_training_arguments()`.

## K. Economic correctness evidence

v0.6.1 keeps the v0.6.0 mean paired lifecycle estimate and bootstrap mean interval, and fixes zero-cost break-even boundaries.

Regression coverage includes:

- `test_zero_cost_never_slower_candidate_has_no_break_even`.
- `test_zero_cost_fixed_overhead_amortizes_to_a_finite_break_even`.
- `test_zero_cost_equal_first_epoch_counts_first_positive_epoch`.
- `test_mean_paired_savings_define_the_economic_estimate`.
- `test_break_even_with_negative_recurring_savings_has_limited_horizon`.

The economic tests are deterministic software checks, not market or training-cost measurements.

## L. Cache and reporting evidence

Framework-aware cache identity remains versioned by framework, framework version, loader class, dataset class, sampler class, batch settings, isolation status, device mode, integration protocol, and supported argument values.

JSON schema remains `5`. Reports include integration protocol `2` and additive fields for baseline alignment, pipeline fidelity, runtime application, unsupported features, evaluation scope, and evaluation side effects.

## M. Environmental incidents and limits

A full CUDA qualification with a larger repeated-worker search deadlocked in `torch/utils/data/dataloader.py` `_try_get_data` on Windows. The final CUDA qualification completed with `--max-workers 1` and `--rounds 2`. Controlled and column-removal scenarios also use `search_workers=1` to avoid cumulative worker churn.

These settings are documented limitations of the qualification environment. They do not relax any product assertion, and the CPU qualification retains the full worker search.

## N. Release decision

The v0.6.1 candidate is accepted for release when the final full test suite, lint, format, build, metadata, and clean-wheel install checks pass on the final tree. The release remains GitHub-only unless PyPI publication is explicitly authorized.
