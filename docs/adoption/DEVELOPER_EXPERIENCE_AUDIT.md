# APDO v1.0.0 Developer Experience Audit

This report records a first-time developer audit of `apdo==1.0.0` installed directly from PyPI in a completely isolated Python environment outside the APDO source repository, plus a usability audit of the published documentation.

All raw artifacts from this audit are archived in [`benchmarks/evidence-adoption-v1.0.0/developer-experience/`](../../benchmarks/evidence-adoption-v1.0.0/developer-experience/).

## 1. Isolated Installation Environment

- **Host OS**: Windows 11 (12-core / 16-thread Intel Core i5-12500H, 16 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU).
- **Python**: `3.12.10` (`python -m venv`, no `--system-site-packages`, working directory `D:\apdo-adoption-work\ftux_audit`, completely outside the repository).
- **Command**: `python -m pip install apdo==1.0.0` (exclusively from PyPI).
- **Resolved `apdo` wheel**: `apdo-1.0.0-py3-none-any.whl` (`154 KB`, SHA256 `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7`).
- **Resolved `torch` wheel**: `torch-2.15.0-cp312-cp312-win_amd64.whl` (`126.7 MB`, CPU-only build `2.15.0+cpu`, `cuda=False`), plus 9 transitive PyTorch dependencies (`filelock`, `fsspec`, `jinja2`, `MarkupSafe`, `mpmath`, `networkx`, `setuptools`, `sympy`, `typing-extensions`).
- **Dependency check (`pip check`)**: `No broken requirements found.`
- **Import verification**: `apdo.__version__ == "1.0.0"`, imported exclusively from `<venv>\Lib\site-packages\apdo\__init__.py`.

### Installation Timing Separation

Network/filesystem installation cost is strictly separated from APDO engine execution time:

| Step | Measured Duration | Notes |
| --- | ---: | --- |
| Virtual environment creation (`python -m venv`) | `40.81 s` | Created on secondary exFAT drive (`D:`, 256 KB allocation units) because `C:` had `< 0.4 GB` free. |
| `pip install apdo==1.0.0` (total wall time) | `1,269.35 s` | Dominated by extracting `torch`'s ~12,000 files on exFAT `D:`. Network download was `~11 s` for `torch` (`126.7 MB` at `11.2 MB/s`) and `< 0.2 s` for `apdo` (`154 KB`). |
| `apdo --version` | `6.16 s` | Cold CLI startup (dominated by `import torch`). Output: `apdo 1.0.0`. |
| `apdo cache list` | `2.02 s` | Output: `No cached recommendations in <USER_HOME>\.apdo\cache`. |

> **Important installation caveat for Windows CUDA users**: Running `pip install apdo==1.0.0` in a fresh Windows virtual environment resolves PyPI's default CPU-only `torch` wheel (`torch 2.15.0+cpu`, `cuda=False`), even on a machine with an NVIDIA RTX 4060 GPU. CUDA users must install PyTorch from the PyTorch CUDA index URL *before* installing `apdo`.

## 2. First-Time Optimization & Export Verification

| Check | Status | Measured Duration | Key Observed Details |
| --- | --- | ---: | --- |
| Literal README Quickstart (`TensorDataset(512, 32)`, `rounds=3`, `validation_rounds=10`, `max_batches=50`, default `max_workers=8`, `grid`) | Pass (slow) | `199.89 s` | `best_config`: `num_workers=0, pin_memory=False`; `validation.status`: `not_needed`; `0` failures; schema `5`, protocol `6.0`. |
| Same Quickstart with `max_workers=2` | Pass | `70.31 s` | `best_config`: `num_workers=0, pin_memory=False`; `validation.status`: `not_needed`; `profitability`: `not_profitable` (`net -70.30 s`). |
| Existing `DataLoader` (`batch_size=64, shuffle=True, drop_last=True, num_workers=0`, `max_workers=2`) | Pass (caveat) | `74.86 s` | Preserved `batch_size=64` and `drop_last=True`. Default `selection_metric="sustained"` confirmed `num_workers=2, prefetch_factor=4` on 8 batches because first-batch startup is excluded from sustained throughput. |
| CLI `apdo benchmark --dataset cli_sample:build_dataset --batch-size 32 --device cpu --rounds 2 --validation-rounds 10 --max-workers 2 --max-batches 16 --json ... --html ...` | Pass | `55.82 s` | Exit code `0`; wrote valid JSON (`196,211 bytes`) and HTML (`28,928 bytes`). |
| JSON export (`result.to_json`) | Pass | `< 0.1 s` | `268,400–324,525 bytes`; schema version `5`, protocol `6.0`. |
| HTML export (`result.to_html`) | Pass | `< 0.1 s` | `28,928–31,374 bytes`; self-contained, zero `http://` or `https://` remote asset references. |
| Recommendation application (`result.build_dataloader()`) | Pass | `< 0.1 s` | Returned standard `DataLoader` yielding expected `(32, 32)` and `(32,)` batch tensors. |

### Integration Effort Metrics

- **Required lines of integration code**:
  - Dataset mode: `3` lines (`from apdo import optimize`, `result = optimize(dataset, batch_size=32, ...)`, `loader = result.build_dataloader()`).
  - Existing `DataLoader` mode: `3` lines (`result = optimize(dataloader=original_loader, ...)`, `loader = result.build_dataloader()`).
  - End-to-end training mode: `~10–15` lines (requires writing a zero-argument `training_step_factory()` that builds fresh isolated model + optimizer state per trial).
- **Required user knowledge**:
  - Basic PyTorch `DataLoader` API.
  - Windows/macOS `spawn` multiprocessing constraints (`if __name__ == "__main__":`, top-level picklable datasets and `collate_fn`).
  - Difference between `selection_metric="sustained"` (excludes first-batch startup and teardown) and `selection_metric="amortized"` (includes full trial lifecycle).

## 3. Error-Message Clarity Audit

Seven common first-time-user mistakes and one Windows closure-pickling scenario were tested directly against `apdo==1.0.0`:

| Probe | Exception Type | Observed Message | Clarity Assessment |
| --- | --- | --- | --- |
| `IterableDataset` input | `DatasetError` | `IterableDataset is not supported in v0.4.0; use a map-style dataset with __len__ and __getitem__` | Actionable, **but contains stale version string `"in v0.4.0"` in v1.0.0**. |
| Both `dataset` and `dataloader` | `ConfigurationError` | `pass either dataset or dataloader, not both; dataloader_factory is also mutually exclusive with dataset and dataloader` | Clear and actionable. |
| `batch_size` override with existing loader | `ConfigurationError` | `batch_size cannot override an existing DataLoader; pass the dataset API or create a DataLoader with the intended batch size` | Clear and actionable. |
| `DataLoader` subclass | `ConfigurationError` | `DataLoader subclasses are not supported because APDO cannot verify that their behavior is preserved; construct a standard DataLoader` | Clear and actionable. |
| `mode="training"` without `training_step_factory` | `ConfigurationError` | `training mode requires training_step_factory; APDO never starts model training implicitly` | Clear and actionable. |
| `optimize_datamodule` without `lightning` | `IntegrationUnavailableError` | `Lightning integration requires the optional dependency 'lightning'; install it with pip install "apdo[lightning]"` | Clear and actionable. |
| `optimize_training_arguments` without `transformers` | `IntegrationUnavailableError` | `Transformers integration requires the optional dependency 'transformers'; install it with pip install "apdo[transformers]"` | Clear and actionable. |
| Local closure `collate_fn` on Windows (`max_workers=2`) | Handled gracefully (`0.08 s`) | Retained `num_workers=0`; recorded `AttributeError: Can't get local object ...` in `failures` for `num_workers=1, 2`. | Safe fallback, but child spawn teardown printed noisy `[WinError 6]` tracebacks and `summary()` did not highlight pickling as the root cause. |

## 4. Friction Points Identified During First-Time Use

1. **Literal README Quickstart is slow and unsafe on Windows**:
   - The first README code snippet had no `if __name__ == "__main__":` guard (which fails immediately on Windows `spawn` when workers > 0).
   - Running with default `search_strategy="grid"` and default `max_workers` (8 on this 16-thread CPU) took `199.89 s` on a 512-sample in-memory `TensorDataset` only to keep `num_workers=0`.
2. **Repeated PyTorch NumPy warning in fresh installs**:
   - Because `apdo==1.0.0` declares only `torch>=2.10` (and `torch` does not declare `numpy`), every spawned worker process in a fresh PyPI environment emits `UserWarning: Failed to initialize NumPy: No module named 'numpy'` — over 150 lines during a single quickstart run.
3. **Default `selection_metric="sustained"` can confirm startup-harmful worker counts on tiny loaders**:
   - On the 8-batch (`512 / 64`) in-memory `TensorDataset`, `selection_metric="sustained"` confirmed `num_workers=2, prefetch_factor=4` because it excluded first-batch worker spawn latency (~2–3 s), even though full-epoch wall time was orders of magnitude worse than `num_workers=0`.
4. **Undocumented `OptimizationResult` attribute paths**:
   - `OptimizationResult` stores the initial config at `result.settings.initial_config` (not `result.initial_config`), and `result.validation` exposes `statistical_p_value` (not `sign_test_p_value`). Neither was listed in a concise README result-object reference.
5. **Stale version text in `DatasetError`**:
   - Rejecting `IterableDataset` still reports `"not supported in v0.4.0"` in `apdo==1.0.0`. Logged as a minor `v1.0.x` hygiene defect (no package code modified during this mission).
6. **Tight upper bounds on optional integration extras**:
   - `apdo[lightning]` pins `lightning>=2.6.6,<2.7` and `apdo[transformers]` pins `transformers>=5.14,<5.15`, `accelerate>=1.16,<1.17`. Users with newer minor versions will receive `UnsupportedIntegrationError` until compatibility ranges are updated in a future release.

## 5. Documentation Usability Audit (Pre-Update README)

Evaluation of the original 691-line (`41 KB`) `README.md` against the nine external-developer comprehension criteria:

| Comprehension Goal | Pre-Audit Status | Specific Gap / Risk of Misuse |
| --- | --- | --- |
| 1. What APDO does | Clear | Accurate opening paragraph, but buried beneath a 36-bullet feature wall before installation. |
| 2. When APDO is useful | Partial | Explained implicitly; no quick decision checklist separating I/O/CPU-bound multi-epoch pipelines from fast in-memory pipelines. |
| 3. When APDO is unlikely to help | Partial | Scattered in limitations at line 620+; users may run APDO on short or compute-bound workloads expecting guaranteed speedups. |
| 4. How to install it | Partial | Lists `pip install apdo==1.0.0`, but omits the Windows CUDA PyTorch pre-install warning. |
| 5. How to optimize an existing DataLoader | Good | Clear snippet, but omits `if __name__ == "__main__":` and `selection_metric="amortized"` guidance for short runs. |
| 6. How to interpret statistical validation | Good | Validation policies (`minimum`, `positive`) and statuses are documented accurately. |
| 7. How to interpret optimization cost | Partial | Profitability section explains gross vs net savings, but `planned_epochs`, `planned_sessions`, `search_strategy`, and `cache_*` were missing from the parameter reference table. |
| 8. How to apply the recommended configuration | Good | `result.build_dataloader()` and `result.best_config` are clear; `result.settings.initial_config` was undocumented. |
| 9. How to reproduce a result | Good | `seed`, CLI flags, JSON schema, and stability commands are documented, though long and dispersed. |

### Documentation Actions Taken (Phase A4 & A5)

Without modifying any package runtime behavior in `src/apdo/`:

- Restructured `README.md` into a concise, scannable 11-section layout readable in under one minute.
- Added an explicit **"When to use APDO / When APDO is unlikely to help"** guide.
- Added the Windows CUDA PyTorch installation note and `if __name__ == "__main__":` guard to quickstart snippets.
- Added `search_strategy="adaptive"` and `selection_metric="amortized"` guidance for startup-sensitive workloads.
- Completed the parameter and `OptimizationResult` attribute references in `docs/adoption/INTEGRATION_GUIDE.md`.
