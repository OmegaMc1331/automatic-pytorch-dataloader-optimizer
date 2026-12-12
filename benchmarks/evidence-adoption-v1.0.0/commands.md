# Reproduction Commands — APDO v1.0.0 Adoption & External Qualification Evidence

All evidence in `benchmarks/evidence-adoption-v1.0.0/` was generated using the published immutable PyPI release `apdo==1.0.0` (`apdo-1.0.0-py3-none-any.whl`, SHA256 `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7`).

## 1. Phase A1 — Isolated First-Time Developer Experience Audit

Run outside the repository in a clean Python 3.12 virtual environment:

```powershell
mkdir D:\apdo-adoption-work\ftux_audit
cd D:\apdo-adoption-work\ftux_audit
python -m venv venv
.\venv\Scripts\python.exe -m pip install apdo==1.0.0
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\apdo.exe --version
.\venv\Scripts\apdo.exe cache list
.\venv\Scripts\python.exe run_ftux_audit.py
```

Archived evidence: `developer-experience/ftux_audit_results.json`, `quickstart_literal_default.{json,html}`, `cli_report.{json,html}`.

## 2. Phase A2 & A3 — External ML Project Qualification & Economic Benchmarks

Environment setup (external virtual environment with PyPI `apdo==1.0.0` and CUDA PyTorch `2.14.0+cu130` on Python `3.14.5`):

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
```

### Project A — Computer Vision (`kuangliu/pytorch-cifar`, commit `49b7aa97b0c12fe0d4054e670403a16b6b834ddd`, MIT)

```powershell
# APDO campaigns (adaptive_amortized, adaptive_sustained, grid_amortized)
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\eval_project_a_cv.py `
  --epochs 3 --pairs 3 --max-workers 2 --apdo-max-batches 64 --time-budget-s 120

# Fresh-process independent paired 3-epoch ResNet18 CUDA runs (avoids Windows error 1455 pagefile accumulation)
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\eval_project_a_cv.py `
  --epochs 3 --pairs 3 --max-workers 2 --apdo-max-batches 64 --time-budget-s 120 --reuse-apdo
```

### Project B — Natural Language Processing (`huggingface/accelerate`, commit `bcc1fe6c8a53945effd3987caf6ee2069148ae84`, Apache-2.0)

```powershell
$env:HF_HOME = "D:\apdo-adoption-work\hf_cache"
$env:HF_DATASETS_CACHE = "D:\apdo-adoption-work\hf_cache\datasets"
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\eval_project_b_nlp.py `
  --epochs 2 --pairs 3 --max-workers 2 --apdo-max-batches 64 --time-budget-s 120
```

### Project C — Time-Series Deep Learning (`thuml/Time-Series-Library`, commit `4e938a1767106324dd753b2a44832bf870a0252e`, MIT)

```powershell
# Budgeted campaigns (120 s)
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\eval_project_c_timeseries.py `
  --baseline-workers 2 --max-workers 2 --epochs 3 --pairs 3 --apdo-max-batches 64 --time-budget-s 120

# Unbudgeted adaptive_amortized + 3 independent alternating paired 3-epoch DLinear CUDA runs
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\eval_project_c_timeseries.py `
  --baseline-workers 2 --max-workers 2 --epochs 3 --pairs 3 --apdo-max-batches 64 --reuse-budgeted-apdo
```

### Optional Project D — PyTorch Lightning (`Lightning-AI/pytorch-lightning`, commit `7333bd6b4c22de226223b27f5ed918e7e7833f69`, Apache-2.0)

```powershell
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\eval_project_d_lightning.py `
  --epochs 2 --pairs 3 --max-workers 2 --apdo-max-batches 64
```

## 3. Phase A5 — Repository Example Validation

```powershell
& $EXT_VENV\Scripts\python.exe benchmarks\evidence-adoption-v1.0.0\scripts\validate_examples.py
```

## 4. Phase A7 — Adoption Baseline Snapshot

```powershell
python scripts/adoption_tracker.py --include-traffic `
  --output benchmarks/evidence-adoption-v1.0.0/adoption_baseline.json
```
