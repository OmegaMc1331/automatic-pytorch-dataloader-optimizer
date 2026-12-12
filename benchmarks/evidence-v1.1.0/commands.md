# APDO v1.1.0 Reproduction Commands

All commands below were executed on Windows 11 (Intel Core i5-12500H, 16 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU, Python 3.14.5, PyTorch 2.14.0+cu130) with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.

## 1. Lint, Format, and Unit/Regression Tests

```powershell
python -m ruff check .
python -m ruff format --check .
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
python -m pytest -m "not cuda"
python -m pytest -m cuda
```

## 2. Controlled Benchmarks, Diagnostics, Budget, Lifecycle, Persistent Workers & 20-Run Stress

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
python benchmarks/run_v110_controlled_qual.py
python benchmarks/run_v110_controlled_qual.py --only-nw0-efficient
```

## 3. External Open-Source ML Project Qualification

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python benchmarks/run_v110_external_qual.py --project c --epochs 15 --pairs 3
python benchmarks/run_v110_external_qual.py --project b
python benchmarks/run_v110_external_qual.py --project a
python benchmarks/run_v110_external_qual.py --project d
```

## 4. Evidence Recalculation & Verification

```powershell
python benchmarks/verify_evidence.py --release v1.1.0 --evidence-directory benchmarks/evidence-v1.1.0
python benchmarks/verify_evidence.py --release v1.0.0 --evidence-directory benchmarks/evidence-v1.0.0
```

## 5. Dependency Audit, Example Smoke & PyPI Simple API Verifier

```powershell
python -m pip_audit . --progress-spinner off -f json -o benchmarks/evidence-v1.1.0/compatibility/pip-audit-project.json
python examples/efficient_profitable.py
python benchmarks/wait_pypi_simple.py --index-url https://pypi.org --manifest packaging/pypi-v1.0.1.json --timeout-s 30 --interval-s 2
```
