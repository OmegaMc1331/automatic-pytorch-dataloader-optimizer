# APDO v1.2.0 Evidence Reproduction Commands

All commands were executed with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`.

## 1. Controlled Diagnostics, Latency, Lifecycle, Instrumentation, Overhead & 20-Run Stress

```bash
python benchmarks/run_v120_profiler_qual.py
```

## 2. External ML Project Qualifications (Projects C, B, A, D)

```bash
python benchmarks/run_v120_external_qual.py --project c
python benchmarks/run_v120_external_qual.py --project b
python benchmarks/run_v120_external_qual.py --project a
python benchmarks/run_v120_external_qual.py --project d
```

## 3. Evidence Recalculation, Regression Suite, Examples & Security Audit

```bash
python benchmarks/verify_evidence.py --release v1.2.0 --evidence-directory benchmarks/evidence-v1.2.0
python benchmarks/verify_evidence.py --release v1.1.1 --evidence-directory benchmarks/evidence-v1.1.1
python benchmarks/verify_evidence.py --release v1.1.0 --evidence-directory benchmarks/evidence-v1.1.0
python benchmarks/verify_evidence.py --release v1.0.0 --evidence-directory benchmarks/evidence-v1.0.0
python -m pip_audit . --format json --output benchmarks/evidence-v1.2.0/compatibility/pip-audit-project.json
python -m ruff check src tests examples benchmarks/verify_evidence.py
python -m pytest -q
python examples/profile_quickstart.py
python examples/profile_training.py
python examples/profile_transforms.py
python examples/profile_persistent_workers.py
python examples/profile_before_after.py
```
