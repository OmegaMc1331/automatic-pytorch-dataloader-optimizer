# APDO v1.1.1 Evidence Reproduction Commands

All commands were executed with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`.

## 1. Controlled Lifecycle, Representativeness, Economics, Budget & 20-Run Stress

```bash
python benchmarks/run_v111_controlled_qual.py
```

## 2. External ML Project Qualifications

```bash
python benchmarks/run_v111_external_qual.py --project c --work-dir <work_dir>
python benchmarks/run_v111_external_qual.py --project a --work-dir <work_dir>
python benchmarks/run_v111_external_qual.py --project b --work-dir <work_dir>
python benchmarks/run_v111_external_qual.py --project d --work-dir <work_dir>
```

## 3. Evidence Recalculation, Regression Suite & Security Audit

```bash
python benchmarks/verify_evidence.py --release v1.1.1 --evidence-directory benchmarks/evidence-v1.1.1
python benchmarks/verify_evidence.py --release v1.1.0 --evidence-directory benchmarks/evidence-v1.1.0
python benchmarks/verify_evidence.py --release v1.0.0 --evidence-directory benchmarks/evidence-v1.0.0
python -m pip_audit . --format json --output benchmarks/evidence-v1.1.1/compatibility/pip-audit-project.json
python -m ruff check .
python -m ruff format --check .
python -m pytest -m "not cuda"
python -m pytest -m cuda
```
