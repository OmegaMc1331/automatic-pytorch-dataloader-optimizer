# APDO v1.2.0 — Reproducible Qualification Commands

## Executed (Gloo CPU, Unit, Safety, Stress & Audits)

```bash
# Distributed unit, protocol, failure, API snapshot, and v1.1.x regression tests
python -m pytest -q tests/test_v120_distributed.py tests/test_distributed.py tests/test_distributed_contract.py tests/test_distributed_failures.py tests/test_distributed_multiprocess.py tests/test_api_snapshot.py tests/test_v111_reliability.py tests/test_v110_efficiency.py

# Two-rank Gloo strategy comparison, profitable, rank-imbalance, stochastic DDP, and 20-run stress
python benchmarks/run_v120_gloo_qual.py

# Evidence verification across all release bundles
python benchmarks/verify_evidence.py --evidence-directory benchmarks/evidence-v1.2.0 --release v1.2.0
python benchmarks/verify_evidence.py --evidence-directory benchmarks/evidence-v1.1.1 --release v1.1.1

# Dependency security audit
python -m pip_audit . -f json -o benchmarks/evidence-v1.2.0/compatibility/pip-audit-project.json
```

## Pending Hardware (Linux Host with >= 2 Distinct Physical NVIDIA GPUs & NCCL)

```bash
# Hardware & physical GPU UUID check
nvidia-smi -L

# Real two-GPU NCCL pytest suite (no mocks)
pytest -v -m cuda tests/test_distributed_nccl.py

# Full v1.2.0 multi-GPU NCCL qualification + DDP + rank-imbalance + 20-run stress
torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  benchmarks/qualify_nccl_v120.py \
  --backend nccl \
  --output-dir benchmarks/evidence-v1.2.0 \
  --max-workers 2 \
  --max-total-workers 4 \
  --validation-rounds 10 \
  --stress-runs 20

# Updated quickstart examples on NCCL
torchrun --standalone --nnodes=1 --nproc-per-node=2 examples/distributed_quickstart.py
torchrun --standalone --nnodes=1 --nproc-per-node=2 examples/ddp_training_quickstart.py
```
