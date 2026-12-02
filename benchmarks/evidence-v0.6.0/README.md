# APDO v0.6.0 Evidence Bundle

This directory contains the machine-readable evidence used by `docs/V0.6.0_BENCHMARK_REPORT.md`. It is an integration and correctness qualification bundle, not a performance guarantee.

## Environment

| Component | Value |
| --- | --- |
| APDO | 0.6.0 |
| Protocol | 6.0 |
| JSON schema | 5 |
| Integration protocol | 1 |
| OS | Windows 11, 64-bit |
| Python | 3.14.5 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| CPU | 16 logical processors |
| RAM | 15.7 GiB |
| Seed | 42 |
| Thread caps | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| Lightning | 2.6.6 |
| Transformers | 5.14.1 |
| Accelerate | 1.16.0 |

The runs were performed on one Windows laptop under intermittent pagefile and virtual-memory pressure. Worker-startup failures and hangs are retained in the record, not converted into successful measurements.

## Contents

- `test-summary.txt`: final full pytest run, including the skip and exit code.
- `ruff-check.txt`: `ruff check` result and exit code.
- `ruff-format.txt`: `ruff format --check` result and exit code.
- `qualification-cpu/summary-cpu.json`: CPU Lightning and Transformers qualification summary.
- `qualification-cpu/lightning-cpu.json`, `lightning-cpu.html`: full CPU Lightning report.
- `qualification-cpu/transformers-cpu.json`, `transformers-cpu.html`: full CPU Transformers report.
- `qualification-cuda/summary-cuda.json`: CUDA Lightning and Transformers qualification summary.
- `qualification-cuda/lightning-cuda.json`, `lightning-cuda.html`: full CUDA Lightning report.
- `qualification-cuda/transformers-cuda.json`, `transformers-cuda.html`: full CUDA Transformers report.
- `baseline-audit.md`: source-level baseline audit for v0.6.0.
- `benchmark-report.md`: benchmark and qualification report.
- `commands.md`: exact qualification and verification commands.
- `build-metadata.txt`: built distribution names and checksums.
- `install-smoke.txt`: clean wheel installation and version checks.
- `manifest.json`: file metadata and SHA-256 checksums.
- `SHA256SUMS.txt`: checksum list for the bundle files.

## Results

The final full suite passed with 215 tests and one skip in 840.59 seconds. The skip was `tests/test_optimizer.py:188`, because no CUDA-only path was available to exercise. Ruff lint and format checks passed for 60 files.

CPU and CUDA qualification both passed for Lightning 2.6.6 and Transformers 5.14.1. The controlled in-memory workload recommended `num_workers=0, pin_memory=False`, which was already the original setting. The recommended application was therefore a no-op. Both frameworks executed two real training steps with the returned configuration:

- Lightning: `Trainer.fit`, 2 steps, finished.
- Transformers CPU: `Trainer.train`, 2 steps, loss 3.0261.
- Transformers CUDA: `Trainer.train`, 2 steps, loss 3.0208.

## Anonymization

The bundle contains aggregate benchmark metrics, environment details, commands, and checksums. It does not contain usernames, home-directory paths, credentials, raw datasets, model weights, or generated benchmark data.

## Interpretation limits

- The integration qualification uses a tiny in-memory workload and two training steps.
- The recommendation was unchanged, so the measured application path was a no-op.
- The adapters measure DataLoader behavior only. They do not measure framework training throughput.
- The qualification does not establish a speedup.
- The adapters support one process and one device only.
- Distributed, streaming, custom-sampler, and non-isolatable loaders are rejected.
- A higher-worker CUDA qualification run hung during persistent-worker warmup on Windows; the final scoped run used one worker and completed.
- Economic changes are covered by deterministic regression tests, not customer workload measurements.
- The evidence is specific to the recorded hardware, PyTorch build, workload, memory pressure, and commands.

## Reproduction

Run the commands in `commands.md` from the repository root after installing development and integration dependencies. Generated result directories are ignored by git; this bundle preserves the summaries and qualification reports used in the release report.
