# Contributing to APDO

APDO is a small, measurement-focused project. Changes should preserve the
existing statistical gates, safety fallbacks, and supported-scope boundaries.

## Development setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

On Linux or macOS, use `source .venv/bin/activate`.

## What to run before opening a pull request

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

If you changed distributed behavior, also run:

```bash
python -m pytest -q tests/test_distributed.py tests/test_distributed_multiprocess.py
python benchmarks/qualify_distributed.py --world-size 2 --initial-workers 0 --max-workers 2 --max-batches 32 --dataset-size 512 --item-work-ms 30 --warmup-runs 1 --repetitions 2 --rounds 2 --validation-rounds 10 --comparability-policy strict --fingerprint --output benchmarks/results/contributor-distributed.json
```

## Design expectations

- Do not weaken the eight-pair minimum, the exact paired sign test, the
  bootstrap condition, or the strict comparability requirement.
- Do not make distributed validation confirm a candidate without verified
  comparability.
- Do not manage the caller's process group, device placement, or DDP state.
- Keep new report fields additive within JSON schema `5` unless a schema bump is
  explicitly planned.
- Keep documentation and claims scoped to what was measured.

## Reporting issues

Include the APDO version, Python and PyTorch versions, operating system, the
command or API call, and the relevant JSON report fields. Remove dataset paths,
tokens, and other sensitive values before posting.
