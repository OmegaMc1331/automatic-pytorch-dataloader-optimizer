# APDO v0.6.0 Qualification Commands

Run from the repository root on Windows PowerShell 5.1 after installing the development and integration dependencies.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

python -m pip install -e ".[dev,integrations]"

python -m ruff check src tests benchmarks examples
python -m ruff format --check src tests benchmarks examples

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

The final full suite was run with the thread caps above. It took 840.59 seconds and reported:

```text
215 passed, 1 skipped
```

The skip was:

```text
tests/test_optimizer.py:188: no CUDA-only path to exercise
```

Build and metadata checks:

```powershell
python -m build
python -m twine check dist/*
```

Version and import checks:

```powershell
python -c "import apdo; print(apdo.__version__)"
python -c "from apdo.integrations import INTEGRATION_PROTOCOL_VERSION; print(INTEGRATION_PROTOCOL_VERSION)"
apdo --version
python -m apdo --help
```

Expected version values are `0.6.0` and integration protocol `1`.

The integration runner defaults were not used for the final evidence because a larger-worker CUDA run hung during persistent-worker warmup on Windows. The final scoped run uses one worker and completes on both devices.

Generated benchmark data and result directories are ignored by git. This bundle preserves the summaries, reports, logs, and checksums used in the release documentation.
