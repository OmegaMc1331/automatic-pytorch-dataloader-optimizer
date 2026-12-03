# APDO v0.6.1 Qualification Commands

Run from the repository root on Windows PowerShell 5.1 after installing the development and integration dependencies.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"

python -m pip install -e ".[dev,integrations]"

python -m ruff check src tests benchmarks examples
python -m ruff format --check src tests benchmarks examples

python -m pytest -q -m "not cuda"

python benchmarks/qualify_integrations.py `
  --profile full `
  --framework all `
  --device cpu `
  --seed 42 `
  --output-directory benchmarks/results/integrations-v0.6.1-cpu

python benchmarks/qualify_integrations.py `
  --profile full `
  --framework all `
  --device cuda `
  --rounds 2 `
  --max-workers 1 `
  --seed 42 `
  --output-directory benchmarks/results/integrations-v0.6.1-cuda

python benchmarks/qualify_integrations.py `
  --profile smoke `
  --framework all `
  --device cpu `
  --rounds 2 `
  --validation-rounds 4 `
  --max-workers 1 `
  --max-batches 4 `
  --epochs 1 `
  --limit-batches 1 `
  --output-directory benchmarks/results/ci-integrations
```

The final full suite was run with the thread caps above. It took 498.50 seconds and reported:

```text
228 passed, 1 skipped, 1 deselected
```

The skip was:

```text
tests/test_optimizer.py:188: no CUDA-only path to exercise
```

Build and metadata checks:

```powershell
python -m build --outdir dist-v0.6.1
python -m twine check dist-v0.6.1/*
```

Version and import checks:

```powershell
python -c "import apdo; print(apdo.__version__)"
python -c "from apdo.integrations import INTEGRATION_PROTOCOL_VERSION; print(INTEGRATION_PROTOCOL_VERSION)"
apdo --version
python -m apdo --help
```

Expected version values are `0.6.1` and integration protocol `2`.

The CUDA qualification used `--rounds 2 --max-workers 1` because a larger repeated-worker search hung during worker startup on Windows. Controlled and column-removal scenarios also restrict search workers to one. The CPU qualification retains the full worker search.

Generated benchmark data and result directories are ignored by git. This bundle preserves the summaries, reports, logs, and checksums used in the release documentation.
