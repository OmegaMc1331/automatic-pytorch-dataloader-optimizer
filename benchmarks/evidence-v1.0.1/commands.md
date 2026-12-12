# APDO v1.0.1 Qualification Reproduction Commands

All commands below were executed on the release qualification host (`Windows 11`, Python `3.14.5`, PyTorch `2.14.0+cu130`) with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, and cross-verified across Ubuntu Python `3.10`–`3.14`, Windows Python `3.12`, Lightning, Transformers, and Gloo distributed CI jobs.

## 1. Lint and Format Checks

```bash
python -m ruff check .
python -m ruff format --check .
```

## 2. Full Regression Suite and CUDA Smoke Test

```bash
python -m pytest -m "not cuda" -ra
python -m pytest -v -m "cuda"
python benchmarks/verify_evidence.py --release v1.0.0
```

Targeted `v1.0.1` regression tests:

```bash
python -m pytest -v \
  tests/test_distributed_contract.py \
  tests/test_distributed_multiprocess.py \
  tests/test_distributed_failures.py \
  tests/test_spawn_diagnostics.py \
  tests/test_api_snapshot.py
```

## 3. Before-and-After Comparison Against Published PyPI `apdo==1.0.0`

Download the immutable `apdo==1.0.0` wheel without modifying it:

```bash
python -m pip download --no-deps --only-binary=:all: --dest <WORK_DIR>/v100_pkg apdo==1.0.0
```

- Public API diff (`v1.0.0` PyPI wheel vs candidate `v1.0.1`): archived in `api-compatibility/v1.0.0_vs_v1.0.1_api_diff.json`.
- Spawned `_code_digest`, `multiprocessing_context`, and NumPy-free `generator_contract` before/after: archived in `contract-hashing/before_after.json`.
- Two-rank Gloo DDP nested-factory positive (`v1.0.0` fail -> `v1.0.1` pass) and negative (`v1.0.1` coordinated rejection): archived in `distributed-regression/before_after_gloo.json`.
- Windows `spawn` local closure `collate_fn` diagnostics before/after, `DynamicPadCollator` success, and `IterableDataset` message fix: archived in `spawn-diagnostics/before_after_spawn.json`.

## 4. Executable Example Checks (`v1.0.1`)

```bash
python examples/ddp_training_quickstart.py
python examples/ddp_training_nested_factory.py
python examples/quickstart.py
python examples/transformers_example.py
```

## 5. Resolved Dependency Security Audit

```bash
python -m pip_audit . --progress-spinner off -f json \
  -o benchmarks/evidence-v1.0.1/dependency-audit/pip-audit-project.json
```

## 6. Clean Distribution Build and Isolated Verification

Build once from a clean checkout of the exact release commit:

```bash
python -m build --outdir dist-v1.0.1
python -m twine check dist-v1.0.1/*
```

Remote isolated Linux verification of the immutable GitHub release assets (`wheel`, `sdist`, `lightning`, `transformers`, `integrations`) via `.github/workflows/publish.yml`:

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=verify \
  -f release_tag=v1.0.1 \
  -f confirmation=VERIFY
```
