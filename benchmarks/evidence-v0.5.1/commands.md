# Qualification Commands

Run from the repository root on Windows PowerShell after installing `.[dev]`. Every qualification process used:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

## Controlled grid and adaptive comparison

The grid run was executed first, followed by the adaptive run. They were not randomized or alternated.

```powershell
foreach ($workload in "in-memory", "disk-backed", "startup-bound") {
  python benchmarks/run_workloads.py `
    --workload $workload `
    --device cpu `
    --rounds 2 `
    --validation-rounds 10 `
    --max-workers 2 `
    --max-batches 128 `
    --loader-epochs 2 `
    --planned-epochs 6 `
    --planned-sessions 2 `
    --search-strategy grid `
    --cache-policy off `
    --seed 42 `
    --output-directory benchmarks/results-v0.5.1-grid-full
}

foreach ($workload in "in-memory", "disk-backed", "startup-bound") {
  python benchmarks/run_workloads.py `
    --workload $workload `
    --device cpu `
    --rounds 2 `
    --validation-rounds 10 `
    --max-workers 2 `
    --max-batches 128 `
    --loader-epochs 2 `
    --planned-epochs 6 `
    --planned-sessions 2 `
    --search-strategy adaptive `
    --cache-policy off `
    --seed 42 `
    --output-directory benchmarks/results-v0.5.1-adaptive-full
}
```

## Economic and lifecycle verification

```powershell
python benchmarks/verify_economics.py `
  --report benchmarks/results-v0.5.1-grid-full/in-memory.json `
  --workload in-memory `
  --epochs 6 `
  --sessions 2 `
  --repetitions 3 `
  --output benchmarks/evidence-v0.5.1/economics-grid-in-memory.json

python benchmarks/verify_economics.py `
  --report benchmarks/results-v0.5.1-grid-full/disk-backed.json `
  --workload disk-backed `
  --epochs 6 `
  --sessions 2 `
  --repetitions 3 `
  --output benchmarks/evidence-v0.5.1/economics-grid-disk-backed.json

python benchmarks/verify_lifecycle.py `
  --workload in-memory `
  --epochs 6 `
  --repetitions 3 `
  --output benchmarks/evidence-v0.5.1/lifecycle-in-memory.json
```

## Cache branches

The cold run must start from an empty qualification cache. The startup-bound command uses a different explicit key.

```powershell
Remove-Item -Recurse -Force benchmarks\.cache-v0.5.1-qual -ErrorAction SilentlyContinue

python benchmarks/run_workloads.py `
  --workload in-memory `
  --rounds 2 --validation-rounds 10 --max-workers 2 --max-batches 128 `
  --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy hint `
  --cache-key qual-v051-in-memory `
  --recommendation-cache-directory benchmarks\.cache-v0.5.1-qual `
  --seed 42 --output-directory benchmarks/results-v0.5.1-cache-cold

python benchmarks/run_workloads.py `
  --workload startup-bound `
  --rounds 2 --validation-rounds 10 --max-workers 2 --max-batches 128 `
  --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy hint `
  --cache-key qual-v051-startup `
  --recommendation-cache-directory benchmarks\.cache-v0.5.1-qual `
  --seed 42 --output-directory benchmarks/results-v0.5.1-cache-cold

python benchmarks/run_workloads.py `
  --workload in-memory `
  --rounds 2 --validation-rounds 10 --max-workers 2 --max-batches 128 `
  --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy hint `
  --cache-key qual-v051-in-memory `
  --recommendation-cache-directory benchmarks\.cache-v0.5.1-qual `
  --seed 42 --output-directory benchmarks/results-v0.5.1-cache-hint

python benchmarks/run_workloads.py `
  --workload in-memory `
  --rounds 2 --validation-rounds 10 --max-workers 2 --max-batches 128 `
  --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy revalidate `
  --cache-key qual-v051-in-memory `
  --recommendation-cache-directory benchmarks\.cache-v0.5.1-qual `
  --seed 42 --output-directory benchmarks/results-v0.5.1-cache-revalidate
```

The incompatible and unreadable branches used a 25-second cooperative budget and a smaller batch cap so that the rejection path could be exercised quickly.

```powershell
python benchmarks/run_workloads.py `
  --workload in-memory `
  --rounds 2 --validation-rounds 10 --max-workers 1 --max-batches 32 `
  --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy hint `
  --cache-key qual-v051-in-memory `
  --recommendation-cache-directory benchmarks\.cache-v0.5.1-incompatible `
  --time-budget-s 25 --seed 42 `
  --output-directory benchmarks/results-v0.5.1-cache-incompatible

python benchmarks/run_workloads.py `
  --workload in-memory `
  --rounds 2 --validation-rounds 10 --max-workers 1 --max-batches 32 `
  --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy hint `
  --cache-key qual-v051-in-memory `
  --recommendation-cache-directory benchmarks\.cache-v0.5.1-failed `
  --time-budget-s 25 --seed 42 `
  --output-directory benchmarks/results-v0.5.1-cache-failed
```

## Budget branches

```powershell
foreach ($budget in 15, 60, 120) {
  python benchmarks/run_workloads.py `
    --workload startup-bound `
    --device cpu `
    --rounds 2 --validation-rounds 10 --max-workers 2 --max-batches 128 `
    --loader-epochs 2 --planned-epochs 6 --planned-sessions 2 `
    --search-strategy adaptive --cache-policy off `
    --time-budget-s $budget --seed 42 `
    --output-directory "benchmarks/results-v0.5.1-budget-$budget"
}
```

The unlimited reference is the startup-bound entry in `benchmarks/results-v0.5.1-adaptive-full/`.

## CUDA training

```powershell
python benchmarks/run_workloads.py `
  --workload training `
  --device cuda `
  --rounds 2 --validation-rounds 10 --max-workers 1 --max-batches 20 `
  --epochs 2 --training-rounds 2 `
  --planned-epochs 6 --planned-sessions 2 `
  --search-strategy adaptive --cache-policy off --seed 42 `
  --output-directory benchmarks/results-v0.5.1-cuda-training
```

## Stability

```powershell
python -m apdo stability `
  --dataset benchmarks.workloads:StartupBoundDataset `
  --batch-size 32 --epochs 2 --rounds 2 --validation-rounds 10 `
  --max-workers 1 --max-batches 10 `
  --search-strategy adaptive `
  --planned-epochs 6 --planned-sessions 2 `
  --cache-policy off `
  --runs 5 --base-seed 42 `
  --json benchmarks/evidence-v0.5.1/stability-startup-bound.json `
  --html benchmarks/evidence-v0.5.1/stability-startup-bound.html
```
