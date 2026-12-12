# APDO v1.0.0 Practical Integration Guide

This guide explains how to integrate `apdo==1.0.0` into an existing PyTorch, PyTorch Lightning, or Hugging Face Transformers pipeline with minimal changes and without altering training semantics.

## 1. Installation

### CPU-only environments

```bash
python -m pip install apdo==1.0.0
```

### CUDA environments (especially on Windows)

Install a CUDA-enabled PyTorch build first, then install `apdo==1.0.0`:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install apdo==1.0.0
```

> Running `pip install apdo==1.0.0` in an empty Windows virtual environment pulls PyPI's CPU-only `torch` wheel (`torch.cuda.is_available() == False`). Verify CUDA availability before running GPU optimizations.

### Optional framework extras

```bash
python -m pip install "apdo[lightning]==1.0.0"
python -m pip install "apdo[transformers]==1.0.0"
python -m pip install "apdo[integrations]==1.0.0"
```

## 2. Quick Decision Checklist

Run APDO when:

- Your dataset performs non-trivial CPU decoding, disk I/O, augmentation, or collation.
- You plan to train for multiple epochs or repeated sessions so optimization cost can be amortized.
- You want statistically validated evidence before changing `num_workers`, `pin_memory`, `prefetch_factor`, or `persistent_workers`.

Skip APDO (or set a tight `time_budget_s` and `search_strategy="adaptive"`) when:

- Your entire training run lasts only a few seconds (optimization cost will exceed any possible savings).
- Your dataset is already preloaded in RAM with trivial per-sample transforms (usually `num_workers=0` is fastest).
- Your workload is strictly GPU compute-bound and data wait time is already negligible.
- You use an `IterableDataset`, a custom `DataLoader` subclass, or multi-node / NCCL distributed training (out of scope in v1.0.0).

## 3. Integrating Into an Existing PyTorch DataLoader

Minimal integration requires three lines and leaves your dataset, batch size, sampler, `collate_fn`, `drop_last`, model, optimizer, and learning-rate schedule untouched:

```python
from apdo import optimize

if __name__ == "__main__":
    # Existing DataLoader in your training script
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True, num_workers=2)

    result = optimize(
        dataloader=train_loader,
        device="auto",
        search_strategy="adaptive",
        selection_metric="amortized",
        planned_epochs=50,
        rounds=2,
        validation_rounds=10,
        max_workers=4,
    )
    print(result.summary())
    train_loader = result.build_dataloader()
```

### Key `OptimizationResult` Attributes

| Attribute / Method | Meaning |
| --- | --- |
| `result.best_config` | Final safe recommendation (`LoaderConfig`); equals initial config unless validation is `confirmed`. |
| `result.settings.initial_config` (or `result.initial_config` in v1.1.0+) | The baseline `LoaderConfig` inspected from your original loader. |
| `result.validated_config` (v1.1.0+) | Statistically confirmed candidate (`LoaderConfig`) or `None` when not confirmed. |
| `result.economically_preferred_config` (v1.1.0+) | Candidate preferred under `recommendation_policy="profitable"` (`LoaderConfig`) or `None`. |
| `result.adoption_decision` (v1.1.0+) | Explicit outcome (`adopted`, `retained_baseline`, `retained_unprofitable`, `retained_insufficient_economic_evidence`, `early_stopped`). |
| `result.search_candidate_config` | Best candidate proposed by search before independent validation. |
| `result.validation.status` | One of `confirmed`, `inconclusive`, `regression`, `not_needed`, `not_possible`. |
| `result.validation.valid_pairs` | Valid paired validation rounds completed (at least `8` required for `confirmed`). |
| `result.validation.statistical_p_value` | Exact one-sided paired sign-test p-value (requires `< 0.05`). |
| `result.duration_s` | Wall-clock optimization cost in seconds. |
| `result.profitability` | `ProfitabilityEstimate` (populated when `planned_epochs` is set; call `result.estimate_profitability(planned_epochs=..., planned_sessions=...)` for other horizons). |
| `result.build_dataloader()` | Builds a standard `DataLoader` using `result.best_config` while preserving all non-tuned loader arguments. |
| `result.to_json(path)` / `result.to_html(path)` | Writes schema-v5 JSON or self-contained HTML report. |

## 4. Choosing `selection_metric`: `sustained` vs `amortized`

- `selection_metric="sustained"` (default) measures steady-state throughput **excluding first-batch acquisition (worker startup) and worker shutdown**. On short epochs or `spawn`-based platforms (Windows/macOS), `sustained` can confirm multi-worker configurations that make full-epoch wall time slower.
- `selection_metric="amortized"` divides total samples by the **complete trial wall time** (loader construction, worker startup, iteration, worker shutdown, and cleanup). Prefer `selection_metric="amortized"` for startup-sensitive workloads, Windows/macOS runs, and short-to-medium epoch counts.

> **Capped-benchmark representativeness warning (`max_batches` with `amortized`):** When running `mode="loader"` with `selection_metric="amortized"` and a small `max_batches` cap relative to your real epoch length (for example, `max_batches=64` on CIFAR-10 ResNet18, where a full epoch has `391` batches), one-time worker startup costs are spread across only a small fraction of an epoch and GPU compute overlap is not observed. In our external ResNet18 qualification, that capped loader-only configuration confirmed `num_workers=0`, which regressed full-epoch GPU training (`95–96%` GPU utilization dropped to `57–72%`). For GPU-overlapped pipelines with CPU transforms, prefer `max_batches=None` (full epoch) or `mode="training"` so startup amortization and compute overlap reflect actual training.

## 5. End-to-End Training Mode

Loader-only mode does not measure your model's forward/backward pass. When you want to rank candidates by actual training throughput, pass `mode="training"` and a zero-argument `training_step_factory`:

```python
def create_training_step():
    model = MyModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    def step(batch):
        x, y = batch
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    return step


result = optimize(
    dataloader=train_loader,
    device=device,
    mode="training",
    epochs=2,
    training_step_factory=create_training_step,
    search_strategy="adaptive",
    selection_metric="amortized",
    max_workers=4,
    planned_epochs=50,
)
```

Each trial invokes `training_step_factory()` once so weights and optimizer state never leak across candidates.

## 6. Windows and macOS (`spawn`) Integration Checklist

1. **Protect entry points**: Always guard script execution with `if __name__ == "__main__":`. Without it, any candidate with `num_workers > 0` fails to bootstrap child workers on Windows/macOS.
2. **Use top-level picklable datasets and `collate_fn`**: Local closures (such as `def collate_fn(examples): ...` defined inside a helper function) and `lambda` collators cannot be pickled across `spawn` workers. Hoist them to a module-level function or callable class.
3. **Cap BLAS/OpenMP threads per worker**: Setting `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` prevents CPU thread oversubscription when `num_workers > 0`.
4. **Watch pagefile / virtual memory on Windows CUDA**: Spawning many workers (`num_workers >= 4`) alongside CUDA contexts can exhaust Windows pagefile limits. Start with `max_workers=2` or `max_workers=4` and use `search_strategy="adaptive"`.

## 7. Optional Framework Integrations

### PyTorch Lightning (`LightningDataModule`)

```python
from apdo.integrations import optimize_datamodule

datamodule.setup("fit")
result = optimize_datamodule(
    datamodule,
    datamodule_prepared=True,  # required when setup() is defined and no Trainer is attached
    device="auto",
    search_strategy="adaptive",
    selection_metric="amortized",
    planned_epochs=50,
)
optimized_train_loader = result.build_dataloader()
```

APDO never mutates your `LightningDataModule` or calls `Trainer.fit()`. Return `result.build_dataloader()` (or apply `result.best_config.to_dataloader_kwargs()`) inside `train_dataloader()`.

### Hugging Face Transformers (`TrainingArguments`)

```python
from apdo.integrations import optimize_training_arguments

result = optimize_training_arguments(
    training_args,
    train_dataloader,
    device="auto",
    search_strategy="adaptive",
    selection_metric="amortized",
    planned_epochs=10,
)
updated_training_args = result.build_training_arguments()
```

Only supported `dataloader_*` fields are updated on a fresh `TrainingArguments` copy. Model, optimizer, scheduler, precision, seed, and evaluation loaders are untouched.

### Single-Node Distributed (Gloo CPU)

Use `apdo.distributed.optimize_distributed(loader, device="cpu", ...)` inside a caller-owned single-node `torch.distributed` Gloo process group with a standard `DistributedSampler`. Multi-node groups, subgroups, FSDP, DeepSpeed, and NCCL/multi-GPU remain unqualified or out of scope in v1.0.0.

## 8. Executable Repository Examples

All nine repository examples were executed against the published PyPI `apdo==1.0.0` package (`Windows 11`, Python `3.14.5`, PyTorch `2.14.0+cu130`, RTX 4060 Laptop GPU, `lightning 2.6.6`, `transformers 5.14.1`):

| Example | Category | What It Demonstrates | Validation Status (`apdo==1.0.0`) |
| --- | --- | --- | --- |
| [`examples/quickstart.py`](../../examples/quickstart.py) | CPU | Dataset input, adaptive search, profitability, JSON/HTML export | **Pass** (`111.45 s`) |
| [`examples/existing_dataloader.py`](../../examples/existing_dataloader.py) | CPU / CUDA (`auto`) | Optimizing an existing `DataLoader` while preserving `shuffle`/`drop_last` | **Pass** (`82.04 s`) |
| [`examples/computer_vision.py`](../../examples/computer_vision.py) | CUDA / CPU | Image transforms + ConvNet end-to-end training mode with `amortized` metric | **Pass** (`240.62 s`, CUDA) |
| [`examples/training_quickstart.py`](../../examples/training_quickstart.py) | CPU | Config-aware `dataloader_factory` + `mode="training"` | **Pass** (`131.42 s`) |
| [`examples/profitability.py`](../../examples/profitability.py) | CPU | `sustained` vs `amortized` comparison and short vs long horizon profitability | **Pass** (`197.97 s`) |
| [`examples/lightning_example.py`](../../examples/lightning_example.py) | Optional (`lightning`) | `optimize_datamodule` + `Trainer.fit` | **Pass** (`96.83 s`) |
| [`examples/transformers_example.py`](../../examples/transformers_example.py) | Optional (`transformers`) | `optimize_training_arguments` with dynamic padding | **Pass** (`75.29 s`) |
| [`examples/distributed_quickstart.py`](../../examples/distributed_quickstart.py) | Distributed (Gloo CPU) | Two-rank single-node Gloo loader optimization | **Pass** (`106.71 s`) |
| [`examples/ddp_training_quickstart.py`](../../examples/ddp_training_quickstart.py) | Distributed (Experimental) | Two-rank Gloo CPU DDP training (`allow_experimental_training=True`) using top-level callable step class | **Pass** (`64.16 s` v1.0.0; `16.32 s` v1.0.1) |
| [`examples/ddp_training_nested_factory.py`](../../examples/ddp_training_nested_factory.py) | Distributed (Experimental) | Two-rank Gloo CPU DDP training (`allow_experimental_training=True`) using top-level factory with nested `def step(batch):` | **Pass** (`17.32 s` v1.0.1) |
| [`examples/efficient_profitable.py`](../../examples/efficient_profitable.py) | CPU (v1.1.0+) | `search_strategy="efficient"`, `recommendation_policy="profitable"`, dynamic validation budget reservation, and search pruning trace | **Pass** (`26.81 s` v1.1.0, `0 s` budget overrun) |

## 9. v1.1.0 Efficient Search and Profitability-Aware Adoption

Starting in APDO `1.1.0`, two additive opt-in parameters reduce search overhead and separate statistical confirmation from economic adoption while preserving all `v1.0.x` defaults and statistical guarantees:

```python
from apdo import optimize

result = optimize(
    dataloader=train_loader,
    device="auto",
    search_strategy="efficient",  # baseline-first screening, conservative pruning, dynamic validation budget reservation
    selection_metric="amortized",
    recommendation_policy="profitable",  # adopts only when confirmed AND projected net savings > 0 over planned_epochs
    planned_epochs=15,
    time_budget_s=60.0,  # optional cooperative wall-clock budget
)
print(result.adoption_decision, result.validation.status, result.best_config)
```

- `search_strategy="efficient"` is single-node only (rejected with `ConfigurationError` in `apdo.distributed.optimize_distributed`).
- In `mode="training"`, `early_stopping=True` (enabled by default for `search_strategy="efficient"`) stops early with `early_stop["reason"] == "compute_bound_diagnostic"` when coherent training-step measurements show minimal data wait, minimal transfer overhead, and low tail stalls. Loader-only mode never classifies workloads as `compute_bound`.
- `recommendation_policy="profitable"` preserves `result.validation.status == "confirmed"` when a statistically confirmed candidate is retained as `retained_unprofitable` or `retained_insufficient_economic_evidence` (for example when `planned_epochs` is omitted).

### Non-Executed Paths

- **Multi-GPU NCCL distributed optimization**: Not executed (`NOT_TESTED`; host has one CUDA device and Windows PyTorch does not ship NCCL).
- **Multi-node distributed optimization**: Out of scope in v1.0.0.
