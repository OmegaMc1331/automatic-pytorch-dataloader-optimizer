# APDO v1.0.0 External ML Project Qualification

This report documents the selection, verification, minimal integration, and integration-friction findings for four independent open-source PyTorch projects evaluated using the published `apdo==1.0.0` PyPI package.

## 1. Installation & Provenance Boundary

All external project campaigns executed against the immutable PyPI release of APDO (`apdo==1.0.0`, `apdo-1.0.0-py3-none-any.whl`) installed via `python -m pip install --ignore-installed --no-deps apdo==1.0.0` into an external virtual environment (`D:\apdo-adoption-work\ext_cuda_venv`) inheriting the host's CUDA PyTorch `2.14.0+cu130` runtime on Python `3.14.5`.

- Verified `apdo.__version__`: `1.0.0`
- Verified `apdo.__file__`: `D:\apdo-adoption-work\ext_cuda_venv\Lib\site-packages\apdo\__init__.py`
- No local edits or monkey-patches were applied to the installed `apdo` package.
- No third-party repositories were copied into the APDO repository; reproducible integration patches and harness scripts are archived under [`benchmarks/evidence-adoption-v1.0.0/external-projects/patches/`](../../benchmarks/evidence-adoption-v1.0.0/external-projects/patches/) and [`benchmarks/evidence-adoption-v1.0.0/scripts/`](../../benchmarks/evidence-adoption-v1.0.0/scripts/).

## 2. Selected External Projects

Four independent public repositories were selected across Computer Vision, Natural Language Processing, Time-Series Deep Learning, and PyTorch Lightning, spanning diverse original baseline DataLoader settings (`num_workers=0`, `num_workers=2`, and `num_workers=10`):

| ID | Domain | Repository | Commit SHA | License | Original DataLoader Config |
| --- | --- | --- | --- | --- | --- |
| **Project A** | Computer Vision | [`kuangliu/pytorch-cifar`](https://github.com/kuangliu/pytorch-cifar) | `49b7aa97b0c12fe0d4054e670403a16b6b834ddd` | MIT | `batch_size=128, shuffle=True, num_workers=2, pin_memory=False` |
| **Project B** | Natural Language Processing | [`huggingface/accelerate`](https://github.com/huggingface/accelerate) (`examples/nlp_example.py`) | `bcc1fe6c8a53945effd3987caf6ee2069148ae84` | Apache-2.0 | `batch_size=16, shuffle=True, drop_last=True, num_workers=0, pin_memory=False` + dynamic-padding `collate_fn` |
| **Project C** | Time-Series Deep Learning | [`thuml/Time-Series-Library`](https://github.com/thuml/Time-Series-Library) (`run.py`, `DLinear`) | `4e938a1767106324dd753b2a44832bf870a0252e` | MIT | `batch_size=32, shuffle=True, drop_last=False, num_workers=10` (Windows-feasible baseline: `num_workers=2`), `pin_memory=False` |
| **Project D** *(Optional)* | PyTorch Lightning | [`Lightning-AI/pytorch-lightning`](https://github.com/Lightning-AI/pytorch-lightning) (`examples/pytorch/basics/backbone_image_classifier.py`) | `7333bd6b4c22de226223b27f5ed918e7e7833f69` | Apache-2.0 | `LightningDataModule`, `batch_size=32, num_workers=0, pin_memory=False` |

---

## 3. Project-by-Project Qualification & Minimal Integration

### Project A — Computer Vision (`kuangliu/pytorch-cifar`)

- **Repository**: `https://github.com/kuangliu/pytorch-cifar`
- **Pinned commit**: `49b7aa97b0c12fe0d4054e670403a16b6b834ddd`
- **License**: MIT
- **Original installation**: `torch`, `torchvision` (Python 3.6+).
- **Original training command**: `python main.py` (with `ResNet18` from `models/resnet.py`, CIFAR-10, `lr=0.1`, `SGD(momentum=0.9, weight_decay=5e-4)`, `CosineAnnealingLR(T_max=200)`).
- **Pipeline characteristics**: `torchvision.datasets.CIFAR10` (`50,000` RGB training images), `PIL.Image` conversion in `__getitem__`, CPU transforms (`RandomCrop(32, padding=4)`, `RandomHorizontalFlip()`, `ToTensor()`, `Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))`), `batch_size=128`, `ResNet18` CNN, real SGD training loop.
- **Minimal integration & patch**: [`project_a_pytorch_cifar.patch`](../../benchmarks/evidence-adoption-v1.0.0/external-projects/patches/project_a_pytorch_cifar.patch)
  - Preserves dataset, transforms, `batch_size=128`, `ResNet18`, `SGD`, `CosineAnnealingLR`, and `CrossEntropyLoss`.
  - Wraps top-level execution in `if __name__ == "__main__":` (required on Windows `spawn` for `num_workers > 0`) and replaces `trainloader` with `apdo.optimize(dataloader=trainloader, ...).build_dataloader()`.
- **Observed integration friction**:
  1. Upstream `main.py` executes DataLoader iteration at module top level with `num_workers=2` and no `if __name__ == "__main__":` guard, which immediately fails on Windows `spawn`.
  2. Running three consecutive multi-worker APDO campaigns (~30 minutes total) followed immediately by multi-worker training inside the **same** Windows Python process hit `RuntimeError: Couldn't open shared file mapping ... error code: <1455>` (Windows pagefile commit limit). Running independent training in a fresh Python process eliminated the error cleanly.

### Project B — Natural Language Processing (`huggingface/accelerate`, `examples/nlp_example.py`)

- **Repository**: `https://github.com/huggingface/accelerate`
- **Pinned commit**: `bcc1fe6c8a53945effd3987caf6ee2069148ae84`
- **License**: Apache-2.0
- **Original installation**: `pip install accelerate transformers datasets evaluate torch`
- **Original training command**: `python examples/nlp_example.py` (`bert-base-cased` on `nyu-mll/glue` `mrpc`, `lr=2e-5`, `batch_size=16`, `AdamW`, linear warmup scheduler).
- **Pipeline characteristics**: Tokenized variable-length sentence pairs (`3,668` MRPC training examples), dynamic padding via `tokenizer.pad(examples, padding="longest", return_tensors="pt")`, `batch_size=16`, `shuffle=True`, `drop_last=True`, `AutoModelForSequenceClassification("bert-base-cased")`.
- **Unmodified closure probe (real integration finding)**:
  - Upstream `nlp_example.py` defines `collate_fn` as a nested closure inside `get_dataloaders()`.
  - Passing the unmodified DataLoader to `apdo.optimize(..., max_workers=2)` on Windows (`spawn`) triggered `PicklingError: Can't pickle local object <function ...closure_collate_fn>` for every candidate with `num_workers > 0`. APDO caught all four multi-worker failures safely in `0.73 s`, recorded them in `failures`, and fell back to `num_workers=0, pin_memory=False`.
- **Minimal integration & patch**: [`project_b_accelerate_nlp.patch`](../../benchmarks/evidence-adoption-v1.0.0/external-projects/patches/project_b_accelerate_nlp.patch)
  - Hoists `collate_fn` to a top-level picklable `DynamicPadCollator` class that preserves identical `tokenizer.pad(..., padding="longest", return_tensors="pt")` semantics, then optimizes `train_dataloader` before `accelerator.prepare(...)`.
  - Preserves dataset, tokenization, dynamic padding, `batch_size=16`, `drop_last=True`, `bert-base-cased`, `AdamW(lr=2e-5)`, and linear warmup schedule.

### Project C — Time-Series Deep Learning (`thuml/Time-Series-Library`)

- **Repository**: `https://github.com/thuml/Time-Series-Library`
- **Pinned commit**: `4e938a1767106324dd753b2a44832bf870a0252e`
- **License**: MIT
- **Original installation**: `pip install -r requirements.txt` (core ETT forecasting requires `torch`, `numpy`, `pandas`, `scikit-learn`, `einops`, `patool`).
- **Original training command**: `python run.py --task_name long_term_forecast --is_training 1 --model_id ETTm1_96_96 --model DLinear --data ETTm1 --root_path ./data/ETT/ --data_path ETTm1.csv --features M --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7` (defaults: `--batch_size 32`, `--num_workers 10`, `--learning_rate 0.0001`).
- **Pipeline characteristics**: `Dataset_ETT_minute` over `ETTm1.csv` (`34,369` sliding windows of `seq_len=96`, `label_len=48`, `pred_len=96`, 7 channels + 4 time features, `StandardScaler`), `DLinear` model (`models/DLinear.py`), `Adam(lr=1e-4)`, `MSELoss`.
- **Observed compatibility & integration friction**:
  1. **Upstream `--num_workers 10` stalls on Windows `spawn`**: A standalone startup probe with the repository's literal `--num_workers 10` default exceeded `60 s` without yielding the first batch under Windows CUDA worker-spawn overhead. The controlled Windows-feasible baseline was therefore fixed at `--num_workers 2` (and `num_workers=10` documented explicitly as environment-limited on Windows).
  2. **Unused top-level `sktime` import**: `data_provider/data_loader.py` unconditionally imports `sktime.datasets.load_from_tsfile_to_dataframe` at module import time even for ETT CSV datasets. Guarding that optional import (3 lines) allowed ETT forecasting and worker unpickling without installing `sktime`.
  3. **Pandas 3.0 frequency alias**: `freq="t"` raises `ValueError: Invalid frequency: t` on `pandas 3.0.5`; passing `--freq min` (supported natively by `Time-Series-Library`) resolves it cleanly.
- **Minimal integration & patch**: [`project_c_time_series_library.patch`](../../benchmarks/evidence-adoption-v1.0.0/external-projects/patches/project_c_time_series_library.patch)
  - Preserves `Dataset_ETT_minute`, `StandardScaler`, `DLinear`, `batch_size=32`, `Adam`, `MSELoss`, and `seq_len=96 / pred_len=96`.

### Project D *(Optional)* — PyTorch Lightning (`Lightning-AI/pytorch-lightning`)

- **Repository**: `https://github.com/Lightning-AI/pytorch-lightning`
- **Pinned commit**: `7333bd6b4c22de226223b27f5ed918e7e7833f69`
- **License**: Apache-2.0
- **Original script**: `examples/pytorch/basics/backbone_image_classifier.py`
- **Original training command**: `python backbone_image_classifier.py --trainer.max_epochs=50`
- **Pipeline characteristics**: `MyDataModule(LightningDataModule)` over `MNIST` (`55,000` train / `5,000` val via `random_split`, `transforms.ToTensor()`, `batch_size=32`, `num_workers=0`, `pin_memory=False`), `LitClassifier(Backbone())`, `Adam(lr=1e-4)`, `Trainer.fit()`.
- **Minimal integration & patch**: [`project_d_lightning_classifier.patch`](../../benchmarks/evidence-adoption-v1.0.0/external-projects/patches/project_d_lightning_classifier.patch)
  - Calls `apdo.integrations.optimize_datamodule(dm, ...)` before `trainer.fit()` and returns `result.build_dataloader()` from `train_dataloader()`.
  - Because `MyDataModule` initializes datasets in `__init__` (does not override `setup()`), `optimize_datamodule(dm)` accepted it directly without requiring `datamodule_prepared=True`.
- **Observed friction**:
  - Lightning's own runtime heuristic printed `Consider increasing the value of the num_workers argument to num_workers=15`, which would fail/stall on Windows `spawn`.
  - Spawning workers when `lightning` is imported in `__main__` adds `~15–25 s` per worker process on Windows, making `optimize_datamodule` take `762–1,409 s` when `max_workers=2` is unbudgeted.

## 4. APDO v1.0.0 Defect Assessment

No runtime correctness defect in `apdo==1.0.0` blocked any of the four external project qualifications or required modifying the installed package. The two actionable engineering issues uncovered by external qualification—(1) Stage 2 spending the full time budget sweeping multi-worker prefetch/persistent flags even when `num_workers=0` already dominates Stage 1, and (2) capped `max_batches` loader-only `amortized` mode regressing real full-epoch GPU training on `ResNet18`—are analyzed quantitatively in [`REAL_WORLD_PERFORMANCE_REPORT.md`](REAL_WORLD_PERFORMANCE_REPORT.md) and prioritized in [`POST_V1_ROADMAP.md`](POST_V1_ROADMAP.md).
