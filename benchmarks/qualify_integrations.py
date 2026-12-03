from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from apdo.config import LoaderConfig
from apdo.integrations import optimize_datamodule, optimize_training_arguments

FRAMEWORKS = ("lightning", "transformers")
PROFILES = ("smoke", "full")
FULL_VALIDATION_ROUNDS = 10
FULL_MIN_EPOCHS = 3
PERSISTENT_EPOCHS = 5


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    framework: str
    epochs: int
    size: int = 128
    work: int = 100
    variable_length: bool = False
    remove_unused_columns: bool = False
    controlled_config: LoaderConfig | None = None
    expected_runtime_mismatch: bool = False
    search_workers: int | None = None


class _BurnDataset(Dataset):
    def __init__(self, *, size: int, work: int, variable_length: bool) -> None:
        generator = torch.Generator().manual_seed(19)
        self.work = work
        self.matrix = torch.randn(64, 64, generator=generator)
        self.features = torch.randn(size, 8, generator=generator)
        self.targets = torch.randint(0, 2, (size,), generator=generator)
        if variable_length:
            lengths = [8 + ((index // 16) % 5) * 4 for index in range(size)]
            self.input_ids = [
                torch.randint(1, 32, (length,), generator=generator) for length in lengths
            ]
            self.labels = [value.clone() for value in self.input_ids]
        else:
            self.input_ids = [torch.randint(1, 32, (16,), generator=generator) for _ in range(size)]
            self.labels = [value.clone() for value in self.input_ids]
        self.extra = torch.arange(size)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Any:
        value = self.matrix
        for _ in range(self.work):
            value = torch.matmul(value, value.T)
        if value.shape != (64, 64):
            raise RuntimeError("unexpected burn tensor shape")
        return {
            "features": self.features[index],
            "targets": self.targets[index],
            "input_ids": self.input_ids[index],
            "labels": self.labels[index],
            "extra": self.extra[index],
        }


def _burn(value: Any) -> None:
    del value


def _stable_sample_fingerprint(batch: Any) -> dict[str, list[Any]]:
    if not isinstance(batch, dict):
        return {"value": [int(v) for v in torch.as_tensor(batch).reshape(-1).tolist()]}
    fingerprint: dict[str, list[Any]] = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            continue
        reduced = value.detach().to(device="cpu", dtype=torch.float64)
        reduced = reduced.reshape(reduced.shape[0], -1).sum(dim=1)
        fingerprint[str(key)] = [float(item) for item in reduced.tolist()]
    return fingerprint


def _dynamic_collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_length = max(int(row["input_ids"].numel()) for row in rows)
    batch_size = len(rows)
    input_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
    labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
    for index, row in enumerate(rows):
        length = int(row["input_ids"].numel())
        input_ids[index, :length] = row["input_ids"]
        attention_mask[index, :length] = 1
        labels[index, :length] = row["labels"]
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if "extra" in rows[0]:
        batch["extra"] = torch.stack([row["extra"] for row in rows])
    return batch


def _lightning_classes():
    import lightning as pl
    from torch import nn

    class TinyLightningModule(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Linear(8, 2)

        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            _burn(batch_idx)
            return nn.functional.cross_entropy(self.layer(batch["features"]), batch["targets"])

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    class SlowDataModule(pl.LightningDataModule):
        def __init__(self, scenario: Scenario) -> None:
            pl.LightningDataModule.__init__(self)
            self.scenario = scenario
            self.dataset = _BurnDataset(
                size=scenario.size,
                work=scenario.work,
                variable_length=False,
            )
            self._train_loader: DataLoader | None = None

        def set_train_loader(self, loader: DataLoader) -> None:
            self._train_loader = loader

        def train_dataloader(self) -> DataLoader:
            if self._train_loader is not None:
                return self._train_loader
            return DataLoader(
                self.dataset,
                batch_size=8,
                shuffle=False,
                num_workers=0,
                pin_memory=False,
                collate_fn=_features_collate,
            )

    return TinyLightningModule, SlowDataModule


def _features_collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        "features": torch.stack([row["features"] for row in rows]),
        "targets": torch.stack([row["targets"] for row in rows]),
    }


def _transformers_classes():
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(
        vocab_size=32,
        n_positions=32,
        n_embd=16,
        n_layer=1,
        n_head=1,
        n_inner=32,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=0,
        use_cache=False,
    )
    return GPT2LMHeadModel, config


class _LightningCapture:
    def __init__(self) -> None:
        import lightning as pl

        outer = self

        class Capture(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module) -> None:
                _burn(pl_module)
                loader = getattr(trainer, "train_dataloader", None)
                outer.epochs.append(
                    {
                        "loader_id": id(loader) if loader is not None else None,
                        "settings": _loader_settings(loader),
                    }
                )

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
                _burn(trainer)
                _burn(pl_module)
                _burn(batch_idx)
                outer.batches.append(_batch_summary(batch))

        self.callback = Capture()
        self.epochs: list[dict[str, Any]] = []
        self.batches: list[dict[str, Any]] = []


def _observing_trainer_class():
    from transformers import Trainer

    class TrainerWithObservation(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.observed_loaders: list[Any] = []
            self.observed_batches: list[dict[str, Any]] = []

        def get_train_dataloader(self):
            loader = super().get_train_dataloader()
            self.observed_loaders.append(loader)
            return loader

        def compute_loss(self, model, inputs, *args, **kwargs):
            self.observed_batches.append(_batch_summary(inputs))
            return super().compute_loss(model, inputs, *args, **kwargs)

    return TrainerWithObservation


def _unwrap_loader(loader: Any) -> Any:
    seen: set[int] = set()
    current = loader
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        candidate = getattr(current, "base_dataloader", None)
        if candidate is None:
            candidate = getattr(current, "dataloader", None)
        if candidate is None or candidate is current:
            break
        current = candidate
    return current


def _loader_settings(loader: Any) -> dict[str, Any]:
    if loader is None:
        return {}
    wrapper_type = f"{type(loader).__module__}.{type(loader).__qualname__}"
    base = _unwrap_loader(loader)
    batch_size = getattr(base, "batch_size", None)
    if batch_size is None:
        batch_size = getattr(getattr(base, "batch_sampler", None), "batch_size", None)
    return {
        "loader_type": f"{type(base).__module__}.{type(base).__qualname__}",
        "wrapper_type": wrapper_type,
        "batch_size": batch_size,
        "drop_last": getattr(base, "drop_last", None),
        "num_workers": getattr(base, "num_workers", None),
        "pin_memory": getattr(base, "pin_memory", None),
        "prefetch_factor": getattr(base, "prefetch_factor", None),
        "persistent_workers": getattr(base, "persistent_workers", None),
    }


def _batch_summary(batch: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {"kind": type(batch).__name__}
    if isinstance(batch, dict):
        summary["keys"] = sorted(str(key) for key in batch)
        input_ids = batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            summary["sequence_length"] = int(input_ids.shape[-1])
            summary["batch_size"] = int(input_ids.shape[0])
        features = batch.get("features")
        if isinstance(features, torch.Tensor):
            summary["batch_size"] = int(features.shape[0])
    elif isinstance(batch, (tuple, list)):
        summary["length"] = len(batch)
        if batch and isinstance(batch[0], torch.Tensor):
            summary["batch_size"] = int(batch[0].shape[0])
    return summary


def _compare_runtime(
    loader: Any,
    *,
    expected_config: LoaderConfig,
    expected_batch_size: int | None,
    expected_drop_last: bool,
) -> dict[str, Any]:
    observed = _loader_settings(loader)
    expected = {
        "batch_size": expected_batch_size,
        "drop_last": expected_drop_last,
        "num_workers": expected_config.num_workers,
        "pin_memory": expected_config.pin_memory,
        "prefetch_factor": (
            expected_config.prefetch_factor if expected_config.num_workers > 0 else None
        ),
        "persistent_workers": expected_config.persistent_workers,
    }
    mismatches: list[str] = []
    if not observed:
        return {
            "status": "not_observed",
            "matched": False,
            "observed": observed,
            "expected": expected,
            "mismatches": ["runtime loader was not observable"],
        }
    for key, value in expected.items():
        found = observed.get(key)
        if found != value:
            mismatches.append(f"{key}: expected {value!r}, observed {found!r}")
    return {
        "status": "runtime_verified" if not mismatches else "runtime_mismatch",
        "matched": not mismatches,
        "observed": observed,
        "expected": expected,
        "mismatches": mismatches,
    }


def _pipeline_runtime_evidence(
    *,
    supplied_batch: dict[str, Any] | None,
    captured_batches: list[dict[str, Any]],
    dynamic_padding: bool,
    expected_mismatch: bool,
) -> dict[str, Any]:
    actual_keys = captured_batches[0].get("keys") if captured_batches else None
    supplied_keys = supplied_batch.get("keys") if supplied_batch else None
    key_mismatches: list[str] = []
    if supplied_keys is not None and actual_keys is not None and supplied_keys != actual_keys:
        key_mismatches.append(f"batch keys: supplied {supplied_keys}, actual {actual_keys}")
    lengths = sorted(
        {
            int(item["sequence_length"])
            for item in captured_batches
            if item.get("sequence_length") is not None
        }
    )
    dynamic_observed = len(lengths) > 1 if dynamic_padding else None
    if dynamic_padding and dynamic_observed is False:
        key_mismatches.append(
            "dynamic padding was asserted but every observed batch had one length"
        )
    return {
        "supplied_batch": supplied_batch,
        "captured_batches": captured_batches[:3],
        "batch_keys_match": not key_mismatches if actual_keys is not None else None,
        "observed_sequence_lengths": lengths,
        "dynamic_padding_observed": dynamic_observed,
        "mismatches": key_mismatches,
        "expected_mismatch": expected_mismatch,
    }


def _peek_batch(loader: DataLoader) -> dict[str, Any] | None:
    try:
        iterator = iter(loader)
        return _batch_summary(next(iterator))
    except Exception:
        return None


def _optimize_kwargs(
    args: argparse.Namespace,
    *,
    epochs: int,
    max_batches: int | None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    return {
        "device": args.device,
        "max_batches": max_batches,
        "rounds": args.rounds,
        "warmup_runs": 1,
        "validation_rounds": args.validation_rounds,
        "max_workers": args.max_workers if max_workers is None else max_workers,
        "epochs": epochs,
        "planned_epochs": epochs,
        "planned_sessions": 1,
        "seed": args.seed,
        "search_strategy": "grid",
        "cache_policy": "off",
        "sample_fingerprint_fn": _stable_sample_fingerprint,
        "progress": (
            (lambda message: print(message, flush=True))
            if getattr(args, "verbose", False)
            else None
        ),
    }


def _lightning_loader(
    datamodule: Any,
    result: Any,
    scenario: Scenario,
) -> tuple[DataLoader, LoaderConfig, bool]:
    if scenario.controlled_config is not None:
        return (
            result.build_dataloader(scenario.controlled_config),
            scenario.controlled_config,
            True,
        )
    loader = result.build_dataloader()
    return loader, result.recommended_loader_config, False


def _run_lightning_scenario(args: argparse.Namespace, scenario: Scenario) -> dict[str, Any]:
    import lightning as pl

    module_type, data_type = _lightning_classes()
    datamodule = data_type(scenario)
    kwargs = _optimize_kwargs(
        args,
        epochs=scenario.epochs,
        max_batches=args.max_batches,
        max_workers=scenario.search_workers,
    )
    result = optimize_datamodule(datamodule, **kwargs)
    loader, expected_config, controlled = _lightning_loader(datamodule, result, scenario)
    datamodule.set_train_loader(loader)
    capture = _LightningCapture()
    trainer = pl.Trainer(
        accelerator="cpu" if args.device == "cpu" else "gpu",
        devices=1,
        max_epochs=scenario.epochs,
        limit_train_batches=args.limit_batches,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
        callbacks=[capture.callback],
    )
    started = time.perf_counter()
    trainer.fit(module_type(), datamodule=datamodule)
    elapsed = time.perf_counter() - started
    observed_loader = getattr(trainer, "train_dataloader", None)
    runtime = _compare_runtime(
        observed_loader,
        expected_config=expected_config,
        expected_batch_size=loader.batch_size,
        expected_drop_last=loader.drop_last,
    )
    pipeline = _pipeline_runtime_evidence(
        supplied_batch=None,
        captured_batches=capture.batches,
        dynamic_padding=False,
        expected_mismatch=scenario.expected_runtime_mismatch,
    )
    if scenario.controlled_config is not None:
        runtime["controlled_config"] = scenario.controlled_config.to_dict()
    status = runtime["status"]
    if pipeline["mismatches"] and not scenario.expected_runtime_mismatch:
        status = "runtime_mismatch"
    if scenario.expected_runtime_mismatch:
        status = "runtime_mismatch" if pipeline["mismatches"] else "detection_failed"
    result = result.record_runtime_application(status=status, evidence={**runtime, **pipeline})
    if scenario.expected_runtime_mismatch:
        scenario_status = (
            "expected_mismatch" if status == "runtime_mismatch" else "detection_failed"
        )
    else:
        scenario_status = "passed" if status == "runtime_verified" else status
    return {
        "scenario": scenario.name,
        "framework": "lightning",
        "device": args.device,
        "status": scenario_status,
        "controlled_application": controlled,
        "applied": expected_config.describe(),
        "applied_config": expected_config.to_dict(),
        "runtime_status": status,
        "elapsed_s": elapsed,
        "training": {
            "epochs": int(trainer.current_epoch),
            "global_step": trainer.global_step,
            "finished": bool(trainer.state.finished),
        },
        "runtime_application": runtime,
        "pipeline_runtime": pipeline,
        "integration": result.optimization.integration,
        "result": result,
    }


def _forced_updates(config: LoaderConfig) -> dict[str, Any]:
    return {
        "dataloader_num_workers": config.num_workers,
        "dataloader_pin_memory": config.pin_memory,
        "dataloader_prefetch_factor": (config.prefetch_factor if config.num_workers > 0 else None),
        "dataloader_persistent_workers": config.persistent_workers,
    }


def _transformers_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=_dynamic_collate,
    )


def _run_transformers_scenario(args: argparse.Namespace, scenario: Scenario) -> dict[str, Any]:
    from transformers import TrainingArguments

    model_type, config = _transformers_classes()
    dataset = _BurnDataset(
        size=scenario.size,
        work=scenario.work,
        variable_length=scenario.variable_length,
    )
    loader = _transformers_loader(
        dataset,
        batch_size=8,
        workers=0,
        pin_memory=False,
    )
    supplied_batch = _peek_batch(loader)
    contract = {
        "batch_size": 8,
        "drop_last": False,
        "sampler_class": "SequentialSampler",
        "dataset_length": len(dataset),
        "collate_fn": "_dynamic_collate",
        "shuffle": False,
        "remove_unused_columns": scenario.remove_unused_columns,
        "dynamic_padding": scenario.variable_length,
    }
    kwargs = _optimize_kwargs(
        args,
        epochs=scenario.epochs,
        max_batches=args.max_batches,
        max_workers=scenario.search_workers,
    )
    with tempfile.TemporaryDirectory(prefix="apdo-qualify-") as directory:
        training_args = TrainingArguments(
            output_dir=directory,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=scenario.epochs,
            max_steps=-1,
            learning_rate=1e-3,
            logging_strategy="no",
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=args.device == "cpu",
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            disable_tqdm=True,
            remove_unused_columns=scenario.remove_unused_columns,
            train_sampling_strategy="sequential",
            seed=args.seed,
            data_seed=args.seed,
        )
        result = optimize_training_arguments(
            training_args,
            loader,
            pipeline_contract=contract,
            **kwargs,
        )
        forced = scenario.controlled_config
        if forced is not None:
            updates = _forced_updates(forced)
            integration = dict(result.optimization.integration or {})
            integration["recommended_loader_config"] = forced.to_dict()
            integration["recommended_loader"] = forced.describe()
            integration["application_status"] = "manual"
            result = replace(
                result,
                recommended_loader_config=forced,
                training_argument_updates=updates,
                application_status="manual",
                optimization=replace(result.optimization, integration=integration),
            )
        updated = result.build_training_arguments()
        expected_config = result.recommended_loader_config
        trainer = _observing_trainer_class()(
            model=model_type(config),
            args=updated,
            train_dataset=dataset,
            data_collator=_dynamic_collate,
        )
        started = time.perf_counter()
        trainer.train()
        elapsed = time.perf_counter() - started
        observed_loaders = getattr(trainer, "observed_loaders", [])
        observed_loader = observed_loaders[-1] if observed_loaders else None
        runtime = _compare_runtime(
            observed_loader,
            expected_config=expected_config,
            expected_batch_size=updated.per_device_train_batch_size,
            expected_drop_last=updated.dataloader_drop_last,
        )
        if forced is not None:
            runtime["controlled_config"] = forced.to_dict()
        pipeline = _pipeline_runtime_evidence(
            supplied_batch=supplied_batch,
            captured_batches=trainer.observed_batches,
            dynamic_padding=scenario.variable_length,
            expected_mismatch=scenario.expected_runtime_mismatch,
        )
        status = runtime["status"]
        if pipeline["mismatches"] and not scenario.expected_runtime_mismatch:
            status = "runtime_mismatch"
        if scenario.expected_runtime_mismatch:
            status = "runtime_mismatch" if pipeline["mismatches"] else "detection_failed"
        result = result.record_runtime_application(status=status, evidence={**runtime, **pipeline})
        if scenario.expected_runtime_mismatch:
            scenario_status = (
                "expected_mismatch" if status == "runtime_mismatch" else "detection_failed"
            )
        else:
            scenario_status = "passed" if status == "runtime_verified" else status
        return {
            "scenario": scenario.name,
            "framework": "transformers",
            "device": args.device,
            "status": scenario_status,
            "controlled_application": forced is not None,
            "applied": expected_config.describe(),
            "applied_config": expected_config.to_dict(),
            "runtime_status": status,
            "training_arguments": {
                "remove_unused_columns": updated.remove_unused_columns,
                "train_sampling_strategy": getattr(updated, "train_sampling_strategy", None),
            },
            "elapsed_s": elapsed,
            "training": {
                "epochs": float(trainer.state.epoch or 0.0),
                "global_step": trainer.state.global_step,
                "loss": getattr(trainer.state, "train_loss", None),
            },
            "runtime_application": runtime,
            "pipeline_runtime": pipeline,
            "integration": result.optimization.integration,
            "result": result,
        }


def _scenarios(profile: str, args: argparse.Namespace) -> list[Scenario]:
    epochs = args.epochs
    controlled_workers = LoaderConfig(
        num_workers=1,
        pin_memory=args.device == "cuda",
        prefetch_factor=2,
        persistent_workers=True,
    )
    if profile == "smoke":
        return [
            Scenario("lightning_smoke", "lightning", epochs=epochs, work=40),
            Scenario("transformers_smoke", "transformers", epochs=epochs, work=40),
        ]
    return [
        Scenario("lightning_worker_bound", "lightning", epochs=max(epochs, FULL_MIN_EPOCHS)),
        Scenario(
            "lightning_persistent_workers", "lightning", epochs=max(epochs, PERSISTENT_EPOCHS)
        ),
        Scenario(
            "lightning_controlled_application",
            "lightning",
            epochs=max(epochs, PERSISTENT_EPOCHS),
            work=60,
            controlled_config=controlled_workers,
            search_workers=1,
        ),
        Scenario("transformers_fixed_length", "transformers", epochs=max(epochs, FULL_MIN_EPOCHS)),
        Scenario(
            "transformers_dynamic_padding",
            "transformers",
            epochs=max(epochs, FULL_MIN_EPOCHS),
            variable_length=True,
        ),
        Scenario(
            "transformers_controlled_application",
            "transformers",
            epochs=max(epochs, PERSISTENT_EPOCHS),
            work=60,
            variable_length=True,
            controlled_config=controlled_workers,
            search_workers=1,
        ),
        Scenario(
            "transformers_column_removal",
            "transformers",
            epochs=1,
            work=40,
            variable_length=True,
            remove_unused_columns=True,
            expected_runtime_mismatch=True,
            search_workers=1,
        ),
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_failure(args: argparse.Namespace, scenario: Scenario, exc: Exception) -> dict[str, Any]:
    return {
        "scenario": scenario.name,
        "framework": scenario.framework,
        "device": args.device,
        "status": "failed",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qualify APDO Lightning and Transformers integrations with real training."
    )
    parser.add_argument("--framework", choices=(*FRAMEWORKS, "all"), default="all")
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--scenario", action="append", default=[], help="run only this scenario")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--validation-rounds", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true", help="show optimizer progress")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("benchmarks/results/integrations"),
    )
    return parser


def _resolve_settings(args: argparse.Namespace) -> None:
    if args.profile == "full":
        args.rounds = 3 if args.rounds is None else args.rounds
        args.validation_rounds = (
            FULL_VALIDATION_ROUNDS if args.validation_rounds is None else args.validation_rounds
        )
        args.max_workers = 2 if args.max_workers is None else args.max_workers
        args.max_batches = None if args.max_batches is None else args.max_batches
        args.epochs = FULL_MIN_EPOCHS if args.epochs is None else args.epochs
        args.limit_batches = None if args.limit_batches is None else args.limit_batches
    else:
        args.rounds = 2 if args.rounds is None else args.rounds
        args.validation_rounds = 4 if args.validation_rounds is None else args.validation_rounds
        args.max_workers = 1 if args.max_workers is None else args.max_workers
        args.max_batches = 4 if args.max_batches is None else args.max_batches
        args.epochs = 1 if args.epochs is None else args.epochs
        args.limit_batches = 1 if args.limit_batches is None else args.limit_batches
    if args.validation_rounds < 2:
        raise SystemExit("--validation-rounds must be at least 2")
    if args.profile == "full" and args.validation_rounds < FULL_VALIDATION_ROUNDS:
        raise SystemExit(
            f"the full profile requires at least {FULL_VALIDATION_ROUNDS} validation rounds"
        )
    if args.profile == "full" and args.epochs < FULL_MIN_EPOCHS:
        raise SystemExit(f"the full profile requires at least {FULL_MIN_EPOCHS} epochs")


def main() -> int:
    args = build_parser().parse_args()
    _resolve_settings(args)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA qualification requested but torch.cuda.is_available() is false")
    torch.set_num_threads(1)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    scenarios = _scenarios(args.profile, args)
    if args.framework != "all":
        scenarios = [item for item in scenarios if item.framework == args.framework]
    if args.scenario:
        selected = set(args.scenario)
        scenarios = [item for item in scenarios if item.name in selected]
    if not scenarios:
        raise SystemExit("no qualification scenarios matched the requested filters")
    records: list[dict[str, Any]] = []
    failures = 0

    for scenario in scenarios:
        print(
            f"\n=== {scenario.name} ({scenario.framework}, {args.device}) ===",
            flush=True,
        )
        runner = (
            _run_lightning_scenario
            if scenario.framework == "lightning"
            else _run_transformers_scenario
        )
        try:
            outcome = runner(args, scenario)
        except Exception as exc:
            failures += 1
            record = _record_failure(args, scenario, exc)
            print(record["traceback"], flush=True)
        else:
            result = outcome.pop("result")
            json_path = args.output_directory / f"{scenario.name}-{args.device}.json"
            html_path = args.output_directory / f"{scenario.name}-{args.device}.html"
            result.to_json(json_path)
            result.to_html(html_path)
            record = {
                **outcome,
                "recommended": result.best_config.describe(),
                "original": result.original_loader_config.describe(),
                "validation_status": result.validation.status,
                "report_json": str(json_path),
                "report_html": str(html_path),
                "report_json_sha256": _sha256(json_path),
                "report_html_sha256": _sha256(html_path),
            }
            if outcome["status"] not in {"passed", "expected_mismatch"}:
                failures += 1
            print(json.dumps(outcome["training"], indent=2), flush=True)
            print(f"Recommended: {record['recommended']}", flush=True)
            print(f"Applied: {record['applied']}", flush=True)
            print(f"Runtime: {record['runtime_status']}", flush=True)
        records.append(record)

    incidents = [
        {
            "scenario": record["scenario"],
            "status": record["status"],
            "error": record.get("error", ""),
        }
        for record in records
        if record["status"] == "failed"
        and any(
            token in record.get("error", "")
            for token in ("WinError", "worker", "pagefile", "memory", "OpenBLAS")
        )
    ]
    summary = {
        "qualification": "v0.6.1",
        "profile": args.profile,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "settings": {
            "rounds": args.rounds,
            "validation_rounds": args.validation_rounds,
            "max_workers": args.max_workers,
            "max_batches": args.max_batches,
            "epochs": args.epochs,
            "limit_batches": args.limit_batches,
            "seed": args.seed,
            "torch_num_threads": torch.get_num_threads(),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "incidents": incidents,
        "records": records,
    }
    summary_path = args.output_directory / f"summary-{args.device}.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSummary: {summary_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
