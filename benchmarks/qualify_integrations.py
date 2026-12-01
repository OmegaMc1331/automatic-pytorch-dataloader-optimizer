from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from apdo.integrations import optimize_datamodule, optimize_training_arguments

FRAMEWORKS = ("lightning", "transformers")


class TinyLightningDataModule:
    def __init__(self) -> None:
        self.dataset = TensorDataset(
            torch.randn(64, 8, generator=torch.Generator().manual_seed(7)),
            torch.randint(0, 2, (64,), generator=torch.Generator().manual_seed(8)),
        )
        self._train_loader: DataLoader | None = None

    def set_train_loader(self, loader: DataLoader) -> None:
        self._train_loader = loader

    def train_dataloader(self) -> DataLoader:
        if self._train_loader is not None:
            return self._train_loader
        return DataLoader(self.dataset, batch_size=8, num_workers=0, shuffle=False)


class TinyTextDataset(Dataset):
    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(11)
        self.rows = [
            {
                "input_ids": torch.randint(1, 32, (8,), generator=generator),
                "attention_mask": torch.ones(8, dtype=torch.long),
                "labels": torch.randint(1, 32, (8,), generator=generator),
            }
            for _ in range(64)
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.rows[index]


def _lightning_classes():
    import lightning as pl
    from torch import nn

    class TinyLightningModule(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Linear(8, 2)

        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            features, targets = batch
            logits = self.layer(features)
            return nn.functional.cross_entropy(logits, targets)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    class TinyDataModule(TinyLightningDataModule, pl.LightningDataModule):
        def __init__(self) -> None:
            TinyLightningDataModule.__init__(self)
            pl.LightningDataModule.__init__(self)

    return TinyLightningModule, TinyDataModule


def _transformers_classes():
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(
        vocab_size=32,
        n_positions=16,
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


def _optimize_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "device": args.device,
        "max_batches": args.max_batches,
        "rounds": args.rounds,
        "warmup_runs": 1,
        "validation_rounds": args.validation_rounds,
        "max_workers": args.max_workers,
        "epochs": args.epochs,
        "planned_epochs": args.epochs,
        "planned_sessions": 1,
        "seed": args.seed,
        "search_strategy": "grid",
        "cache_policy": "off",
    }


def _run_lightning(args: argparse.Namespace) -> dict[str, Any]:
    import lightning as pl

    module_type, data_type = _lightning_classes()
    datamodule = data_type()
    result = optimize_datamodule(datamodule, **_optimize_kwargs(args))
    recommended_loader = result.build_dataloader()
    datamodule.set_train_loader(recommended_loader)
    trainer = pl.Trainer(
        accelerator="cpu" if args.device == "cpu" else "gpu",
        devices=1,
        max_steps=args.train_steps,
        limit_train_batches=args.limit_batches,
        limit_val_batches=0,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
    )
    model = module_type()
    trainer.fit(model, datamodule=datamodule)
    return {
        "status": "passed",
        "framework_version": result.framework_version,
        "training": {
            "global_step": trainer.global_step,
            "finished": trainer.state.finished,
            "trainer_status": str(trainer.state.status),
            "recommended_num_workers": recommended_loader.num_workers,
            "recommended_pin_memory": recommended_loader.pin_memory,
        },
        "result": result,
    }


def _run_transformers(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import Trainer, TrainingArguments, default_data_collator

    model_type, config = _transformers_classes()
    dataset = TinyTextDataset()
    loader = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
        collate_fn=default_data_collator,
        shuffle=False,
    )
    with tempfile.TemporaryDirectory(prefix="apdo-transformers-") as directory:
        training_args = TrainingArguments(
            output_dir=directory,
            max_steps=args.train_steps,
            per_device_train_batch_size=8,
            learning_rate=1e-3,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=args.device == "cpu",
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            disable_tqdm=True,
            remove_unused_columns=False,
            seed=args.seed,
            data_seed=args.seed,
        )
        result = optimize_training_arguments(
            training_args,
            loader,
            **_optimize_kwargs(args),
        )
        updated = result.build_training_arguments()
        model = model_type(config)
        trainer = Trainer(
            model=model,
            args=updated,
            train_dataset=dataset,
            data_collator=default_data_collator,
        )
        train_result = trainer.train()
        trainer_loader = trainer.get_train_dataloader()
        return {
            "status": "passed",
            "framework_version": result.framework_version,
            "training": {
                "global_step": trainer.state.global_step,
                "epoch": trainer.state.epoch,
                "training_loss": train_result.training_loss,
                "recommended_num_workers": updated.dataloader_num_workers,
                "recommended_pin_memory": updated.dataloader_pin_memory,
                "trainer_loader_num_workers": trainer_loader.num_workers,
                "original_num_workers": training_args.dataloader_num_workers,
                "original_unchanged": training_args.dataloader_num_workers == 0,
            },
            "result": result,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qualify APDO Lightning and Transformers integrations with real training steps."
    )
    parser.add_argument("--framework", choices=(*FRAMEWORKS, "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--validation-rounds", type=int, default=8)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=2)
    parser.add_argument("--limit-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("benchmarks/results/integrations"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA qualification requested but torch.cuda.is_available() is false")
    if args.validation_rounds < 2:
        raise SystemExit("--validation-rounds must be at least 2")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    names = FRAMEWORKS if args.framework == "all" else (args.framework,)
    records: list[dict[str, Any]] = []
    failures = 0

    for name in names:
        print(f"\n=== Qualifying {name} on {args.device} ===", flush=True)
        runner = _run_lightning if name == "lightning" else _run_transformers
        try:
            outcome = runner(args)
        except Exception as exc:
            failures += 1
            record = {
                "framework": name,
                "device": args.device,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            print(record["traceback"], flush=True)
        else:
            result = outcome["result"]
            json_path = args.output_directory / f"{name}-{args.device}.json"
            html_path = args.output_directory / f"{name}-{args.device}.html"
            result.to_json(json_path)
            result.to_html(html_path)
            record = {
                "framework": name,
                "device": args.device,
                "status": outcome["status"],
                "framework_version": outcome["framework_version"],
                "training": outcome["training"],
                "recommended": result.best_config.describe(),
                "original": result.original_loader_config.describe(),
                "integration": result.optimization.integration,
                "validation_status": result.validation.status,
                "report_json": str(json_path),
                "report_html": str(html_path),
                "report_json_sha256": _sha256(json_path),
                "report_html_sha256": _sha256(html_path),
            }
            print(json.dumps(record["training"], indent=2), flush=True)
            print(f"Recommended: {record['recommended']}", flush=True)
        records.append(record)

    summary = {
        "qualification": "v0.6.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "settings": {
            "rounds": args.rounds,
            "validation_rounds": args.validation_rounds,
            "max_workers": args.max_workers,
            "max_batches": args.max_batches,
            "epochs": args.epochs,
            "train_steps": args.train_steps,
            "limit_batches": args.limit_batches,
            "seed": args.seed,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "records": records,
    }
    summary_path = args.output_directory / f"summary-{args.device}.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSummary: {summary_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
