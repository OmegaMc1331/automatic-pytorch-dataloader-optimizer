from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

import apdo
from apdo import LoaderConfig, optimize
from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from measure_utils import compute_economics, run_timed_epochs  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DynamicPadCollator:
    def __init__(self, tokenizer_name: str, pad_to_multiple_of: int | None = None) -> None:
        self.tokenizer_name = tokenizer_name
        self.pad_to_multiple_of = pad_to_multiple_of
        self._tokenizer: Any = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tokenizer

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        tok = self._get_tokenizer()
        batch = tok.pad(
            examples,
            padding="longest",
            max_length=None,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        return dict(batch)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "tokenizer_name": self.tokenizer_name,
            "pad_to_multiple_of": self.pad_to_multiple_of,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.tokenizer_name = state["tokenizer_name"]
        self.pad_to_multiple_of = state["pad_to_multiple_of"]
        self._tokenizer = None


def build_mrpc_dataset(model_name: str) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    raw = load_dataset("nyu-mll/glue", "mrpc")

    def tokenize_function(examples: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(
            examples["sentence1"],
            examples["sentence2"],
            truncation=True,
            max_length=None,
        )

    tokenized = raw.map(
        tokenize_function,
        batched=True,
        remove_columns=["idx", "sentence1", "sentence2"],
    )
    tokenized = tokenized.rename_column("label", "labels")
    return tokenizer, tokenized["train"]


def probe_unmodified_closure_collate(
    train_dataset: Any,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    def closure_collate_fn(examples: list[dict[str, Any]]) -> Any:
        return tokenizer.pad(
            examples,
            padding="longest",
            max_length=None,
            pad_to_multiple_of=None,
            return_tensors="pt",
        )

    loader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=closure_collate_fn,
        batch_size=16,
        drop_last=True,
    )
    t0 = time.perf_counter()
    try:
        res = optimize(
            dataloader=loader,
            device=device,
            mode="loader",
            epochs=1,
            rounds=2,
            validation_rounds=8,
            max_workers=2,
            max_batches=16,
            search_strategy="adaptive",
            selection_metric="amortized",
            seed=42,
        )
        return {
            "completed": True,
            "duration_s": round(time.perf_counter() - t0, 4),
            "best_config": res.best_config.describe(),
            "validation_status": res.validation.status,
            "failures": res.to_dict().get("failures") or [],
        }
    except Exception as exc:
        return {
            "completed": False,
            "duration_s": round(time.perf_counter() - t0, 4),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def run_independent_training(
    *,
    train_dataset: Any,
    collator: DynamicPadCollator,
    model_name: str,
    config: LoaderConfig,
    device: torch.device,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, return_dict=True).to(
        device
    )
    model.train()
    optimizer = AdamW(params=model.parameters(), lr=2e-5)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collator,
        batch_size=16,
        drop_last=True,
        generator=gen,
        **config.to_dataloader_kwargs(),
    )
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=100,
        num_training_steps=len(loader) * epochs,
    )

    def step(batch: dict[str, torch.Tensor]) -> float:
        moved = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        outputs = model(**moved)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        return float(loss.item())

    def token_counts(batch: dict[str, torch.Tensor]) -> tuple[int, int]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        return int(input_ids.numel()), int(attention_mask.sum().item())

    metrics = run_timed_epochs(
        loader=loader,
        epochs=epochs,
        step_fn=step,
        device=device,
        sample_count_fn=lambda batch: batch["input_ids"].size(0),
        token_count_fn=token_counts,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate APDO v1.0.0 on huggingface/accelerate nlp_example.py."
    )
    parser.add_argument("--model-name", default="bert-base-cased")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/evidence-adoption-v1.0.0"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--apdo-max-batches", type=int, default=64)
    parser.add_argument("--time-budget-s", type=float, default=120.0)
    args = parser.parse_args()

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, train_dataset = build_mrpc_dataset(args.model_name)

    unmodified_closure_probe = probe_unmodified_closure_collate(train_dataset, tokenizer, device)

    collator = DynamicPadCollator(args.model_name, pad_to_multiple_of=None)
    original_config = LoaderConfig(num_workers=0, pin_memory=False)
    heuristic_config = LoaderConfig(
        num_workers=min(4, args.max_workers),
        pin_memory=(device.type == "cuda"),
    )

    campaign_specs = (
        ("adaptive", "amortized", None),
        ("adaptive", "sustained", None),
        ("grid", "amortized", args.time_budget_s),
    )
    apdo_campaigns: dict[str, Any] = {}
    for strategy, metric, budget_s in campaign_specs:
        key = f"{strategy}_{metric}"
        baseline_loader = DataLoader(
            train_dataset,
            shuffle=True,
            collate_fn=collator,
            batch_size=16,
            drop_last=True,
            num_workers=0,
            pin_memory=False,
        )
        t0 = time.perf_counter()
        res = optimize(
            dataloader=baseline_loader,
            device=device,
            mode="loader",
            epochs=1,
            rounds=2,
            validation_rounds=10,
            max_workers=args.max_workers,
            max_batches=args.apdo_max_batches,
            search_strategy=strategy,
            selection_metric=metric,
            validation_policy="minimum",
            min_improvement=0.05,
            time_budget_s=budget_s,
            planned_epochs=args.epochs,
            planned_sessions=1,
            seed=42,
            progress=lambda msg, k=key: print(f"[{k}] {msg}", flush=True),
        )
        wall_s = time.perf_counter() - t0
        apdo_campaigns[key] = {
            "search_strategy": strategy,
            "selection_metric": metric,
            "time_budget_s": budget_s,
            "wall_optimization_cost_s": round(wall_s, 4),
            "apdo_reported_duration_s": round(res.duration_s, 4),
            "initial_config": res.settings.initial_config.describe(),
            "search_candidate": res.search_candidate_config.describe(),
            "best_config": res.best_config.describe(),
            "best_config_obj": {
                "num_workers": res.best_config.num_workers,
                "pin_memory": res.best_config.pin_memory,
                "prefetch_factor": res.best_config.prefetch_factor,
                "persistent_workers": res.best_config.persistent_workers,
            },
            "retained_initial": res.best_config == res.settings.initial_config,
            "validation_status": res.validation.status,
            "validation_valid_pairs": res.validation.valid_pairs,
            "validation_improvement_pct": res.validation.improvement_percent,
            "validation_sign_test_p": res.validation.statistical_p_value,
            "profitability_status": res.profitability.status if res.profitability else None,
            "profitability_summary": res.profitability.summary() if res.profitability else None,
            "failures": res.to_dict().get("failures") or [],
        }
        report_dir = args.output_dir / "external-projects" / "project_b_nlp"
        report_dir.mkdir(parents=True, exist_ok=True)
        res.to_json(report_dir / f"apdo_{key}.json")

    primary_key = "adaptive_amortized"
    primary = apdo_campaigns[primary_key]
    primary_cfg = LoaderConfig(**primary["best_config_obj"])

    paired_runs: list[dict[str, Any]] = []
    base_durations: list[float] = []
    rec_durations: list[float] = []
    for pair_idx in range(args.pairs):
        pair_seed = 500 + pair_idx
        order = ("baseline", "recommended") if pair_idx % 2 == 0 else ("recommended", "baseline")
        pair_record: dict[str, Any] = {
            "pair_index": pair_idx,
            "seed": pair_seed,
            "execution_order": list(order),
        }
        for label in order:
            cfg = original_config if label == "baseline" else primary_cfg
            metrics = run_independent_training(
                train_dataset=train_dataset,
                collator=collator,
                model_name=args.model_name,
                config=cfg,
                device=device,
                epochs=args.epochs,
                seed=pair_seed,
            )
            pair_record[label] = metrics
            print(
                f"[pair {pair_idx}] {label} ({cfg.describe()}): "
                f"{metrics['full_training_duration_s']}s",
                flush=True,
            )
        base_durations.append(pair_record["baseline"]["full_training_duration_s"])
        rec_durations.append(pair_record["recommended"]["full_training_duration_s"])
        pair_record["work_equivalent"] = (
            pair_record["baseline"]["total_samples"] == pair_record["recommended"]["total_samples"]
            and pair_record["baseline"]["total_optimizer_steps"]
            == pair_record["recommended"]["total_optimizer_steps"]
            and pair_record["baseline"]["total_unpadded_tokens"]
            == pair_record["recommended"]["total_unpadded_tokens"]
        )
        paired_runs.append(pair_record)

    strategy_baselines: dict[str, Any] = {
        "manual_heuristic": {
            "config": heuristic_config.describe(),
            "run": run_independent_training(
                train_dataset=train_dataset,
                collator=collator,
                model_name=args.model_name,
                config=heuristic_config,
                device=device,
                epochs=args.epochs,
                seed=600,
            ),
        }
    }

    economics = compute_economics(
        baseline_durations_s=base_durations,
        recommended_durations_s=rec_durations,
        optimization_cost_s=primary["wall_optimization_cost_s"],
        retained_initial_config=primary["retained_initial"],
        validation_status=primary["validation_status"],
        epochs_per_run=args.epochs,
    )

    summary = {
        "project": {
            "id": "project_b_nlp",
            "name": "huggingface/accelerate (examples/nlp_example.py)",
            "repo_url": "https://github.com/huggingface/accelerate",
            "commit_sha": "bcc1fe6c8a53945effd3987caf6ee2069148ae84",
            "license": "Apache-2.0",
            "dataset": (
                f"nyu-mll/glue mrpc ({len(train_dataset)} train examples, "
                "variable lengths, dynamic padding)"
            ),
            "model": args.model_name,
            "original_dataloader_config": original_config.describe(),
            "batch_size": 16,
            "epochs_per_independent_run": args.epochs,
        },
        "environment": {
            "os": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "apdo_version": apdo.__version__,
            "apdo_file": apdo.__file__,
        },
        "unmodified_closure_collate_probe": unmodified_closure_probe,
        "primary_campaign": primary_key,
        "apdo_campaigns": apdo_campaigns,
        "paired_independent_training": paired_runs,
        "strategy_comparisons": strategy_baselines,
        "economics": economics,
        "baseline_mean_throughput_samples_s": round(
            statistics.mean(
                p["baseline"]["overall_training_throughput_samples_s"] for p in paired_runs
            ),
            2,
        ),
        "recommended_mean_throughput_samples_s": round(
            statistics.mean(
                p["recommended"]["overall_training_throughput_samples_s"] for p in paired_runs
            ),
            2,
        ),
    }

    (args.output_dir / "training").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "economics").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "training" / "project_b_nlp_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "economics" / "project_b_nlp_economics.json").write_text(
        json.dumps(
            {
                "project": summary["project"],
                "unmodified_closure_collate_probe": unmodified_closure_probe,
                "primary_campaign": primary_key,
                "economics": economics,
                "apdo_campaigns": apdo_campaigns,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"project": "project_b_nlp", "economics": economics}, indent=2))


if __name__ == "__main__":
    main()
