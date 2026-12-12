from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from apdo.errors import IntegrationUnavailableError
from apdo.integrations import optimize_training_arguments


class VariableLengthSequenceDataset(Dataset):
    def __init__(self, size: int = 256, vocab_size: int = 1000) -> None:
        generator = torch.Generator().manual_seed(42)
        self.items = []
        for idx in range(size):
            seq_len = 16 + (idx % 6) * 8
            input_ids = torch.randint(1, vocab_size, (seq_len,), generator=generator)
            self.items.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones(seq_len, dtype=torch.long),
                    "labels": torch.tensor(idx % 2, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.items[index]


def dynamic_pad_collate(examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].size(0) for item in examples)
    batch_size = len(examples)
    input_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.stack([item["labels"] for item in examples])
    for i, item in enumerate(examples):
        length = item["input_ids"].size(0)
        input_ids[i, :length] = item["input_ids"]
        attention_mask[i, :length] = item["attention_mask"]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def main() -> None:
    try:
        from transformers import TrainingArguments
    except ImportError as exc:
        raise SystemExit(
            'Install the Transformers extra first: pip install "apdo[transformers]==1.0.0"'
        ) from exc

    dataset = VariableLengthSequenceDataset(size=256)
    training_args = TrainingArguments(
        output_dir="reports/transformers-example",
        per_device_train_batch_size=16,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        use_cpu=True,
        remove_unused_columns=False,
        report_to=[],
    )
    train_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        collate_fn=dynamic_pad_collate,
        num_workers=training_args.dataloader_num_workers,
        pin_memory=training_args.dataloader_pin_memory,
    )

    try:
        result = optimize_training_arguments(
            training_args,
            train_loader,
            device="cpu",
            rounds=2,
            validation_rounds=10,
            max_workers=2,
            max_batches=16,
            planned_epochs=10,
            seed=42,
        )
    except IntegrationUnavailableError as exc:
        raise SystemExit(str(exc)) from exc

    print(result.summary())
    print(f"Recommended config: {result.best_config.describe()}")
    print(f"Validation status:  {result.validation.status}")
    print(f"Optimization cost:  {result.duration_s:.2f} s")

    updated_args = result.build_training_arguments()
    print(
        "Updated TrainingArguments dataloader fields: "
        f"num_workers={updated_args.dataloader_num_workers}, "
        f"pin_memory={updated_args.dataloader_pin_memory}, "
        f"prefetch_factor={updated_args.dataloader_prefetch_factor}, "
        f"persistent_workers={updated_args.dataloader_persistent_workers}"
    )


if __name__ == "__main__":
    main()
