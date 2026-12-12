"""APDO v1.1.0 efficient search, budget reservation, and profitability-aware recommendation."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

import apdo


def main() -> None:
    dataset = TensorDataset(torch.randn(512, 64), torch.randint(0, 10, (512,)))
    original_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    result = apdo.optimize(
        dataloader=original_loader,
        device="cpu",
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=25,
        planned_sessions=1,
        time_budget_s=30.0,
        max_workers=2,
        max_batches=16,
        rounds=2,
        validation_rounds=8,
        seed=42,
    )

    print(result.summary())
    print("\nSeparated decision surfaces:")
    print(f"  initial_config:                {result.initial_config.describe()}")
    print(f"  search_candidate_config:       {result.search_candidate_config.describe()}")
    print(
        "  validated_config:              "
        + (result.validated_config.describe() if result.validated_config else "none")
    )
    print(
        "  economically_preferred_config: "
        + (
            result.economically_preferred_config.describe()
            if result.economically_preferred_config
            else "none"
        )
    )
    print(f"  adopted best_config:           {result.best_config.describe()}")
    print(f"  adoption_decision:             {result.adoption_decision}")
    if result.search_trace is not None:
        print(
            f"  search trace:                  {result.search_trace.measured_count} measured, "
            f"{result.search_trace.pruned_count} pruned"
        )
    if result.workload_diagnostic is not None:
        print(
            f"  workload diagnostic:           {result.workload_diagnostic['classification']} "
            f"(scope={result.workload_diagnostic['scope']})"
        )

    optimized_loader = result.build_dataloader()
    first_batch = next(iter(optimized_loader))
    print(f"  verified first batch shape:    {tuple(first_batch[0].shape)}")


if __name__ == "__main__":
    main()
