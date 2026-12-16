"""Manage APDO's optional local historical benchmark knowledge store.

Demonstrates:
1. Populating an isolated local knowledge store from profiling/optimization runs.
2. Inspecting store statistics and exporting/importing schema-versioned JSON safely.
3. Clearing the local store cleanly.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

import apdo


def main() -> None:
    dataset = TensorDataset(torch.randn(512, 32), torch.randint(0, 4, (512,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    with tempfile.TemporaryDirectory(prefix="apdo-knowledge-example-") as tmp:
        base = Path(tmp)
        store = apdo.KnowledgeStore(base / "store")

        prof = apdo.profile(loader, device="cpu", max_batches=16)
        store.ingest_profile_result(prof, workload_family="demo_in_memory")
        print(store.inspect().summary())

        export_file = base / "knowledge_backup.json"
        exported = store.export_json(export_file)
        print(f"\nExported {exported} record(s) to {export_file.name}")

        restored = apdo.KnowledgeStore(base / "restored")
        report = restored.import_json(export_file)
        print(
            f"Imported {report.imported} record(s) "
            f"(deduplicated={report.deduplicated}, malformed={report.rejected_malformed})"
        )
        removed = restored.clear()
        print(f"Cleared {removed} record(s) from restored store.")


if __name__ == "__main__":
    main()
