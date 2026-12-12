from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from apdo.benchmark import ConfigMeasurement

FAILURE_CATEGORIES = (
    "pickling_failure",
    "worker_init_failure",
    "dataset_exception",
    "collator_exception",
    "worker_unexpected_exit",
    "resource_exhaustion",
    "unknown_multiprocessing_failure",
    "other",
)


@dataclass(frozen=True, slots=True)
class FailureDiagnostic:
    category: str
    hint: str | None = None


def classify_failure(
    error_type: str | None,
    error_message: str | None,
    *,
    num_workers: int,
) -> FailureDiagnostic:
    err_type = (error_type or "").strip()
    message = (error_message or "").strip()
    lower = f"{err_type}\n{message}".lower()

    if _is_resource_exhaustion(err_type, lower):
        if err_type == "MemoryLimitExceeded":
            hint = (
                "Observed memory growth exceeded max_ram_gb. Reduce max_workers or batch_size, "
                "or raise max_ram_gb if the host has sufficient memory."
            )
        else:
            hint = (
                "The process or a DataLoader worker hit a memory, pagefile, shared-memory, or "
                "file-descriptor limit. Reduce max_workers or batch_size, or free host resources."
            )
        return FailureDiagnostic("resource_exhaustion", hint)

    if _is_pickling_failure(err_type, lower):
        return FailureDiagnostic("pickling_failure", _pickling_hint(lower))

    if _is_worker_init_failure(err_type, lower):
        return FailureDiagnostic("worker_init_failure", _worker_init_hint(err_type, lower))

    if _is_collator_exception(lower):
        return FailureDiagnostic(
            "collator_exception",
            "An exception occurred in collate_fn while assembling a batch. Inspect the original "
            "exception and verify that collate_fn handles all samples returned by the dataset.",
        )

    if _is_dataset_exception(err_type, lower):
        return FailureDiagnostic(
            "dataset_exception",
            "An exception occurred while loading or transforming dataset samples. Inspect the "
            "original exception in __getitem__ or dataset transforms.",
        )

    if _is_worker_unexpected_exit(lower):
        return FailureDiagnostic(
            "worker_unexpected_exit",
            "A DataLoader worker process exited unexpectedly. This error alone does not identify "
            "the root cause (possible causes include a native crash, signal, worker startup "
            "error, or memory limit). Inspect worker stderr and compare with num_workers=0 to "
            "isolate multiprocessing effects.",
        )

    if num_workers > 0:
        return FailureDiagnostic(
            "unknown_multiprocessing_failure",
            "A multi-worker DataLoader trial failed with an unclassified error. Inspect the "
            "original exception and test with num_workers=0 to determine whether the failure is "
            "specific to multiprocessing.",
        )

    return FailureDiagnostic("other", None)


def multiworker_failure_warning(measurements: Sequence[ConfigMeasurement]) -> str | None:
    multiworker = [item for item in measurements if item.config.num_workers > 0]
    if not multiworker or any(item.succeeded for item in multiworker):
        return None
    diagnostics = [
        classify_failure(
            item.error_type,
            item.error_message,
            num_workers=item.config.num_workers,
        )
        for item in multiworker
    ]
    categories = tuple(dict.fromkeys(item.category for item in diagnostics))
    if categories == ("pickling_failure",):
        return (
            "All multi-worker configurations failed with a serialization (pickling) error under "
            "multiprocessing. Define the dataset, collate function, and worker_init_fn at module "
            'scope and protect the program entry point with if __name__ == "__main__":.'
        )
    if categories == ("worker_init_failure",):
        return (
            "All multi-worker configurations failed during worker initialization. Check the "
            'failure diagnostics, protect the entry point with if __name__ == "__main__":, '
            "and inspect worker_init_fn."
        )
    if categories == ("resource_exhaustion",):
        return (
            "All multi-worker configurations failed due to memory or OS resource limits. "
            "Reduce max_workers or batch_size, or adjust max_ram_gb if appropriate."
        )
    labels = ", ".join(categories)
    return (
        f"All {len(multiworker)} multi-worker configurations failed ({labels}); "
        "see failure diagnostics for the original exceptions."
    )


def _is_resource_exhaustion(err_type: str, lower: str) -> bool:
    if err_type in {"MemoryLimitExceeded", "MemoryError", "OutOfMemoryError"}:
        return True
    markers = (
        "out of memory",
        "cannot allocate memory",
        "paging file is too small",
        "error code: <1455>",
        "winerror 1455",
        "too many open files",
        "no space left on device",
        "insufficient shared memory",
        "/dev/shm",
        "bus error",
    )
    return any(marker in lower for marker in markers)


def _is_pickling_failure(err_type: str, lower: str) -> bool:
    if err_type in {"PicklingError", "UnpicklingError"}:
        return True
    if err_type == "AttributeError" and any(
        token in lower
        for token in ("can't pickle", "can't get local object", "can't get attribute")
    ):
        return True
    if err_type == "TypeError" and any(
        token in lower for token in ("cannot pickle", "can't pickle", "cannot serialize")
    ):
        return True
    return any(
        token in lower
        for token in (
            "picklingerror",
            "can't pickle",
            "cannot pickle",
            "can't get local object",
        )
    )


def _is_worker_init_failure(err_type: str, lower: str) -> bool:
    if err_type == "WorkerCleanupError":
        return True
    markers = (
        "bootstrapping phase",
        "freeze_support",
        "worker_init_fn",
        "init_fn(worker_id)",
    )
    return any(marker in lower for marker in markers)


def _is_collator_exception(lower: str) -> bool:
    markers = (
        "collate_fn",
        "default_collate",
        "collate.py",
        "in collate",
    )
    return any(marker in lower for marker in markers)


def _is_dataset_exception(err_type: str, lower: str) -> bool:
    if err_type == "DatasetError":
        return True
    markers = (
        "__getitem__",
        "in fetch",
        "self.dataset[",
    )
    return any(marker in lower for marker in markers)


def _is_worker_unexpected_exit(lower: str) -> bool:
    return "dataloader worker" in lower and any(
        token in lower for token in ("exited unexpectedly", "killed by signal", "died unexpectedly")
    )


def _pickling_hint(lower: str) -> str:
    subject = "an object required by the DataLoader"
    if "collate" in lower:
        subject = "the collate_fn"
    elif "worker_init" in lower:
        subject = "worker_init_fn"
    elif "dataset" in lower:
        subject = "the dataset or one of its transforms"
    elif "<lambda>" in lower:
        subject = "a lambda function required by the DataLoader"
    elif "<locals>" in lower:
        subject = "a local function or closure required by the DataLoader"
    return (
        f"A multiprocessing worker could not be started because {subject} is not serializable. "
        "Define the dataset, collate function, and worker initialization function at module scope "
        "(avoid local closures or lambdas) and protect the program entry point with "
        'if __name__ == "__main__":. Using num_workers=0 avoids serialization as a temporary '
        "diagnostic or workaround, though it disables parallel worker loading."
    )


def _worker_init_hint(err_type: str, lower: str) -> str:
    if err_type == "WorkerCleanupError":
        return (
            "Worker shutdown failed while cleaning up DataLoader worker processes. Inspect the "
            "original exception and verify that dataset or worker resources close cleanly."
        )
    if "bootstrapping phase" in lower or "freeze_support" in lower:
        return (
            "A multiprocessing worker failed during process bootstrap under 'spawn'. Protect the "
            'program entry point with if __name__ == "__main__": before calling optimize() or '
            "iterating a multi-worker DataLoader."
        )
    return (
        "A DataLoader worker failed during worker_init_fn execution. Inspect the original "
        "exception, ensure worker_init_fn is defined at module scope, and verify any resources "
        "initialized inside workers."
    )
