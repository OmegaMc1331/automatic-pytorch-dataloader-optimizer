from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import apdo
from apdo import LoaderConfig
from apdo.diagnostics import classify_failure, multiworker_failure_warning
from tests.helpers import make_failed_measurement, make_measurement, make_result


class _TopLevelDataset(Dataset):
    def __init__(self, size: int = 32) -> None:
        self.x = torch.arange(size * 4, dtype=torch.float32).reshape(size, 4)
        self.y = torch.zeros(size, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


class _TransformDataset(Dataset):
    def __init__(self, size: int, transform) -> None:
        self.x = torch.arange(size * 4, dtype=torch.float32).reshape(size, 4)
        self.y = torch.zeros(size, dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.transform(self.x[index]), self.y[index]


def _top_level_collate(batch):
    xs = torch.stack([item[0] for item in batch])
    ys = torch.stack([item[1] for item in batch])
    return xs, ys


def _top_level_worker_init(worker_id: int) -> None:
    _ = worker_id


def _failing_worker_init(worker_id: int) -> None:
    raise RuntimeError(f"worker_init_fn failed on worker {worker_id}")


def test_classify_failure_distinguishes_all_categories() -> None:
    pickling = classify_failure(
        "PicklingError",
        "Can't pickle local object <function get_loader.<locals>.collate_fn>",
        num_workers=2,
    )
    assert pickling.category == "pickling_failure"
    assert pickling.hint is not None
    assert "collate_fn" in pickling.hint
    assert 'if __name__ == "__main__":' in pickling.hint

    attr_pickling = classify_failure(
        "AttributeError",
        "Can't get local object 'main.<locals>.<lambda>'",
        num_workers=2,
    )
    assert attr_pickling.category == "pickling_failure"
    assert attr_pickling.hint is not None
    assert "lambda" in attr_pickling.hint.lower()

    bootstrap = classify_failure(
        "RuntimeError",
        "An attempt has been made to start a new process before the current process has "
        "finished its bootstrapping phase.",
        num_workers=2,
    )
    assert bootstrap.category == "worker_init_failure"
    assert bootstrap.hint is not None
    assert '__name__ == "__main__"' in bootstrap.hint

    worker_init = classify_failure(
        "RuntimeError",
        "Caught RuntimeError in DataLoader worker process 0.\n"
        "Original Traceback:\n  in _worker_loop\n    init_fn(worker_id)\n"
        "RuntimeError: boom",
        num_workers=2,
    )
    assert worker_init.category == "worker_init_failure"

    dataset_exc = classify_failure(
        "RuntimeError",
        "Caught ValueError in DataLoader worker process 0.\n"
        "Original Traceback:\n  in __getitem__\n    raise ValueError('bad sample')",
        num_workers=2,
    )
    assert dataset_exc.category == "dataset_exception"

    collator_exc = classify_failure(
        "RuntimeError",
        "Caught TypeError in DataLoader worker process 0.\n"
        "Original Traceback:\n  in default_collate\n    raise TypeError('stack mismatch')",
        num_workers=2,
    )
    assert collator_exc.category == "collator_exception"

    unexpected = classify_failure(
        "RuntimeError",
        "DataLoader worker (pid 12345) exited unexpectedly",
        num_workers=2,
    )
    assert unexpected.category == "worker_unexpected_exit"
    assert unexpected.hint is not None
    assert "does not identify the root cause" in unexpected.hint

    oom = classify_failure(
        "RuntimeError",
        "Couldn't open shared file mapping: paging file is too small, error code: <1455>",
        num_workers=2,
    )
    assert oom.category == "resource_exhaustion"

    mem_guard = classify_failure(
        "MemoryLimitExceeded", "observed memory exceeded max_ram_gb", num_workers=2
    )
    assert mem_guard.category == "resource_exhaustion"

    unknown_mp = classify_failure("RuntimeError", "something unexpected happened", num_workers=2)
    assert unknown_mp.category == "unknown_multiprocessing_failure"

    single_proc = classify_failure("RuntimeError", "something unexpected happened", num_workers=0)
    assert single_proc.category == "other"
    assert single_proc.hint is None


def test_real_spawn_unpicklable_local_collate_surfaces_diagnostics_and_falls_back(
    tmp_path: Path,
) -> None:
    def local_collate(batch):
        xs = torch.stack([item[0] for item in batch])
        ys = torch.stack([item[1] for item in batch])
        return xs, ys

    dataset = TensorDataset(torch.randn(32, 4), torch.zeros(32))

    def factory(config: LoaderConfig) -> DataLoader:
        kwargs = config.to_dataloader_kwargs()
        if config.num_workers > 0:
            kwargs["multiprocessing_context"] = mp.get_context("spawn")
        return DataLoader(dataset, batch_size=8, collate_fn=local_collate, **kwargs)

    result = apdo.optimize(
        dataloader_factory=factory,
        device="cpu",
        max_workers=1,
        max_batches=4,
        warmup_runs=1,
        rounds=2,
        validation=False,
        seed=42,
    )

    assert result.best_config == LoaderConfig(num_workers=0, pin_memory=False)
    payload = result.to_dict()
    assert payload["schema_version"] == 5
    assert len(payload["failures"]) == 1
    failure = payload["failures"][0]
    assert failure["category"] == "pickling_failure"
    assert failure["error_type"] in {"PicklingError", "AttributeError"}
    assert "local_collate" in failure["error_message"]
    assert failure["hint"] is not None

    summary = result.summary()
    assert "Failure diagnostics" in summary
    assert "[pickling_failure]" in summary
    assert "local_collate" in summary
    assert "hint:" in summary
    assert any("serialization (pickling)" in warning for warning in result.warnings)

    html_path = tmp_path / "spawn_failure.html"
    json_path = tmp_path / "spawn_failure.json"
    result.to_html(html_path)
    result.to_json(json_path)
    rendered = html_path.read_text(encoding="utf-8")
    assert "pickling_failure" in rendered
    assert "Hint:" in rendered
    assert json.loads(json_path.read_text(encoding="utf-8"))["failures"][0]["category"] == (
        "pickling_failure"
    )


def test_real_spawn_unpicklable_dataset_transform_is_diagnosed() -> None:
    dataset = _TransformDataset(32, transform=lambda tensor: tensor + 1.0)

    def factory(config: LoaderConfig) -> DataLoader:
        kwargs = config.to_dataloader_kwargs()
        if config.num_workers > 0:
            kwargs["multiprocessing_context"] = mp.get_context("spawn")
        return DataLoader(dataset, batch_size=8, **kwargs)

    result = apdo.optimize(
        dataloader_factory=factory,
        device="cpu",
        max_workers=1,
        max_batches=4,
        warmup_runs=1,
        rounds=2,
        validation=False,
        seed=42,
    )

    assert result.best_config == LoaderConfig(num_workers=0, pin_memory=False)
    failures = result.to_dict()["failures"]
    assert failures
    assert all(item["category"] == "pickling_failure" for item in failures)
    assert any("lambda" in (item["error_message"] or "").lower() for item in failures)


def test_real_spawn_top_level_callables_succeed() -> None:
    def factory(config: LoaderConfig) -> DataLoader:
        kwargs = config.to_dataloader_kwargs()
        if config.num_workers > 0:
            kwargs["multiprocessing_context"] = mp.get_context("spawn")
        return DataLoader(
            _TopLevelDataset(32),
            batch_size=8,
            collate_fn=_top_level_collate,
            worker_init_fn=_top_level_worker_init,
            **kwargs,
        )

    result = apdo.optimize(
        dataloader_factory=factory,
        device="cpu",
        max_workers=1,
        max_batches=4,
        warmup_runs=1,
        rounds=2,
        validation=False,
        seed=42,
    )

    assert result.to_dict()["failures"] == []
    assert any(item.config.num_workers == 1 and item.succeeded for item in result.measurements)


def test_real_spawn_worker_init_failure_is_not_misclassified_as_pickling() -> None:
    def factory(config: LoaderConfig) -> DataLoader:
        kwargs = config.to_dataloader_kwargs()
        if config.num_workers > 0:
            kwargs["multiprocessing_context"] = mp.get_context("spawn")
        return DataLoader(
            _TopLevelDataset(32),
            batch_size=8,
            worker_init_fn=_failing_worker_init,
            **kwargs,
        )

    result = apdo.optimize(
        dataloader_factory=factory,
        device="cpu",
        max_workers=1,
        max_batches=4,
        warmup_runs=1,
        rounds=2,
        validation=False,
        seed=42,
    )

    assert result.best_config == LoaderConfig(num_workers=0, pin_memory=False)
    failures = result.to_dict()["failures"]
    assert failures
    assert failures[0]["category"] == "worker_init_failure"
    assert "worker_init_fn failed" in failures[0]["error_message"]
    assert failures[0]["category"] != "pickling_failure"


def test_report_escapes_malicious_failure_text_and_preserves_original_error(
    tmp_path: Path,
) -> None:
    base = LoaderConfig()
    failed = make_failed_measurement(
        LoaderConfig(num_workers=2),
        "Can't pickle local object <script>alert(1)</script>",
    )
    measurements = (
        make_measurement(base, (100.0, 101.0, 100.0)),
        failed,
    )
    warning = multiworker_failure_warning(measurements)
    assert warning is not None
    result = make_result(measurements, base, base, warnings=(warning,))

    payload = result.to_dict()
    assert payload["failures"][0]["error_message"] == (
        "Can't pickle local object <script>alert(1)</script>"
    )
    assert payload["failures"][0]["category"] == "pickling_failure"

    html_path = tmp_path / "escaped.html"
    result.to_html(html_path)
    rendered = html_path.read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script" not in rendered.lower()
