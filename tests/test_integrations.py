from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from apdo.config import LoaderConfig
from apdo.errors import IntegrationError, UnsupportedIntegrationError
from apdo.integrations._compat import (
    IntegrationResult,
    detect_distributed,
    loader_changes,
    validate_standard_loader,
)
from apdo.integrations.transformers import (
    _config_from_training_arguments,
    _training_argument_updates,
)
from tests.helpers import make_measurement, make_result


class _IterableBatchSampler:
    def __iter__(self):
        yield [0, 1]

    def __len__(self) -> int:
        return 1


def test_loader_changes_reports_only_changed_fields() -> None:
    changes = loader_changes(
        LoaderConfig(num_workers=0, pin_memory=False),
        LoaderConfig(num_workers=2, pin_memory=True),
        prefix={"num_workers": "dataloader_num_workers"},
    )

    assert changes == [
        {"setting": "dataloader_num_workers", "original": 0, "recommended": 2},
        {"setting": "pin_memory", "original": False, "recommended": True},
        {"setting": "prefetch_factor", "original": None, "recommended": 2},
    ]


def test_detect_distributed_rejects_multi_process_environment(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")

    reason = detect_distributed()

    assert reason is not None
    assert "WORLD_SIZE=2" in reason


def test_validate_standard_loader_rejects_custom_batch_sampler() -> None:
    dataset = TensorDataset(torch.arange(8))
    loader = DataLoader(dataset, batch_sampler=_IterableBatchSampler())

    with pytest.raises(UnsupportedIntegrationError, match="custom batch samplers"):
        validate_standard_loader(loader, framework="Test")


def test_validate_standard_loader_rejects_distributed_sampler() -> None:
    dataset = TensorDataset(torch.arange(8))
    sampler = DistributedSampler(dataset, num_replicas=2, rank=0)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)

    with pytest.raises(UnsupportedIntegrationError, match="DistributedSampler"):
        validate_standard_loader(loader, framework="Test")


def test_validate_standard_loader_accepts_standard_loader() -> None:
    dataset = TensorDataset(torch.arange(8))
    loader = DataLoader(dataset, batch_size=2, num_workers=0)

    template = validate_standard_loader(loader, framework="Test")

    assert template.batch_size == 2
    assert template.expected_batches() == 4


def test_training_argument_mapping_respects_supported_fields() -> None:
    args = SimpleNamespace(
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        dataloader_prefetch_factor=None,
        dataloader_persistent_workers=False,
    )
    recommended = LoaderConfig(
        num_workers=2,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    updates = _training_argument_updates(args, recommended, {"num_workers", "pin_memory"})

    assert updates == {"dataloader_num_workers": 2, "dataloader_pin_memory": True}
    assert _config_from_training_arguments(args) == LoaderConfig()


def test_integration_result_delegates_core_result() -> None:
    config = LoaderConfig()
    core = make_result((make_measurement(config, (100.0, 100.0, 100.0)),), config, config)
    wrapped = IntegrationResult(
        optimization=core,
        framework="test",
        framework_version="1",
        original_loader_config=LoaderConfig(),
        recommended_loader_config=LoaderConfig(),
        compatibility_status="verified",
        application_status="manual",
    )

    assert wrapped.best_config == core.best_config
    assert wrapped.summary() == core.summary()
    assert wrapped.to_dict() == core.to_dict()


def test_integration_errors_are_public() -> None:
    from apdo import IntegrationError as PublicIntegrationError
    from apdo import IntegrationUnavailableError, UnsupportedIntegrationError

    assert PublicIntegrationError is IntegrationError
    assert issubclass(IntegrationUnavailableError, ImportError)
    assert issubclass(UnsupportedIntegrationError, ValueError)
