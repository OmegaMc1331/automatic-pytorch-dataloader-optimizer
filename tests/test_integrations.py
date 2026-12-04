from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import apdo.integrations.transformers as transformers_integration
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
    optimize_training_arguments,
)
from tests.helpers import make_measurement, make_result, make_validation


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


def _training_arguments(tmp_path, **overrides):
    transformers = pytest.importorskip("transformers")
    values = {
        "output_dir": str(tmp_path),
        "use_cpu": True,
        "report_to": [],
        "per_device_train_batch_size": 8,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,
        "remove_unused_columns": False,
        "save_strategy": "no",
        "logging_steps": 1,
        "disable_tqdm": True,
    }
    values.update(overrides)
    return transformers.TrainingArguments(**values)


class _CollatorDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        self.rows = [
            {
                "input_ids": torch.tensor([index % 8 + 1]),
                "labels": torch.tensor([index % 8 + 1]),
            }
            for index in range(32)
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.rows[index]


def _text_loader(*, batch_size=8, shuffle=True, num_workers=0):
    from transformers import default_data_collator

    return DataLoader(
        _CollatorDataset(),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=default_data_collator,
    )


def test_transformers_rejects_batch_size_mismatch_before_benchmarking(tmp_path) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader(batch_size=4)

    with pytest.raises(UnsupportedIntegrationError, match="batch size mismatch"):
        optimize_training_arguments(args, loader, validation=False, rounds=2)


def test_transformers_rejects_sampler_mismatch_before_benchmarking(tmp_path) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader(batch_size=8, shuffle=False)

    with pytest.raises(UnsupportedIntegrationError, match="sampler mismatch"):
        optimize_training_arguments(args, loader, validation=False, rounds=2)


def test_transformers_rejects_loader_argument_mismatch_before_benchmarking(
    tmp_path, monkeypatch
) -> None:
    args = _training_arguments(tmp_path, dataloader_num_workers=2)
    loader = _text_loader(num_workers=0)

    def unexpected_optimize(**kwargs):
        raise AssertionError("optimization must not start after an alignment mismatch")

    monkeypatch.setattr(transformers_integration, "optimize", unexpected_optimize)

    with pytest.raises(UnsupportedIntegrationError, match="dataloader_num_workers mismatch"):
        optimize_training_arguments(args, loader, validation=False, rounds=2)


def test_transformers_rejects_training_scope(tmp_path) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader()

    with pytest.raises(UnsupportedIntegrationError, match="behavior only"):
        optimize_training_arguments(
            args,
            loader,
            mode="training",
            training_step_factory=lambda value: value,
        )


def _install_recommendation(monkeypatch, config: LoaderConfig) -> None:
    def fake_optimize(**kwargs):
        del kwargs
        return make_result(
            (make_measurement(config, (100.0, 100.0, 100.0)),),
            config,
            config,
        )

    monkeypatch.setattr(transformers_integration, "optimize", fake_optimize)


def test_transformers_no_change_returns_original_arguments(tmp_path, monkeypatch) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader()
    _install_recommendation(monkeypatch, LoaderConfig())

    result = optimize_training_arguments(
        args,
        loader,
        device="cpu",
        rounds=2,
        validation=False,
        max_batches=2,
        max_workers=1,
    )

    assert result.best_config == result.original_loader_config
    assert result.training_argument_updates == {}
    assert result.application_status == "no_changes"
    assert result.build_training_arguments() is args
    assert args.dataloader_num_workers == 0


def test_transformers_applies_only_confirmed_changed_normalized_fields(
    tmp_path, monkeypatch
) -> None:
    args = _training_arguments(tmp_path, dataloader_num_workers=2)
    loader = _text_loader(num_workers=2)
    recommended = LoaderConfig()
    confirmed = make_validation(
        baseline=LoaderConfig(num_workers=2, prefetch_factor=2),
        candidate=recommended,
    )

    def fake_optimize(**kwargs):
        del kwargs
        return make_result(
            (make_measurement(recommended, (100.0, 100.0, 100.0)),),
            recommended,
            recommended,
            validation=confirmed,
        )

    monkeypatch.setattr(transformers_integration, "optimize", fake_optimize)

    result = optimize_training_arguments(
        args,
        loader,
        device="cpu",
        rounds=2,
        validation=False,
        max_batches=2,
        max_workers=1,
    )

    built = result.build_training_arguments()
    assert args.dataloader_num_workers == 2
    assert built is not args
    assert built.dataloader_num_workers == 0
    assert built.dataloader_prefetch_factor is None
    assert result.application_status == "manual"
    assert "dataloader_pin_memory" not in result.training_argument_updates


def test_transformers_does_not_apply_unconfirmed_recommendation(tmp_path, monkeypatch) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader()
    recommended = LoaderConfig(num_workers=2, pin_memory=True)
    unconfirmed = make_validation(
        candidate=recommended,
        gains=(0.01,) * 10,
        min_improvement=0.05,
    )

    def fake_optimize(**kwargs):
        del kwargs
        return make_result(
            (make_measurement(recommended, (100.0, 100.0, 100.0)),),
            recommended,
            recommended,
            validation=unconfirmed,
        )

    monkeypatch.setattr(transformers_integration, "optimize", fake_optimize)

    result = optimize_training_arguments(
        args,
        loader,
        device="cpu",
        rounds=2,
        validation=False,
        max_batches=2,
        max_workers=1,
    )

    assert result.application_status == "not_applied"
    assert result.training_argument_updates == {}
    assert result.build_training_arguments() is args
    assert any("did not confirm" in item for item in result.integration_warnings)


def test_transformers_pipeline_contract_is_user_asserted(tmp_path, monkeypatch) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader()
    _install_recommendation(monkeypatch, LoaderConfig())

    result = optimize_training_arguments(
        args,
        loader,
        device="cpu",
        rounds=2,
        validation=False,
        max_batches=2,
        max_workers=1,
        pipeline_contract={
            "batch_size": 8,
            "drop_last": False,
            "sampler_class": "RandomSampler",
            "dataset_length": 32,
            "shuffle": True,
            "remove_unused_columns": False,
            "dynamic_padding": True,
        },
    )

    fidelity = result.optimization.integration["pipeline_fidelity"]
    assert fidelity["status"] == "user_asserted"
    assert any("dynamic padding" in item for item in fidelity["unverified"])


def test_transformers_pipeline_contract_mismatch_is_rejected(tmp_path) -> None:
    args = _training_arguments(tmp_path)
    loader = _text_loader()

    with pytest.raises(UnsupportedIntegrationError, match="pipeline_contract"):
        optimize_training_arguments(
            args,
            loader,
            pipeline_contract={"batch_size": 4},
        )


def test_lightning_rejects_training_scope() -> None:
    from apdo.integrations.lightning import optimize_datamodule

    pytest.importorskip("lightning")
    datamodule = SimpleNamespace(
        train_dataloader=lambda: DataLoader(TensorDataset(torch.arange(8)))
    )

    with pytest.raises(UnsupportedIntegrationError, match="behavior only"):
        optimize_datamodule(
            datamodule,
            mode="training",
            training_step_factory=lambda value: value,
        )


def test_lightning_rejects_active_trainer() -> None:
    from apdo.integrations.lightning import optimize_datamodule

    pytest.importorskip("lightning")
    trainer = SimpleNamespace(training=True, use_distributed_sampler=False)
    datamodule = SimpleNamespace(
        trainer=trainer,
        train_dataloader=lambda: DataLoader(TensorDataset(torch.arange(8))),
    )

    with pytest.raises(UnsupportedIntegrationError, match="active"):
        optimize_datamodule(datamodule)


def test_lightning_requires_explicit_datamodule_preparation() -> None:
    from apdo.integrations.lightning import optimize_datamodule

    pytest.importorskip("lightning")

    class UnpreparedDataModule:
        def setup(self, stage=None) -> None:
            pass

        def train_dataloader(self):
            return DataLoader(TensorDataset(torch.arange(8)))

    with pytest.raises(UnsupportedIntegrationError, match="setup"):
        optimize_datamodule(UnpreparedDataModule())


def test_integration_result_records_runtime_application() -> None:
    config = LoaderConfig()
    core = make_result((make_measurement(config, (100.0, 100.0, 100.0)),), config, config)
    wrapped = IntegrationResult(
        optimization=core,
        framework="test",
        framework_version="1",
        original_loader_config=config,
        recommended_loader_config=config,
        compatibility_status="verified",
        application_status="manual",
    )

    updated = wrapped.record_runtime_application(
        status="runtime_verified",
        evidence={"observed_num_workers": 0},
    )

    assert updated.application_status == "runtime_verified"
    assert updated.optimization.integration["application_status"] == "runtime_verified"
    assert updated.optimization.integration["runtime_application"]["status"] == "runtime_verified"
    assert wrapped.application_status == "manual"
