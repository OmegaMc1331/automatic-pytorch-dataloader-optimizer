from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from apdo.errors import ConfigurationError, UnsupportedIntegrationError
from apdo.loader import initial_loader_config
from apdo.optimizer import optimize
from apdo.profiler import ProfileResult, profile

from ._compat import (
    IntegrationResult,
    attach_integration,
    compose_cache_identity_context,
    detect_distributed,
    integration_payload,
    loader_changes,
    optional_import,
    require_version,
    validate_standard_loader,
)

LIGHTNING_MINIMUM = "2.6.6"
LIGHTNING_MAXIMUM_EXCLUSIVE = "2.7"
LIGHTNING_UNMODIFIED_SETTINGS = (
    "model",
    "optimizer",
    "lr_scheduler",
    "precision",
    "strategy",
    "devices",
    "callbacks",
    "logger",
)


def optimize_datamodule(
    datamodule: Any,
    *,
    sample_count_fn: Any = None,
    cache_identity_context: Any = None,
    datamodule_prepared: bool = False,
    **optimize_kwargs: Any,
) -> IntegrationResult:
    lightning = optional_import("lightning", extra="lightning", feature="Lightning integration")
    framework_version = require_version(
        "lightning",
        minimum=LIGHTNING_MINIMUM,
        maximum_exclusive=LIGHTNING_MAXIMUM_EXCLUSIVE,
        feature="Lightning integration",
    )
    del lightning
    if not hasattr(datamodule, "train_dataloader") or not callable(datamodule.train_dataloader):
        raise UnsupportedIntegrationError(
            "optimize_datamodule requires a LightningDataModule-like object with a callable "
            "train_dataloader()"
        )
    for reserved in ("dataset", "dataloader", "dataloader_factory"):
        if reserved in optimize_kwargs:
            raise ConfigurationError(
                f"{reserved} is controlled by the Lightning adapter and must not be supplied"
            )
    _reject_training_scope(optimize_kwargs)

    trainer = getattr(datamodule, "trainer", None)
    if _trainer_active(trainer):
        raise UnsupportedIntegrationError(
            "Lightning integration cannot measure a DataModule while Trainer.fit, validate, "
            "test, or predict is active; stop training and optimize before the next fit"
        )
    if trainer is not None and bool(getattr(trainer, "use_distributed_sampler", False)):
        raise UnsupportedIntegrationError(
            "Lightning Trainer.use_distributed_sampler=True can replace the measured sampler; "
            "set use_distributed_sampler=False or apply the recommendation after fit"
        )
    if trainer is None and not datamodule_prepared and "setup" in type(datamodule).__dict__:
        raise UnsupportedIntegrationError(
            "The DataModule defines setup() but is not attached to a Trainer and was not "
            "declared prepared. Call datamodule.setup('fit') yourself or pass "
            "datamodule_prepared=True after explicit preparation."
        )
    distributed = detect_distributed(trainer=trainer)
    if distributed is not None:
        raise UnsupportedIntegrationError(
            f"Lightning integration supports one process and one device only: {distributed}"
        )
    try:
        loader = datamodule.train_dataloader()
    except Exception as exc:
        raise UnsupportedIntegrationError(
            f"datamodule.train_dataloader() failed: {type(exc).__name__}: {exc}"
        ) from exc
    template = validate_standard_loader(
        loader,
        framework="Lightning",
        sample_count_fn=sample_count_fn,
    )
    original_config = initial_loader_config(loader)
    isolation = template.isolation_info()
    warnings = list(
        [
            "APDO measured only the DataLoader returned by train_dataloader(); it did not "
            "call Trainer.fit and did not measure the model or Lightning training loop.",
            "The DataModule was not modified. Apply the recommendation by returning "
            "result.build_dataloader() from train_dataloader() or by applying "
            "result.best_config to your own loader construction.",
            "Only train_dataloader() is in scope; validation, test, and predict loaders are "
            "not measured or updated.",
            "Lightning may wrap the loader, replace its sampler, inject callbacks, or move "
            "batches to the device; these runtime effects were not verified.",
        ]
    )
    warnings.extend(isolation.risks)

    context = compose_cache_identity_context(
        cache_identity_context,
        {
            "integration": "lightning",
            "integration_protocol": "2",
            "framework_version": framework_version,
            "datamodule": _type_name(datamodule),
            "datamodule_prepared": bool(datamodule_prepared),
            "trainer": _type_name(trainer),
            "trainer_strategy": _type_name(getattr(trainer, "strategy", None)),
            "trainer_use_distributed_sampler": getattr(trainer, "use_distributed_sampler", None),
            "loader_dataset": _type_name(loader.dataset),
            "loader_dataset_length": _dataset_length(loader.dataset),
            "loader_batch_size": loader.batch_size,
            "loader_drop_last": loader.drop_last,
            "loader_sampler": _type_name(loader.sampler),
            "loader_sampler_generator": _type_name(getattr(loader.sampler, "generator", None)),
            "loader_collate_fn": _callable_name(loader.collate_fn),
            "loader_isolation": isolation.status,
            "application_scope": "loader_only",
            "evaluation_scope": "train_loader_only",
        },
    )
    result = optimize(
        dataloader=loader,
        sample_count_fn=sample_count_fn,
        cache_identity_context=context,
        **optimize_kwargs,
    )
    recommended = result.best_config
    changes = loader_changes(original_config, recommended)
    application_status = "no_changes" if not changes else "manual"
    payload = integration_payload(
        framework="lightning",
        framework_version=framework_version,
        original_loader_config=original_config,
        recommended_loader_config=recommended,
        compatibility_status="verified" if isolation.status == "verified" else "partial",
        application_status=application_status,
        proposed_changes=changes,
        shared_settings=("batch_size", "drop_last", "dataset", "sampler", "collate_fn"),
        unmodified_settings=LIGHTNING_UNMODIFIED_SETTINGS,
        warnings=tuple(dict.fromkeys(warnings)),
        baseline_alignment={
            "status": "not_applicable",
            "fields": {
                "datamodule_prepared": bool(datamodule_prepared),
                "trainer_attached": trainer is not None,
                "use_distributed_sampler": getattr(trainer, "use_distributed_sampler", None),
            },
            "normalizations": [],
            "mismatches": [],
        },
        pipeline_fidelity={
            "status": "structural_only",
            "verified": [
                "loader batch size",
                "loader drop_last",
                "loader sampler class",
                "loader configuration applied through build_dataloader()",
            ],
            "unverified": [
                "Lightning Trainer loader wrapping",
                "Lightning sampler replacement",
                "dataset identity and content",
                "collate_fn behavior",
                "dynamic padding semantics",
                "validation, test, and predict loaders",
                "callbacks that mutate batches or loaders",
                "device transfer behavior",
            ],
            "mismatches": [],
        },
        unsupported_features=(
            "distributed or multi-device training",
            "custom batch samplers",
            "IterableDataset streaming",
            "validation, test, and predict loaders",
            "active Trainer lifecycle",
            "Trainer.use_distributed_sampler=True",
        ),
        evaluation_scope="train_loader_only",
        details={
            "datamodule_class": _type_name(datamodule),
            "trainer_attached": trainer is not None,
            "datamodule_prepared": bool(datamodule_prepared),
            "loader_isolation": isolation.to_dict(),
        },
    )
    optimized = attach_integration(result, payload)
    return IntegrationResult(
        optimization=optimized,
        framework="lightning",
        framework_version=framework_version,
        original_loader_config=original_config,
        recommended_loader_config=recommended,
        compatibility_status=str(payload["compatibility_status"]),
        application_status=application_status,
    )


def profile_datamodule(
    datamodule: Any,
    *,
    sample_count_fn: Any = None,
    datamodule_prepared: bool = False,
    **profile_kwargs: Any,
) -> ProfileResult:
    optional_import("lightning", extra="lightning", feature="Lightning integration")
    framework_version = require_version(
        "lightning",
        minimum=LIGHTNING_MINIMUM,
        maximum_exclusive=LIGHTNING_MAXIMUM_EXCLUSIVE,
        feature="Lightning integration",
    )
    if not hasattr(datamodule, "train_dataloader") or not callable(datamodule.train_dataloader):
        raise UnsupportedIntegrationError(
            "profile_datamodule requires a LightningDataModule-like object with a callable "
            "train_dataloader()"
        )
    for reserved in ("dataset", "dataloader", "dataloader_factory"):
        if reserved in profile_kwargs:
            raise ConfigurationError(
                f"{reserved} is controlled by the Lightning adapter and must not be supplied"
            )
    _reject_training_scope(profile_kwargs)
    trainer = getattr(datamodule, "trainer", None)
    if _trainer_active(trainer):
        raise UnsupportedIntegrationError(
            "Lightning integration cannot profile a DataModule while Trainer.fit, validate, "
            "test, or predict is active"
        )
    if trainer is None and not datamodule_prepared and "setup" in type(datamodule).__dict__:
        raise UnsupportedIntegrationError(
            "The DataModule defines setup() but is not attached to a Trainer and was not "
            "declared prepared. Call datamodule.setup('fit') yourself or pass "
            "datamodule_prepared=True after explicit preparation."
        )
    distributed = detect_distributed(trainer=trainer)
    if distributed is not None:
        raise UnsupportedIntegrationError(
            f"Lightning integration supports one process and one device only: {distributed}"
        )
    try:
        loader = datamodule.train_dataloader()
    except Exception as exc:
        raise UnsupportedIntegrationError(
            f"datamodule.train_dataloader() failed: {type(exc).__name__}: {exc}"
        ) from exc
    validate_standard_loader(loader, framework="Lightning", sample_count_fn=sample_count_fn)
    meta = {
        "framework": "lightning",
        "framework_version": framework_version,
        "measurement_scope": "loader_only",
        "unmodified_settings": list(LIGHTNING_UNMODIFIED_SETTINGS),
        "note": (
            "Loader-only DataModule profile; does not execute LightningModule.training_step "
            "or measure Trainer.fit end-to-end training."
        ),
    }
    return profile(
        dataloader=loader,
        sample_count_fn=sample_count_fn,
        integration=meta,
        **profile_kwargs,
    )


def _reject_training_scope(optimize_kwargs: Mapping[str, Any]) -> None:
    mode = optimize_kwargs.get("mode", "loader")
    factory = optimize_kwargs.get("training_step_factory")
    if mode != "loader" or factory is not None:
        raise UnsupportedIntegrationError(
            "Lightning integration measures DataLoader behavior only; mode='training' and "
            "training_step_factory are not supported. Use the core apdo.optimize API outside "
            "the integration when end-to-end training measurement is required."
        )


def _trainer_active(trainer: Any) -> bool:
    if trainer is None:
        return False
    if bool(getattr(trainer, "training", False)):
        return True
    state = getattr(trainer, "state", None)
    status = str(getattr(state, "status", "")).lower()
    return any(
        token in status
        for token in (
            "running",
            "initializing",
            "sanity_checking",
            "validating",
            "testing",
            "predicting",
            "tuning",
        )
    )


def _dataset_length(dataset: Any) -> int | None:
    try:
        return len(dataset)
    except Exception:
        return None


def _callable_name(value: Any) -> str | None:
    if value is None:
        return None
    name = getattr(value, "__name__", None)
    if isinstance(name, str):
        return name
    return _type_name(value)


def _type_name(value: Any) -> str | None:
    if value is None:
        return None
    return f"{type(value).__module__}.{type(value).__qualname__}"
