from __future__ import annotations

from typing import Any

from apdo.errors import ConfigurationError, UnsupportedIntegrationError
from apdo.loader import initial_loader_config
from apdo.optimizer import optimize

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

    trainer = getattr(datamodule, "trainer", None)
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
        ]
    )
    warnings.extend(isolation.risks)

    context = compose_cache_identity_context(
        cache_identity_context,
        {
            "integration": "lightning",
            "integration_protocol": "1",
            "framework_version": framework_version,
            "datamodule": _type_name(datamodule),
            "trainer": _type_name(trainer),
            "trainer_strategy": _type_name(getattr(trainer, "strategy", None)),
            "loader_dataset": _type_name(loader.dataset),
            "loader_batch_size": loader.batch_size,
            "loader_drop_last": loader.drop_last,
            "loader_sampler": _type_name(loader.sampler),
            "loader_isolation": isolation.status,
        },
    )
    result = optimize(
        dataloader=loader,
        sample_count_fn=sample_count_fn,
        cache_identity_context=context,
        **optimize_kwargs,
    )
    recommended = result.best_config
    payload = integration_payload(
        framework="lightning",
        framework_version=framework_version,
        original_loader_config=original_config,
        recommended_loader_config=recommended,
        compatibility_status="verified" if isolation.status == "verified" else "partial",
        application_status="manual",
        proposed_changes=loader_changes(original_config, recommended),
        shared_settings=("batch_size", "drop_last", "dataset", "sampler", "collate_fn"),
        unmodified_settings=LIGHTNING_UNMODIFIED_SETTINGS,
        warnings=tuple(dict.fromkeys(warnings)),
        details={
            "datamodule_class": _type_name(datamodule),
            "trainer_attached": trainer is not None,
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
        application_status="manual",
    )


def _type_name(value: Any) -> str | None:
    if value is None:
        return None
    return f"{type(value).__module__}.{type(value).__qualname__}"
