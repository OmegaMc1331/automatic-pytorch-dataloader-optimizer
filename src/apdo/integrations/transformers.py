from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError, IntegrationError, UnsupportedIntegrationError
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

TRANSFORMERS_MINIMUM = "5.14"
TRANSFORMERS_MAXIMUM_EXCLUSIVE = "5.15"
DATALOADER_ARGUMENT_FIELDS = {
    "num_workers": "dataloader_num_workers",
    "pin_memory": "dataloader_pin_memory",
    "prefetch_factor": "dataloader_prefetch_factor",
    "persistent_workers": "dataloader_persistent_workers",
}
TRANSFORMERS_UNMODIFIED_SETTINGS = (
    "model",
    "optimizer",
    "lr_scheduler",
    "precision",
    "device",
    "seed",
    "gradient_accumulation_steps",
    "max_steps",
)


@dataclass(frozen=True, slots=True)
class TransformersOptimizationResult(IntegrationResult):
    training_args: Any = None
    training_argument_updates: Mapping[str, Any] = field(default_factory=dict)

    def build_training_arguments(self) -> Any:
        if self.training_args is None:
            raise IntegrationError("no TrainingArguments instance is attached to this result")
        try:
            return replace(self.training_args, **dict(self.training_argument_updates))
        except Exception as exc:
            raise IntegrationError(
                f"could not rebuild TrainingArguments: {type(exc).__name__}: {exc}"
            ) from exc


def optimize_training_arguments(
    training_args: Any,
    dataloader: Any,
    *,
    sample_count_fn: Any = None,
    cache_identity_context: Any = None,
    **optimize_kwargs: Any,
) -> TransformersOptimizationResult:
    transformers = optional_import(
        "transformers", extra="transformers", feature="Transformers integration"
    )
    framework_version = require_version(
        "transformers",
        minimum=TRANSFORMERS_MINIMUM,
        maximum_exclusive=TRANSFORMERS_MAXIMUM_EXCLUSIVE,
        feature="Transformers integration",
    )
    training_arguments_type = getattr(transformers, "TrainingArguments", None)
    if training_arguments_type is None or not isinstance(training_args, training_arguments_type):
        raise UnsupportedIntegrationError(
            "optimize_training_arguments requires a transformers.TrainingArguments instance"
        )
    for reserved in ("dataset", "dataloader", "dataloader_factory"):
        if reserved in optimize_kwargs:
            raise ConfigurationError(
                f"{reserved} is controlled by the Transformers adapter and must not be supplied"
            )
    distributed = detect_distributed(training_args=training_args)
    if distributed is not None:
        raise UnsupportedIntegrationError(
            f"Transformers integration supports one process and one device only: {distributed}"
        )
    template = validate_standard_loader(
        dataloader,
        framework="Transformers",
        sample_count_fn=sample_count_fn,
    )
    original_config = initial_loader_config(dataloader)
    isolation = template.isolation_info()
    supported_fields = {
        field_name
        for field_name in DATALOADER_ARGUMENT_FIELDS
        if hasattr(training_args, DATALOADER_ARGUMENT_FIELDS[field_name])
    }
    missing_fields = sorted(set(DATALOADER_ARGUMENT_FIELDS) - supported_fields)
    warnings = list(
        [
            "APDO measured only the supplied DataLoader; it did not create a Trainer, run "
            "training, or measure model, optimizer, scheduler, or precision behavior.",
            "TrainingArguments are not modified in place. Call "
            "result.build_training_arguments() and pass the returned object to Trainer.",
        ]
    )
    warnings.extend(isolation.risks)
    argument_config = _config_from_training_arguments(training_args)
    if argument_config != original_config:
        warnings.append(
            "The supplied DataLoader settings differ from TrainingArguments; APDO applied "
            "the measured DataLoader as the baseline and will update only supported "
            "dataloader_* fields."
        )
    if missing_fields:
        warnings.append(
            "The installed transformers version has no TrainingArguments field for: "
            + ", ".join(missing_fields)
        )

    context = compose_cache_identity_context(
        cache_identity_context,
        {
            "integration": "transformers",
            "integration_protocol": "1",
            "framework_version": framework_version,
            "training_arguments": _type_name(training_args),
            "loader_dataset": _type_name(dataloader.dataset),
            "loader_batch_size": dataloader.batch_size,
            "loader_drop_last": dataloader.drop_last,
            "loader_sampler": _type_name(dataloader.sampler),
            "loader_isolation": isolation.status,
            "dataloader_drop_last": getattr(training_args, "dataloader_drop_last", None),
            "dataloader_shuffle": getattr(training_args, "dataloader_shuffle", None),
            "use_cpu": getattr(training_args, "use_cpu", None),
            "fp16": getattr(training_args, "fp16", None),
            "bf16": getattr(training_args, "bf16", None),
            "gradient_accumulation_steps": getattr(
                training_args, "gradient_accumulation_steps", None
            ),
        },
    )
    result = optimize(
        dataloader=dataloader,
        sample_count_fn=sample_count_fn,
        cache_identity_context=context,
        **optimize_kwargs,
    )
    recommended = result.best_config
    updates = _training_argument_updates(training_args, recommended, supported_fields)
    changes = [
        {
            "setting": DATALOADER_ARGUMENT_FIELDS[change["setting"]],
            "original": change["original"],
            "recommended": change["recommended"],
        }
        for change in loader_changes(original_config, recommended)
        if change["setting"] in supported_fields
    ]
    compatibility = (
        "verified" if isolation.status == "verified" and not missing_fields else "partial"
    )
    payload = integration_payload(
        framework="transformers",
        framework_version=framework_version,
        original_loader_config=original_config,
        recommended_loader_config=recommended,
        compatibility_status=compatibility,
        application_status="manual",
        proposed_changes=changes,
        shared_settings=(
            "batch_size",
            "dataset",
            "sampler",
            "collate_fn",
            "dataloader_drop_last",
        ),
        unmodified_settings=TRANSFORMERS_UNMODIFIED_SETTINGS,
        warnings=tuple(dict.fromkeys(warnings)),
        framework_arguments={
            "original": _training_argument_values(training_args, supported_fields),
            "recommended": dict(updates),
        },
        details={
            "training_arguments_class": _type_name(training_args),
            "supported_fields": sorted(supported_fields),
            "unsupported_fields": missing_fields,
            "loader_isolation": isolation.to_dict(),
        },
    )
    optimized = attach_integration(result, payload)
    return TransformersOptimizationResult(
        optimization=optimized,
        framework="transformers",
        framework_version=framework_version,
        original_loader_config=original_config,
        recommended_loader_config=recommended,
        compatibility_status=compatibility,
        application_status="manual",
        training_args=training_args,
        training_argument_updates=updates,
    )


def _config_from_training_arguments(training_args: Any) -> LoaderConfig:
    workers = int(getattr(training_args, "dataloader_num_workers", 0) or 0)
    return LoaderConfig(
        num_workers=workers,
        pin_memory=bool(getattr(training_args, "dataloader_pin_memory", False)),
        prefetch_factor=(
            getattr(training_args, "dataloader_prefetch_factor", None) if workers > 0 else None
        ),
        persistent_workers=(
            bool(getattr(training_args, "dataloader_persistent_workers", False))
            if workers > 0
            else False
        ),
    )


def _training_argument_updates(
    training_args: Any,
    recommended: LoaderConfig,
    supported_fields: set[str],
) -> dict[str, Any]:
    values = {
        "num_workers": recommended.num_workers,
        "pin_memory": recommended.pin_memory,
        "prefetch_factor": recommended.prefetch_factor if recommended.num_workers > 0 else None,
        "persistent_workers": recommended.persistent_workers,
    }
    updates: dict[str, Any] = {}
    for field_name, value in values.items():
        if field_name not in supported_fields:
            continue
        updates[DATALOADER_ARGUMENT_FIELDS[field_name]] = value
    return updates


def _training_argument_values(training_args: Any, supported_fields: set[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    available = {item.name for item in fields(training_args)}
    for field_name in supported_fields:
        name = DATALOADER_ARGUMENT_FIELDS[field_name]
        if name in available:
            values[name] = getattr(training_args, name)
    return values


def _type_name(value: Any) -> str | None:
    if value is None:
        return None
    return f"{type(value).__module__}.{type(value).__qualname__}"
