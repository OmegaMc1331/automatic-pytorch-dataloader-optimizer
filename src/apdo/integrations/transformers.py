from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError, IntegrationError, UnsupportedIntegrationError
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
        updates = dict(self.training_argument_updates)
        if not updates:
            return self.training_args
        try:
            return replace(self.training_args, **updates)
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
    pipeline_contract: Mapping[str, Any] | None = None,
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
    _reject_training_scope(optimize_kwargs)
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
    baseline_alignment = _validate_baseline_alignment(
        training_args,
        dataloader,
        original_config,
    )
    pipeline_fidelity = _pipeline_fidelity(
        training_args,
        dataloader,
        pipeline_contract,
    )
    warnings = list(
        [
            "APDO measured only the supplied DataLoader; it did not create a Trainer, run "
            "training, or measure model, optimizer, scheduler, or precision behavior.",
            "TrainingArguments are not modified in place. Call "
            "result.build_training_arguments() and pass the returned object to Trainer.",
            "Only the training DataLoader is in scope. TrainingArguments dataloader_* "
            "settings also apply to evaluation loaders, so evaluation loader behavior can "
            "change without evaluation measurement.",
        ]
    )
    warnings.extend(isolation.risks)
    if missing_fields:
        warnings.append(
            "The installed transformers version has no TrainingArguments field for: "
            + ", ".join(missing_fields)
        )
    if pipeline_fidelity["status"] != "user_asserted":
        warnings.append(
            "Pipeline fidelity is structural only. Dataset identity, collate_fn behavior, "
            "dynamic padding, column removal, sampler seed, evaluation loaders, and custom "
            "Trainer overrides were not verified."
        )

    context = compose_cache_identity_context(
        cache_identity_context,
        {
            "integration": "transformers",
            "integration_protocol": "2",
            "framework_version": framework_version,
            "training_arguments": _type_name(training_args),
            "loader_dataset": _type_name(dataloader.dataset),
            "loader_dataset_length": _dataset_length(dataloader.dataset),
            "loader_batch_size": dataloader.batch_size,
            "loader_drop_last": dataloader.drop_last,
            "loader_sampler": _type_name(dataloader.sampler),
            "loader_sampler_generator": _type_name(getattr(dataloader.sampler, "generator", None)),
            "loader_collate_fn": _callable_name(dataloader.collate_fn),
            "loader_isolation": isolation.status,
            "baseline_alignment": baseline_alignment["status"],
            "pipeline_fidelity": pipeline_fidelity["status"],
            "pipeline_contract": dict(pipeline_contract or {}),
            "application_scope": "loader_only",
            "evaluation_scope": "train_loader_only",
            "dataloader_drop_last": getattr(training_args, "dataloader_drop_last", None),
            "train_sampling_strategy": getattr(training_args, "train_sampling_strategy", None),
            "remove_unused_columns": getattr(training_args, "remove_unused_columns", None),
            "per_device_train_batch_size": getattr(
                training_args, "per_device_train_batch_size", None
            ),
            "effective_train_batch_size": baseline_alignment["fields"].get(
                "effective_train_batch_size"
            ),
            "data_seed": getattr(training_args, "data_seed", None),
            "seed": getattr(training_args, "seed", None),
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
    pending_updates = _training_argument_updates(training_args, recommended, supported_fields)
    updates = (
        pending_updates if result.validation.confirmed and recommended != original_config else {}
    )
    changes = [
        {
            "setting": DATALOADER_ARGUMENT_FIELDS[change["setting"]],
            "original": change["original"],
            "recommended": change["recommended"],
        }
        for change in loader_changes(original_config, recommended)
        if change["setting"] in supported_fields
    ]
    if pending_updates and not result.validation.confirmed:
        warnings.append(
            "The measured loader differs from TrainingArguments, but independent validation "
            f"did not confirm the recommendation (status: {result.validation.status}). "
            "APDO did not propose TrainingArguments updates; rerun with a qualifying "
            "validation or apply changes manually only after separate verification."
        )
    if not pending_updates:
        application_status = "no_changes"
    elif result.validation.confirmed:
        application_status = "manual"
    else:
        application_status = "not_applied"
    compatibility = (
        "verified" if isolation.status == "verified" and not missing_fields else "partial"
    )
    payload = integration_payload(
        framework="transformers",
        framework_version=framework_version,
        original_loader_config=original_config,
        recommended_loader_config=recommended,
        compatibility_status=compatibility,
        application_status=application_status,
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
        baseline_alignment=baseline_alignment,
        pipeline_fidelity=pipeline_fidelity,
        unsupported_features=(
            "distributed or multi-device training",
            "custom batch samplers",
            "IterableDataset streaming",
            "Trainer evaluation, test, and prediction loaders",
            "Custom Trainer loader overrides",
            "Accelerate-prepared loaders",
        ),
        evaluation_scope="train_loader_only",
        evaluation_side_effects=(
            "TrainingArguments dataloader_* settings apply to evaluation loaders as well.",
            "Evaluation loader throughput, sampler behavior, and column removal were not "
            "measured or validated.",
        ),
        details={
            "training_arguments_class": _type_name(training_args),
            "supported_fields": sorted(supported_fields),
            "unsupported_fields": missing_fields,
            "loader_isolation": isolation.to_dict(),
            "effective_train_batch_size": baseline_alignment["fields"].get(
                "effective_train_batch_size"
            ),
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
        application_status=application_status,
        training_args=training_args,
        training_argument_updates=updates,
    )


def _config_from_training_arguments(training_args: Any) -> LoaderConfig:
    workers = int(getattr(training_args, "dataloader_num_workers", 0) or 0)
    prefetch = getattr(training_args, "dataloader_prefetch_factor", None) if workers > 0 else None
    if workers > 0 and prefetch is None:
        prefetch = 2
    return LoaderConfig(
        num_workers=workers,
        pin_memory=bool(getattr(training_args, "dataloader_pin_memory", False)),
        prefetch_factor=prefetch,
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
    current = _config_from_training_arguments(training_args)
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
        if getattr(current, field_name) != value:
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


def _reject_training_scope(optimize_kwargs: Mapping[str, Any]) -> None:
    mode = optimize_kwargs.get("mode", "loader")
    factory = optimize_kwargs.get("training_step_factory")
    if mode != "loader" or factory is not None:
        raise UnsupportedIntegrationError(
            "Transformers integration measures DataLoader behavior only; mode='training' and "
            "training_step_factory are not supported. Use the core apdo.optimize API outside "
            "the integration when end-to-end training measurement is required."
        )


def _validate_baseline_alignment(
    training_args: Any,
    dataloader: Any,
    original_config: LoaderConfig,
) -> dict[str, Any]:
    issues: list[str] = []
    fields_checked: dict[str, Any] = {}
    normalizations: list[str] = []

    per_device = getattr(training_args, "per_device_train_batch_size", None)
    fields_checked["loader_batch_size"] = dataloader.batch_size
    fields_checked["per_device_train_batch_size"] = per_device
    if per_device is None:
        issues.append("TrainingArguments does not expose per_device_train_batch_size")
    elif dataloader.batch_size is None or int(dataloader.batch_size) != int(per_device):
        issues.append(
            "batch size mismatch: loader.batch_size="
            f"{dataloader.batch_size!r}, per_device_train_batch_size={per_device!r}"
        )
    if bool(getattr(training_args, "auto_find_batch_size", False)):
        issues.append(
            "auto_find_batch_size changes the effective batch size at runtime and is unsupported"
        )

    drop_last = getattr(training_args, "dataloader_drop_last", False)
    fields_checked["loader_drop_last"] = bool(dataloader.drop_last)
    fields_checked["dataloader_drop_last"] = bool(drop_last)
    if bool(dataloader.drop_last) != bool(drop_last):
        issues.append(
            "drop_last mismatch: "
            f"loader.drop_last={dataloader.drop_last!r}, "
            f"dataloader_drop_last={drop_last!r}"
        )

    strategy = getattr(training_args, "train_sampling_strategy", "random")
    strategy = "random" if strategy is None else str(strategy).lower()
    sampler_type = type(dataloader.sampler).__name__
    fields_checked["train_sampling_strategy"] = strategy
    fields_checked["loader_sampler"] = sampler_type
    if strategy == "sequential":
        expected_sampler = "SequentialSampler"
    elif strategy == "random":
        expected_sampler = "RandomSampler"
    else:
        raise UnsupportedIntegrationError(
            "Transformers integration does not support train_sampling_strategy="
            f"{strategy!r}; use 'random' or 'sequential' with a matching loader sampler"
        )
    if sampler_type != expected_sampler:
        issues.append(
            "sampler mismatch: "
            f"loader uses {sampler_type}, Trainer train_sampling_strategy={strategy!r} "
            f"uses {expected_sampler}"
        )

    generator = getattr(dataloader.sampler, "generator", None)
    fields_checked["loader_sampler_generator"] = _type_name(generator)
    fields_checked["data_seed"] = getattr(training_args, "data_seed", None)
    fields_checked["seed"] = getattr(training_args, "seed", None)
    if generator is None and getattr(training_args, "data_seed", None) is not None:
        normalizations.append(
            "The Trainer may seed RandomSampler from data_seed; the supplied loader sampler "
            "has no generator, so exact permutation identity is not confirmed."
        )

    per_device_value = int(per_device) if per_device is not None else 0
    grad_accum = int(getattr(training_args, "gradient_accumulation_steps", 1) or 1)
    world_size = int(getattr(training_args, "world_size", 1) or 1)
    fields_checked["gradient_accumulation_steps"] = grad_accum
    fields_checked["world_size"] = world_size
    fields_checked["effective_train_batch_size"] = per_device_value * grad_accum * world_size
    fields_checked["loader_config"] = original_config.to_dict()

    argument_config = _config_from_training_arguments(training_args)
    fields_checked["argument_loader_config"] = argument_config.to_dict()
    for field_name, argument_name in DATALOADER_ARGUMENT_FIELDS.items():
        if not hasattr(training_args, argument_name):
            continue
        argument_value = getattr(argument_config, field_name)
        loader_value = getattr(original_config, field_name)
        fields_checked[f"argument_{field_name}"] = argument_value
        fields_checked[f"loader_{field_name}"] = loader_value
        if argument_value != loader_value:
            issues.append(
                f"{argument_name} mismatch: loader uses {loader_value!r}, "
                f"TrainingArguments corresponds to {argument_value!r}"
            )

    if issues:
        raise UnsupportedIntegrationError(
            "Transformers baseline alignment failed; APDO will not benchmark a loader that "
            "Trainer would not use: " + "; ".join(issues)
        )
    return {
        "status": "aligned",
        "fields": fields_checked,
        "normalizations": normalizations,
        "mismatches": [],
    }


def _pipeline_fidelity(
    training_args: Any,
    dataloader: Any,
    contract: Mapping[str, Any] | None,
) -> dict[str, Any]:
    verified = [
        "loader batch size",
        "loader drop_last",
        "loader sampler class",
        "TrainingArguments train_sampling_strategy",
    ]
    unverified = [
        "dataset identity and content",
        "collate_fn behavior",
        "dynamic padding semantics",
        "remove_unused_columns effects",
        "sampler permutation and generator seed",
        "evaluation, test, and prediction loaders",
        "custom Trainer loader overrides",
    ]
    mismatches: list[str] = []
    if contract is None:
        return {
            "status": "structural_only",
            "verified": verified,
            "unverified": unverified,
            "mismatches": mismatches,
        }
    if not isinstance(contract, Mapping):
        raise ConfigurationError("pipeline_contract must be a mapping or None")
    checked: list[str] = []
    actual: dict[str, Any] = {
        "batch_size": dataloader.batch_size,
        "drop_last": bool(dataloader.drop_last),
        "sampler_class": type(dataloader.sampler).__name__,
        "dataset_class": _type_name(dataloader.dataset),
        "dataset_length": _dataset_length(dataloader.dataset),
        "collate_fn": _callable_name(dataloader.collate_fn),
        "shuffle": type(dataloader.sampler).__name__ == "RandomSampler",
        "remove_unused_columns": bool(getattr(training_args, "remove_unused_columns", False)),
    }
    allowed = {
        "batch_size",
        "drop_last",
        "sampler_class",
        "dataset_class",
        "dataset_length",
        "collate_fn",
        "shuffle",
        "remove_unused_columns",
        "dataset_identity",
        "dynamic_padding",
        "model_input_fields",
    }
    unknown = sorted(set(contract) - allowed)
    if unknown:
        raise ConfigurationError("unknown pipeline_contract keys: " + ", ".join(unknown))
    for key, expected in contract.items():
        if key in {"dataset_identity", "dynamic_padding", "model_input_fields"}:
            continue
        observed = actual[key]
        if observed != expected:
            mismatches.append(f"{key}: expected {expected!r}, observed {observed!r}")
        else:
            checked.append(key)
    if mismatches:
        raise UnsupportedIntegrationError(
            "pipeline_contract does not match the supplied loader: " + "; ".join(mismatches)
        )
    verified.extend(checked)
    if "dataset_identity" in contract:
        unverified.append("asserted dataset identity string was not independently verified")
    if "dynamic_padding" in contract:
        unverified.append("asserted dynamic padding semantics were not independently verified")
    if "model_input_fields" in contract:
        unverified.append("asserted model input fields were not independently verified")
    return {
        "status": "user_asserted",
        "verified": list(dict.fromkeys(verified)),
        "unverified": list(dict.fromkeys(unverified)),
        "mismatches": [],
    }


def profile_training_arguments(
    training_args: Any,
    dataloader: Any,
    *,
    sample_count_fn: Any = None,
    **profile_kwargs: Any,
) -> ProfileResult:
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
            "profile_training_arguments requires a transformers.TrainingArguments instance"
        )
    for reserved in ("dataset", "dataloader", "dataloader_factory"):
        if reserved in profile_kwargs:
            raise ConfigurationError(
                f"{reserved} is controlled by the Transformers adapter and must not be supplied"
            )
    _reject_training_scope(profile_kwargs)
    distributed = detect_distributed(training_args=training_args)
    if distributed is not None:
        raise UnsupportedIntegrationError(
            f"Transformers integration supports one process and one device only: {distributed}"
        )
    validate_standard_loader(dataloader, framework="Transformers", sample_count_fn=sample_count_fn)
    meta = {
        "framework": "transformers",
        "framework_version": framework_version,
        "measurement_scope": "loader_only",
        "unmodified_settings": list(TRANSFORMERS_UNMODIFIED_SETTINGS),
        "note": (
            "Loader-only DataLoader profile for Transformers; does not execute Trainer.train() "
            "or measure model forward/backward compute."
        ),
    }
    return profile(
        dataloader=dataloader,
        sample_count_fn=sample_count_fn,
        integration=meta,
        **profile_kwargs,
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
