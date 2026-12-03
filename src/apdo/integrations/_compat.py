from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import metadata
from typing import Any

import torch
from torch.utils.data import BatchSampler, DataLoader, IterableDataset

from apdo.config import LoaderConfig
from apdo.errors import (
    ConfigurationError,
    DatasetError,
    IntegrationError,
    IntegrationUnavailableError,
    UnsupportedIntegrationError,
)
from apdo.loader import LoaderTemplate
from apdo.report import OptimizationResult

INTEGRATION_PROTOCOL_VERSION = "2"
MEASUREMENT_SCOPE = "single_process_single_device_data_loading"
APPLICATION_SCOPE = "loader_only"
PIPELINE_FIDELITY_STATUSES = (
    "structural_only",
    "user_asserted",
    "verified",
    "mismatch",
    "unknown",
)
APPLICATION_STATUSES = (
    "manual",
    "no_changes",
    "runtime_verified",
    "runtime_mismatch",
    "not_applied",
    "blocked",
)
LOADER_FIELDS = ("num_workers", "pin_memory", "prefetch_factor", "persistent_workers")


def optional_import(module_name: str, *, extra: str, feature: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == module_name or module_name.startswith(f"{missing}."):
            raise IntegrationUnavailableError(
                f"{feature} requires the optional dependency {module_name!r}; "
                f'install it with pip install "apdo[{extra}]"'
            ) from exc
        raise IntegrationError(
            f"{feature} could not import {module_name!r} because its dependency "
            f"{missing!r} is missing; reinstall the framework or the apdo[{extra}] extra"
        ) from exc


def require_version(
    distribution: str,
    *,
    minimum: str,
    maximum_exclusive: str,
    feature: str,
) -> str:
    try:
        raw = metadata.version(distribution)
    except metadata.PackageNotFoundError as exc:
        raise IntegrationUnavailableError(
            f"{feature} requires the optional dependency {distribution!r}; "
            f'install it with pip install "apdo[{distribution}]"'
        ) from exc
    try:
        from packaging.version import InvalidVersion, Version
    except ModuleNotFoundError:
        if not (_version_key(minimum) <= _version_key(raw) < _version_key(maximum_exclusive)):
            raise UnsupportedIntegrationError(
                f"{feature} supports {distribution} >= {minimum}, < {maximum_exclusive}; "
                f"found {raw}. Install a supported version before using this integration."
            ) from None
        return raw
    try:
        parsed = Version(raw)
    except InvalidVersion as exc:
        raise IntegrationError(
            f"{feature} cannot interpret the installed {distribution} version {raw!r}"
        ) from exc
    if parsed < Version(minimum) or parsed >= Version(maximum_exclusive):
        raise UnsupportedIntegrationError(
            f"{feature} supports {distribution} >= {minimum}, < {maximum_exclusive}; "
            f"found {raw}. Install a supported version before using this integration."
        )
    return raw


def detect_distributed(*, trainer: Any = None, training_args: Any = None) -> str | None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = _safe_int(getattr(torch.distributed, "get_world_size", lambda: 1)())
        if world_size > 1:
            return f"torch.distributed is initialized with world_size={world_size}"

    world_size = _safe_int(os.environ.get("WORLD_SIZE", "1"))
    rank = _safe_int(os.environ.get("RANK", "0"))
    local_rank = _safe_int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 or rank > 0 or local_rank > 0:
        return (
            "a distributed process environment was detected "
            f"(WORLD_SIZE={world_size}, RANK={rank}, LOCAL_RANK={local_rank})"
        )

    if trainer is not None:
        trainer_world_size = _safe_int(getattr(trainer, "world_size", 1))
        num_devices = _safe_int(getattr(trainer, "num_devices", 1))
        strategy = getattr(trainer, "strategy", None)
        strategy_name = type(strategy).__name__.lower() if strategy is not None else ""
        if trainer_world_size > 1 or num_devices > 1:
            return (
                "the attached Lightning Trainer is configured for multiple devices "
                f"(world_size={trainer_world_size}, num_devices={num_devices})"
            )
        if any(token in strategy_name for token in ("ddp", "fsdp", "deepspeed")):
            return f"the attached Lightning Trainer uses strategy {type(strategy).__name__}"

    if training_args is not None:
        world_size = _safe_int(getattr(training_args, "world_size", 1))
        process_index = _safe_int(getattr(training_args, "process_index", 0))
        distributed_state = getattr(training_args, "distributed_state", None)
        num_processes = _safe_int(getattr(distributed_state, "num_processes", 1))
        parallel_mode = getattr(training_args, "parallel_mode", None)
        parallel_name = str(getattr(parallel_mode, "value", parallel_mode)).lower()
        if world_size > 1 or process_index > 0 or num_processes > 1:
            return (
                "the Transformers TrainingArguments describe a multi-process run "
                f"(world_size={world_size}, process_index={process_index}, "
                f"num_processes={num_processes})"
            )
        if parallel_name not in {"", "none", "not_parallel", "single_device", "not_distributed"}:
            return f"the Transformers TrainingArguments use parallel_mode={parallel_name}"
    return None


def validate_standard_loader(
    loader: Any,
    *,
    framework: str,
    sample_count_fn: Any = None,
) -> LoaderTemplate:
    if not isinstance(loader, DataLoader):
        raise UnsupportedIntegrationError(
            f"{framework} integration requires a standard torch DataLoader; found "
            f"{type(loader).__module__}.{type(loader).__qualname__}"
        )
    if type(loader) is not DataLoader:
        raise UnsupportedIntegrationError(
            f"{framework} integration does not support DataLoader subclasses because "
            "APDO cannot verify that their behavior is preserved"
        )
    if isinstance(loader.dataset, IterableDataset):
        raise UnsupportedIntegrationError(
            f"{framework} integration does not support IterableDataset streaming loaders"
        )
    batch_sampler = loader.batch_sampler
    if batch_sampler is not None and type(batch_sampler) is not BatchSampler:
        raise UnsupportedIntegrationError(
            f"{framework} integration does not support custom batch samplers; use a "
            "standard batch_size or torch.utils.data.BatchSampler"
        )
    sampler = loader.sampler
    sampler_name = type(sampler).__name__.lower()
    sampler_module = type(sampler).__module__.lower()
    if "distributedsampler" in sampler_name or "distributed" in sampler_module:
        raise UnsupportedIntegrationError(
            f"{framework} integration does not support DistributedSampler; run APDO "
            "on one process with a standard sampler"
        )
    try:
        template = LoaderTemplate.from_dataloader(loader, sample_count_fn=sample_count_fn)
    except (ConfigurationError, DatasetError) as exc:
        raise UnsupportedIntegrationError(
            f"{framework} integration rejected this DataLoader: {exc}"
        ) from exc
    isolation = template.isolation_info()
    if isolation.status == "not_guaranteed":
        raise UnsupportedIntegrationError(
            f"{framework} integration requires a DataLoader whose sampler and dataset "
            f"state can be isolated; {isolation.reason}"
        )
    return template


def loader_changes(
    original: LoaderConfig,
    recommended: LoaderConfig,
    *,
    prefix: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for field in LOADER_FIELDS:
        before = getattr(original, field)
        after = getattr(recommended, field)
        if before == after:
            continue
        changes.append(
            {
                "setting": (prefix or {}).get(field, field),
                "original": before,
                "recommended": after,
            }
        )
    return changes


def integration_payload(
    *,
    framework: str,
    framework_version: str,
    original_loader_config: LoaderConfig,
    recommended_loader_config: LoaderConfig,
    compatibility_status: str,
    application_status: str,
    proposed_changes: list[dict[str, Any]],
    shared_settings: tuple[str, ...],
    unmodified_settings: tuple[str, ...],
    warnings: tuple[str, ...],
    framework_arguments: Mapping[str, Any] | None = None,
    details: Mapping[str, Any] | None = None,
    baseline_alignment: Mapping[str, Any] | None = None,
    pipeline_fidelity: Mapping[str, Any] | None = None,
    runtime_application: Mapping[str, Any] | None = None,
    unsupported_features: tuple[str, ...] = (),
    evaluation_scope: str = "not_applicable",
    evaluation_side_effects: tuple[str, ...] = (),
) -> dict[str, Any]:
    if application_status not in APPLICATION_STATUSES:
        raise ConfigurationError(f"unknown application status {application_status!r}")
    return {
        "framework": framework,
        "framework_version": framework_version,
        "integration_version": INTEGRATION_PROTOCOL_VERSION,
        "compatibility_status": compatibility_status,
        "measurement_scope": MEASUREMENT_SCOPE,
        "application_scope": APPLICATION_SCOPE,
        "application_status": application_status,
        "original_loader": original_loader_config.describe(),
        "recommended_loader": recommended_loader_config.describe(),
        "original_loader_config": original_loader_config.to_dict(),
        "recommended_loader_config": recommended_loader_config.to_dict(),
        "proposed_changes": proposed_changes,
        "shared_settings": list(shared_settings),
        "unmodified_settings": list(unmodified_settings),
        "warnings": list(warnings),
        "framework_arguments": dict(framework_arguments or {}),
        "baseline_alignment": dict(baseline_alignment or {}),
        "pipeline_fidelity": dict(pipeline_fidelity or {}),
        "runtime_application": dict(runtime_application or {}),
        "unsupported_features": list(unsupported_features),
        "evaluation_scope": evaluation_scope,
        "evaluation_side_effects": list(evaluation_side_effects),
        "details": dict(details or {}),
    }


def compose_cache_identity_context(
    user_context: Any,
    framework_context: Mapping[str, Any],
) -> dict[str, Any]:
    context = dict(framework_context)
    if user_context is not None:
        if not isinstance(user_context, Mapping):
            raise ConfigurationError("cache_identity_context must be a JSON-serializable mapping")
        context["user"] = dict(user_context)
    return context


def attach_integration(result: OptimizationResult, payload: dict[str, Any]) -> OptimizationResult:
    return replace(result, integration=payload)


@dataclass(frozen=True, slots=True)
class IntegrationResult:
    optimization: OptimizationResult
    framework: str
    framework_version: str
    original_loader_config: LoaderConfig
    recommended_loader_config: LoaderConfig
    compatibility_status: str
    application_status: str
    measurement_scope: str = MEASUREMENT_SCOPE

    @property
    def integration_version(self) -> str:
        return INTEGRATION_PROTOCOL_VERSION

    @property
    def integration_warnings(self) -> tuple[str, ...]:
        data = self.optimization.integration or {}
        return tuple(data.get("warnings", ()))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.optimization, name)

    def summary(self) -> str:
        return self.optimization.summary()

    def to_dict(self) -> dict[str, Any]:
        return self.optimization.to_dict()

    def to_json(self, path: Any) -> None:
        self.optimization.to_json(path)

    def to_html(self, path: Any) -> None:
        self.optimization.to_html(path)

    def record_runtime_application(
        self, *, status: str, evidence: Mapping[str, Any]
    ) -> IntegrationResult:
        if status not in {"runtime_verified", "runtime_mismatch", "not_applied"}:
            raise ConfigurationError(f"invalid runtime application status {status!r}")
        integration = dict(self.optimization.integration or {})
        runtime = dict(integration.get("runtime_application") or {})
        runtime.update(dict(evidence))
        runtime["status"] = status
        integration["runtime_application"] = runtime
        integration["application_status"] = status
        return replace(
            self,
            optimization=replace(self.optimization, integration=integration),
            application_status=status,
        )


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def _version_key(raw: str) -> tuple[int, ...]:
    import re

    match = re.match(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", raw.strip())
    if match is None:
        raise IntegrationError(f"cannot interpret version {raw!r}")
    return tuple(int(part or 0) for part in match.groups())
