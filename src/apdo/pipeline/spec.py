from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from torch.utils.data import Dataset

from apdo.errors import ConfigurationError, DatasetError
from apdo.profiler.instrumentation import record_stage_timing

_clock = time.perf_counter

PIPELINE_SCHEMA_VERSION = "1.0"

STAGE_KINDS = (
    "storage",
    "decode",
    "deterministic_preprocess",
    "stochastic_augment",
    "tensor_convert",
    "collate",
    "transfer",
    "unknown",
)

DETERMINISM_MODES = ("deterministic", "stochastic", "unknown")

STAGE_KIND_TO_PROFILER_STAGE: Mapping[str, str] = {
    "storage": "storage",
    "decode": "decode",
    "deterministic_preprocess": "transform",
    "stochastic_augment": "augment",
    "tensor_convert": "transform",
    "collate": "collate",
    "transfer": "transfer",
    "unknown": "transform",
}


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a non-empty string")
    return value.strip()


def _callable_identity(fn: Callable[..., Any] | None) -> str:
    if fn is None:
        return "none"
    module = getattr(fn, "__module__", type(fn).__module__)
    qualname = getattr(fn, "__qualname__", type(fn).__qualname__)
    return f"{module}.{qualname}"


@dataclass(frozen=True, slots=True)
class PipelineStage:
    """Explicitly declared stage in a dataset processing pipeline.

    Determinism is never inferred from observed outputs; callers must opt in
    explicitly with ``determinism="deterministic"`` and ``cacheable=True``.
    """

    name: str
    kind: str = "unknown"
    fn: Callable[..., Any] | None = None
    determinism: str = "unknown"
    cacheable: bool = False
    version: str = "1"
    input_description: str = ""
    output_description: str = ""
    batched_fn: Callable[[Sequence[Any]], Any] | None = None
    batch_capable: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _validate_non_empty_str(self.name, "stage.name"))
        if self.kind not in STAGE_KINDS:
            raise ConfigurationError(f"stage.kind must be one of {STAGE_KINDS}")
        if self.determinism not in DETERMINISM_MODES:
            raise ConfigurationError(f"stage.determinism must be one of {DETERMINISM_MODES}")
        if not isinstance(self.cacheable, bool):
            raise ConfigurationError("stage.cacheable must be a boolean")
        if self.fn is not None and not callable(self.fn):
            raise ConfigurationError("stage.fn must be callable or None")
        if self.batched_fn is not None and not callable(self.batched_fn):
            raise ConfigurationError("stage.batched_fn must be callable or None")
        if not isinstance(self.batch_capable, bool):
            raise ConfigurationError("stage.batch_capable must be a boolean")
        object.__setattr__(self, "version", _validate_non_empty_str(self.version, "stage.version"))
        if self.batched_fn is not None and not self.batch_capable:
            object.__setattr__(self, "batch_capable", True)

        if self.kind == "stochastic_augment" and self.determinism == "deterministic":
            raise ConfigurationError(
                f"stage {self.name!r} has kind='stochastic_augment' and cannot be deterministic"
            )
        if self.cacheable:
            if self.determinism != "deterministic":
                raise ConfigurationError(
                    f"stage {self.name!r} cannot set cacheable=True unless "
                    "determinism='deterministic'"
                )
            if self.kind in {"stochastic_augment", "unknown", "transfer", "collate"}:
                raise ConfigurationError(
                    f"stage {self.name!r} with kind={self.kind!r} is not eligible for "
                    "sample-level deterministic caching"
                )

    @property
    def profiler_stage_name(self) -> str:
        return STAGE_KIND_TO_PROFILER_STAGE.get(self.kind, "transform")

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "determinism": self.determinism,
            "cacheable": self.cacheable,
            "version": self.version,
            "input_description": self.input_description,
            "output_description": self.output_description,
            "batch_capable": self.batch_capable,
            "has_fn": self.fn is not None,
            "has_batched_fn": self.batched_fn is not None,
            "fn_identity": _callable_identity(self.fn),
            "batched_fn_identity": _callable_identity(self.batched_fn),
        }

    def stage_digest(self) -> str:
        canonical = json.dumps(self.metadata_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DatasetPipelineSpec:
    """Structured declaration of a dataset's processing stages and contracts."""

    name: str
    stages: tuple[PipelineStage, ...]
    dataset_version: str = "1"
    dataset_namespace: str | None = None
    invalidation_token: str | None = None
    mutable_source: bool = False
    source_fn: Callable[[int], Any] | None = None
    batched_source_fn: Callable[[Sequence[int]], Any] | None = None
    batched_returns_collated: bool = False
    config_metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _validate_non_empty_str(self.name, "pipeline.name"))
        stages_tuple = tuple(self.stages)
        if not stages_tuple:
            raise ConfigurationError("pipeline.stages must contain at least one PipelineStage")
        seen_names: set[str] = set()
        for stage in stages_tuple:
            if not isinstance(stage, PipelineStage):
                raise ConfigurationError("every entry in pipeline.stages must be a PipelineStage")
            if stage.name in seen_names:
                raise ConfigurationError(f"duplicate pipeline stage name: {stage.name!r}")
            seen_names.add(stage.name)
        object.__setattr__(self, "stages", stages_tuple)
        object.__setattr__(
            self,
            "dataset_version",
            _validate_non_empty_str(self.dataset_version, "pipeline.dataset_version"),
        )
        if self.dataset_namespace is not None:
            object.__setattr__(
                self,
                "dataset_namespace",
                _validate_non_empty_str(self.dataset_namespace, "pipeline.dataset_namespace"),
            )
        if self.invalidation_token is not None:
            object.__setattr__(
                self,
                "invalidation_token",
                _validate_non_empty_str(self.invalidation_token, "pipeline.invalidation_token"),
            )
        if not isinstance(self.mutable_source, bool):
            raise ConfigurationError("pipeline.mutable_source must be a boolean")
        if self.source_fn is not None and not callable(self.source_fn):
            raise ConfigurationError("pipeline.source_fn must be callable or None")
        if self.batched_source_fn is not None and not callable(self.batched_source_fn):
            raise ConfigurationError("pipeline.batched_source_fn must be callable or None")
        if not isinstance(self.batched_returns_collated, bool):
            raise ConfigurationError("pipeline.batched_returns_collated must be a boolean")
        if self.config_metadata is not None:
            if not isinstance(self.config_metadata, Mapping):
                raise ConfigurationError("pipeline.config_metadata must be a mapping or None")
            try:
                normalized = json.loads(
                    json.dumps(dict(self.config_metadata), sort_keys=True, allow_nan=False)
                )
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"pipeline.config_metadata must be JSON-serializable: {exc}"
                ) from exc
            object.__setattr__(self, "config_metadata", normalized)

    def deterministic_prefix(self) -> tuple[PipelineStage, ...]:
        """Return the contiguous cache-eligible deterministic stage prefix.

        Stops immediately before the first stochastic, unknown, or non-cacheable stage.
        """
        prefix: list[PipelineStage] = []
        for stage in self.stages:
            if (
                stage.determinism == "deterministic"
                and stage.cacheable
                and stage.kind not in {"stochastic_augment", "unknown", "transfer", "collate"}
            ):
                prefix.append(stage)
            else:
                break
        return tuple(prefix)

    def post_cache_stages(self) -> tuple[PipelineStage, ...]:
        """Return stages that must always execute freshly after the cached prefix."""
        prefix_len = len(self.deterministic_prefix())
        return self.stages[prefix_len:]

    def prefix_only_spec(self) -> DatasetPipelineSpec | None:
        """Return a DatasetPipelineSpec restricted to the contiguous deterministic prefix."""
        prefix = self.deterministic_prefix()
        if not prefix:
            return None
        return DatasetPipelineSpec(
            name=self.name,
            stages=prefix,
            dataset_version=self.dataset_version,
            dataset_namespace=self.dataset_namespace,
            invalidation_token=self.invalidation_token,
            mutable_source=self.mutable_source,
            source_fn=self.source_fn,
            batched_source_fn=self.batched_source_fn,
            batched_returns_collated=self.batched_returns_collated,
            config_metadata=self.config_metadata,
        )

    def has_stochastic_stages(self) -> bool:
        return any(
            stage.determinism == "stochastic" or stage.kind == "stochastic_augment"
            for stage in self.stages
        )

    def has_unknown_stages(self) -> bool:
        return any(stage.determinism == "unknown" for stage in self.stages)

    def supports_caching(self) -> tuple[bool, str]:
        prefix = self.deterministic_prefix()
        if not prefix:
            return (
                False,
                "No contiguous cache-eligible deterministic stage prefix is declared.",
            )
        if any(
            stage.fn is None for stage in self.stages if stage.kind not in {"collate", "transfer"}
        ):
            return (
                False,
                "Executable stage functions are required for deterministic stage caching.",
            )
        if self.mutable_source and self.invalidation_token is None and self.dataset_version == "1":
            return (
                False,
                "Mutable dataset source requires an explicit non-default dataset_version or "
                "invalidation_token before deterministic caching is permitted.",
            )
        return True, f"Deterministic prefix eligible for caching ({len(prefix)} stage(s))."

    def supports_batched_retrieval(self) -> tuple[bool, str]:
        executable_stages = [s for s in self.stages if s.kind not in {"collate", "transfer"}]
        has_batched_source = self.batched_source_fn is not None
        has_batched_stage = any(s.batched_fn is not None for s in executable_stages)
        if not has_batched_source and not has_batched_stage:
            return (
                False,
                "No explicit batched_source_fn or stage batched_fn is declared; APDO never "
                "auto-vectorizes arbitrary user callables.",
            )
        if self.batched_returns_collated and not has_batched_source:
            return (
                False,
                "batched_returns_collated=True requires an explicit batched_source_fn.",
            )
        return True, "Explicit batch-aware retrieval implementation is declared."

    def prefix_fingerprint(self) -> str:
        payload = {
            "pipeline_name": self.name,
            "dataset_version": self.dataset_version,
            "dataset_namespace": self.dataset_namespace,
            "invalidation_token": self.invalidation_token,
            "source_fn": _callable_identity(self.source_fn),
            "config_metadata": self.config_metadata or {},
            "prefix": [stage.metadata_dict() for stage in self.deterministic_prefix()],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def pipeline_fingerprint(self) -> str:
        payload = {
            "pipeline_name": self.name,
            "dataset_version": self.dataset_version,
            "dataset_namespace": self.dataset_namespace,
            "invalidation_token": self.invalidation_token,
            "mutable_source": self.mutable_source,
            "source_fn": _callable_identity(self.source_fn),
            "batched_source_fn": _callable_identity(self.batched_source_fn),
            "batched_returns_collated": self.batched_returns_collated,
            "config_metadata": self.config_metadata or {},
            "stages": [stage.metadata_dict() for stage in self.stages],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        cache_ok, cache_reason = self.supports_caching()
        batch_ok, batch_reason = self.supports_batched_retrieval()
        return {
            "name": self.name,
            "dataset_version": self.dataset_version,
            "dataset_namespace": self.dataset_namespace,
            "invalidation_token": self.invalidation_token,
            "mutable_source": self.mutable_source,
            "has_source_fn": self.source_fn is not None,
            "has_batched_source_fn": self.batched_source_fn is not None,
            "batched_returns_collated": self.batched_returns_collated,
            "config_metadata": dict(self.config_metadata) if self.config_metadata else {},
            "stages": [stage.metadata_dict() for stage in self.stages],
            "deterministic_prefix": [stage.name for stage in self.deterministic_prefix()],
            "post_cache_stages": [stage.name for stage in self.post_cache_stages()],
            "cache_eligible": cache_ok,
            "cache_eligibility_reason": cache_reason,
            "batched_eligible": batch_ok,
            "batched_eligibility_reason": batch_reason,
            "prefix_fingerprint": self.prefix_fingerprint(),
            "pipeline_fingerprint": self.pipeline_fingerprint(),
        }


class StagedDataset(Dataset):
    """Map-style PyTorch Dataset executing an explicit DatasetPipelineSpec.

    Can wrap an existing map-style ``base_dataset`` or invoke ``spec.source_fn(index)``
    over ``length`` items. Optionally records per-stage timings into APDO's thread-local
    profiler buffer so ``apdo.profile()`` and ``apdo.analyze_pipeline()`` measure each
    declared stage without global PyTorch monkey-patching.
    """

    def __init__(
        self,
        spec: DatasetPipelineSpec,
        *,
        base_dataset: Dataset | None = None,
        length: int | None = None,
        emit_stage_timings: bool = False,
    ) -> None:
        if not isinstance(spec, DatasetPipelineSpec):
            raise ConfigurationError("spec must be a DatasetPipelineSpec")
        if base_dataset is None and spec.source_fn is None:
            raise ConfigurationError(
                "provide either base_dataset or spec.source_fn to construct StagedDataset"
            )
        if base_dataset is not None:
            if not hasattr(base_dataset, "__len__") or not hasattr(base_dataset, "__getitem__"):
                raise DatasetError("base_dataset must be a map-style dataset")
            resolved_len = len(base_dataset)
        else:
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ConfigurationError(
                    "length must be a positive integer when base_dataset is None"
                )
            resolved_len = length
        if resolved_len <= 0:
            raise DatasetError("dataset is empty")
        self.spec = spec
        self.base_dataset = base_dataset
        self._length = resolved_len
        self.emit_stage_timings = bool(emit_stage_timings)
        self._exec_stages = tuple(
            s for s in spec.stages if s.kind not in {"collate", "transfer"} and s.fn is not None
        )

    @property
    def apdo_pipeline_signature(self) -> str:
        return f"staged:{self.spec.pipeline_fingerprint()}"

    def __len__(self) -> int:
        return self._length

    def _fetch_raw(self, index: int) -> Any:
        if self.base_dataset is not None:
            return self.base_dataset[index]
        assert self.spec.source_fn is not None
        return self.spec.source_fn(index)

    def __getitem__(self, index: int) -> Any:
        if not self.emit_stage_timings:
            value = self._fetch_raw(index)
            for stage in self._exec_stages:
                assert stage.fn is not None
                value = stage.fn(value)
            return value

        t_total = _clock()
        t0 = _clock()
        value = self._fetch_raw(index)
        raw_dt = max(0.0, _clock() - t0)
        record_stage_timing("storage", raw_dt)
        for stage in self._exec_stages:
            assert stage.fn is not None
            ts = _clock()
            value = stage.fn(value)
            dt = max(0.0, _clock() - ts)
            record_stage_timing(f"pipeline:{stage.name}", dt)
            record_stage_timing(stage.profiler_stage_name, dt)
        record_stage_timing("dataset_getitem", max(0.0, _clock() - t_total))
        return value
