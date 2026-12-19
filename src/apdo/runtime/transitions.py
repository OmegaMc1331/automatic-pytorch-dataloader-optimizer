from __future__ import annotations

import contextlib
import gc
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError
from apdo.loader import (
    LoaderFactory,
    LoaderTemplate,
    initial_loader_config,
    map_dataset_length,
)

_clock = time.perf_counter


@dataclass(frozen=True, slots=True)
class TransitionSafetyReport:
    safe_for_automatic_adaptation: bool
    input_kind: str
    verified_invariants: tuple[str, ...]
    stochastic_risks: tuple[str, ...]
    blocked_reasons: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe_for_automatic_adaptation": self.safe_for_automatic_adaptation,
            "input_kind": self.input_kind,
            "verified_invariants": list(self.verified_invariants),
            "stochastic_risks": list(self.stochastic_risks),
            "blocked_reasons": list(self.blocked_reasons),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class LoaderBuildOutcome:
    loader: DataLoader
    config: LoaderConfig
    reused_existing: bool
    teardown_s: float
    rebuild_s: float
    recovered_from_error: str | None = None


def shutdown_loader_workers(loader: DataLoader | None) -> float:
    if loader is None:
        return 0.0
    t0 = _clock()
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            with contextlib.suppress(Exception):
                shutdown()
        with contextlib.suppress(Exception):
            loader._iterator = None  # type: ignore[attr-defined]
    gc.collect()
    return max(0.0, _clock() - t0)


class EpochLoaderManager:
    """Manages verified epoch-boundary DataLoader reconstruction and persistent-worker reuse."""

    def __init__(
        self,
        *,
        dataloader: DataLoader | None = None,
        loader_factory: LoaderFactory | None = None,
        initial_config: LoaderConfig | None = None,
        sample_count_fn: Callable[[Any], int] | None = None,
        stochastic_policy: str = "refuse",
        call_sampler_set_epoch: bool = False,
    ) -> None:
        if (dataloader is None) == (loader_factory is None):
            raise ConfigurationError("provide exactly one of dataloader or loader_factory")
        self._factory = loader_factory
        self._sample_count_fn = sample_count_fn
        self._stochastic_policy = stochastic_policy
        self._call_sampler_set_epoch = call_sampler_set_epoch
        self._in_epoch = False

        if loader_factory is not None:
            if not callable(loader_factory):
                raise ConfigurationError("loader_factory must be callable")
            init_cfg = initial_config if initial_config is not None else LoaderConfig()
            loader = self._invoke_factory(loader_factory, init_cfg)
            self._template = LoaderTemplate.from_dataloader(loader, sample_count_fn=sample_count_fn)
            self._input_kind = "loader_factory"
            self._active_loader: DataLoader | None = loader
            self._active_config = initial_loader_config(loader)
            if self._active_config != init_cfg:
                raise ConfigurationError(
                    "loader_factory must honor the requested LoaderConfig; requested "
                    f"{init_cfg.describe()} but received {self._active_config.describe()}"
                )
        else:
            assert dataloader is not None
            self._template = LoaderTemplate.from_dataloader(
                dataloader, sample_count_fn=sample_count_fn
            )
            self._input_kind = "dataloader"
            self._active_loader = dataloader
            self._active_config = initial_loader_config(dataloader)
            if initial_config is not None and initial_config != self._active_config:
                raise ConfigurationError(
                    "initial_config does not match the supplied dataloader configuration"
                )

        self._initial_config = self._active_config
        self._dataset_id = id(self._template.dataset)
        self._dataset_size = map_dataset_length(self._template.dataset)
        self._expected_batches = self._template.expected_batches()
        self._sampler_type = (
            type(self._template.batch_sampler).__name__
            if self._template.batch_sampler is not None
            else type(self._template.sampler).__name__
        )
        self._has_custom_collate = self._template.collate_fn is not default_collate
        self._safety_report = self._assess_safety()

    @property
    def input_kind(self) -> str:
        return self._input_kind

    @property
    def initial_config(self) -> LoaderConfig:
        return self._initial_config

    @property
    def active_config(self) -> LoaderConfig:
        return self._active_config

    @property
    def safety_report(self) -> TransitionSafetyReport:
        return self._safety_report

    @property
    def dataset_size(self) -> int:
        return self._dataset_size

    @property
    def batch_size(self) -> int | None:
        return self._template.batch_size

    @property
    def expected_batches(self) -> int:
        return self._expected_batches

    @property
    def unbatched(self) -> bool:
        return self._template.unbatched

    @property
    def drop_last(self) -> bool:
        return self._template.drop_last

    @property
    def sampler_type(self) -> str:
        return self._sampler_type

    @property
    def has_custom_collate(self) -> bool:
        return self._has_custom_collate

    @property
    def sample_count_fn(self) -> Callable[[Any], int] | None:
        return self._sample_count_fn

    def _assess_safety(self) -> TransitionSafetyReport:
        invariants = [
            "standard_dataloader_type",
            "map_style_dataset",
            "batch_size_preserved",
            "drop_last_preserved",
            "collate_fn_preserved",
            "epoch_boundary_only",
        ]
        iso = self._template.isolation_info()
        stochastic_risks = list(iso.risks)
        blocked: list[str] = []
        warnings: list[str] = []

        if self._input_kind == "loader_factory":
            invariants.append("explicit_loader_factory")
            if stochastic_risks:
                warnings.append(
                    "Detected stochastic transforms or worker_init_fn on the factory-built "
                    "loader; worker count changes alter per-worker RNG streams."
                )
        else:
            invariants.append("template_reconstruction_without_sampler_reset")
            if stochastic_risks:
                if self._stochastic_policy == "refuse":
                    blocked.append(
                        "Automatic adaptation refused because stochastic transforms, custom "
                        "worker_init_fn, or stateful sampler risks were detected on a "
                        "template DataLoader. Pass allow_stochastic_adaptation=True or "
                        "provide an explicit loader_factory to accept non-bitwise-identical "
                        "worker RNG semantics."
                    )
                elif self._stochastic_policy == "warn_and_adapt":
                    warnings.append(
                        "Stochastic transforms or worker_init_fn detected: adapting num_workers "
                        "preserves sample/step counts but changes per-worker RNG streams."
                    )

        return TransitionSafetyReport(
            safe_for_automatic_adaptation=len(blocked) == 0,
            input_kind=self._input_kind,
            verified_invariants=tuple(invariants),
            stochastic_risks=tuple(stochastic_risks),
            blocked_reasons=tuple(blocked),
            warnings=tuple(warnings),
        )

    def _invoke_factory(self, factory: LoaderFactory, config: LoaderConfig) -> DataLoader:
        loader = factory(config)
        if not isinstance(loader, DataLoader) or type(loader) is not DataLoader:
            raise ConfigurationError(
                "loader_factory must return a standard torch.utils.data.DataLoader"
            )
        return loader

    def _verify_reconstructed_loader(self, loader: DataLoader, target: LoaderConfig) -> None:
        actual = initial_loader_config(loader)
        if actual != target:
            raise ConfigurationError(
                f"reconstructed loader uses {actual.describe()}; expected {target.describe()}"
            )
        if loader.batch_size != self._template.batch_size:
            raise ConfigurationError(
                f"reconstructed loader changed batch_size from {self._template.batch_size} "
                f"to {loader.batch_size}"
            )
        if loader.drop_last != self._template.drop_last:
            raise ConfigurationError("reconstructed loader changed drop_last semantics")
        if loader.collate_fn is not self._template.collate_fn:
            raise ConfigurationError("reconstructed loader changed collate_fn")
        if map_dataset_length(loader.dataset) != self._dataset_size:
            raise ConfigurationError("reconstructed loader changed dataset length")
        if self._input_kind == "dataloader" and id(loader.dataset) != self._dataset_id:
            raise ConfigurationError("reconstructed loader changed dataset identity")

    def acquire_for_epoch(
        self,
        epoch: int,
        target_config: LoaderConfig,
        *,
        fallback_config: LoaderConfig,
    ) -> LoaderBuildOutcome:
        if self._in_epoch:
            raise ConfigurationError(
                "cannot acquire or transition a DataLoader while an epoch is already active"
            )
        self._in_epoch = True

        # Reuse active loader when config matches and persistent workers or initial epoch
        if (
            self._active_loader is not None
            and target_config == self._active_config
            and (target_config.persistent_workers or epoch == 0 or self._input_kind == "dataloader")
        ):
            self._maybe_set_epoch(self._active_loader, epoch)
            return LoaderBuildOutcome(
                loader=self._active_loader,
                config=self._active_config,
                reused_existing=True,
                teardown_s=0.0,
                rebuild_s=0.0,
            )

        # Epoch-boundary transition: tear down previous loader first
        teardown_s = shutdown_loader_workers(self._active_loader)
        self._active_loader = None

        t_build0 = _clock()
        try:
            new_loader = self._build_loader(target_config)
            self._verify_reconstructed_loader(new_loader, target_config)
            self._active_loader = new_loader
            self._active_config = target_config
            self._maybe_set_epoch(new_loader, epoch)
            return LoaderBuildOutcome(
                loader=new_loader,
                config=target_config,
                reused_existing=False,
                teardown_s=teardown_s,
                rebuild_s=max(0.0, _clock() - t_build0),
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            # Recover safely to fallback_config at epoch boundary
            safe_loader = self._build_loader(fallback_config)
            self._verify_reconstructed_loader(safe_loader, fallback_config)
            self._active_loader = safe_loader
            self._active_config = fallback_config
            self._maybe_set_epoch(safe_loader, epoch)
            return LoaderBuildOutcome(
                loader=safe_loader,
                config=fallback_config,
                reused_existing=False,
                teardown_s=teardown_s,
                rebuild_s=max(0.0, _clock() - t_build0),
                recovered_from_error=err_msg,
            )

    def release_epoch(self) -> None:
        self._in_epoch = False

    def _build_loader(self, config: LoaderConfig) -> DataLoader:
        if self._factory is not None:
            return self._invoke_factory(self._factory, config)
        # isolate=False preserves exact sampler/generator epoch progression
        return self._template.build(config, isolate=False)

    def _maybe_set_epoch(self, loader: DataLoader, epoch: int) -> None:
        if not self._call_sampler_set_epoch:
            return
        sampler = getattr(loader, "sampler", None)
        set_epoch = getattr(sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def close(self) -> float:
        self._in_epoch = False
        teardown_s = shutdown_loader_workers(self._active_loader)
        self._active_loader = None
        return teardown_s
