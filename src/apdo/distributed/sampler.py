from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from apdo.benchmark import BatchPlan
from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError, DatasetError
from apdo.isolation import ReproducibilityInfo, clone_generator
from apdo.loader import LoaderSource, LoaderTemplate, count_batch_samples, map_dataset_length

from .context import DistributedContext


class _EpochDistributedSampler:
    """Benchmark-only sampler proxy that advances the sampler epoch per iterator.

    Production loaders must receive a plain ``DistributedSampler`` so callers can
    control epoch advancement explicitly through ``set_epoch``.
    """

    def __init__(self, sampler: DistributedSampler, epoch: int) -> None:
        self.sampler = sampler
        self.epoch = int(epoch)

    def __iter__(self):
        self.sampler.set_epoch(self.epoch)
        self.epoch += 1
        return iter(self.sampler)

    def __len__(self) -> int:
        return len(self.sampler)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sampler, name)


@dataclass(frozen=True, slots=True)
class DistributedLoaderTemplate:
    dataset: Any
    batch_size: int
    sampler_drop_last: bool
    sampler_shuffle: bool
    sampler_seed: int
    loader_drop_last: bool
    collate_fn: Any
    timeout: float
    worker_init_fn: Any
    generator: torch.Generator | None
    multiprocessing_context: Any
    in_order: bool
    pin_memory_device: str
    sample_count_fn: Any
    dataset_size: int
    local_samples: int
    total_samples: int
    expected_batches: int
    context: DistributedContext

    @classmethod
    def from_dataloader(
        cls,
        dataloader: DataLoader,
        *,
        context: DistributedContext,
        sample_count_fn: Any = None,
    ) -> DistributedLoaderTemplate:
        if not isinstance(dataloader, DataLoader) or type(dataloader) is not DataLoader:
            raise ConfigurationError(
                "distributed optimization requires a standard torch.utils.data.DataLoader"
            )
        dataset = dataloader.dataset
        if dataset is None:
            raise DatasetError("dataloader has no dataset")
        dataset_size = map_dataset_length(dataset)
        if dataloader.batch_size is None:
            raise ConfigurationError("distributed optimization requires a fixed batch_size")
        if dataloader.batch_size < 1:
            raise ConfigurationError("dataloader batch_size must be positive")
        batch_sampler = dataloader.batch_sampler
        sampler = dataloader.sampler
        if batch_sampler is not None and (
            type(batch_sampler) is not BatchSampler
            or batch_sampler.sampler is not sampler
            or batch_sampler.batch_size != dataloader.batch_size
            or batch_sampler.drop_last != dataloader.drop_last
        ):
            raise ConfigurationError(
                "custom batch samplers and batch_sampler construction are not supported "
                "in distributed mode"
            )
        if type(sampler) is not DistributedSampler:
            raise ConfigurationError(
                "distributed optimization requires the standard torch.utils.data.DistributedSampler"
            )
        if int(sampler.num_replicas) != context.world_size:
            raise ConfigurationError(
                "DistributedSampler.num_replicas must equal the process-group world size; "
                f"got {sampler.num_replicas} and {context.world_size}"
            )
        if int(sampler.rank) != context.rank:
            raise ConfigurationError(
                "DistributedSampler.rank must equal the current process-group rank; "
                f"got {sampler.rank} and {context.rank}"
            )
        if not isinstance(sampler.shuffle, bool):
            raise ConfigurationError("DistributedSampler.shuffle must be a boolean")
        if isinstance(sampler.seed, bool) or not isinstance(sampler.seed, int):
            raise ConfigurationError("DistributedSampler.seed must be an integer")
        if not isinstance(sampler.drop_last, bool):
            raise ConfigurationError("DistributedSampler.drop_last must be a boolean")
        if not callable(getattr(sampler, "set_epoch", None)):
            raise ConfigurationError("DistributedSampler must provide set_epoch(epoch)")
        if sample_count_fn is not None and not callable(sample_count_fn):
            raise ConfigurationError("sample_count_fn must be callable or None")

        local_samples = int(sampler.num_samples)
        total_samples = int(sampler.total_size)
        if local_samples < 1:
            raise DatasetError(
                "DistributedSampler produces no samples for this rank; increase the dataset "
                "size or reduce the number of ranks"
            )
        expected_batches = _expected_batches(
            local_samples,
            dataloader.batch_size,
            dataloader.drop_last,
        )
        if expected_batches < 2:
            raise DatasetError(
                "distributed optimization requires at least two local batches per rank; "
                f"rank {context.rank} produces {expected_batches}"
            )
        return cls(
            dataset=dataset,
            batch_size=int(dataloader.batch_size),
            sampler_drop_last=bool(sampler.drop_last),
            sampler_shuffle=bool(sampler.shuffle),
            sampler_seed=int(sampler.seed),
            loader_drop_last=bool(dataloader.drop_last),
            collate_fn=dataloader.collate_fn,
            timeout=dataloader.timeout,
            worker_init_fn=dataloader.worker_init_fn,
            generator=dataloader.generator,
            multiprocessing_context=dataloader.multiprocessing_context,
            in_order=getattr(dataloader, "in_order", True),
            pin_memory_device=getattr(dataloader, "pin_memory_device", ""),
            sample_count_fn=sample_count_fn,
            dataset_size=dataset_size,
            local_samples=local_samples,
            total_samples=total_samples,
            expected_batches=expected_batches,
            context=context,
        )

    @property
    def padding_samples(self) -> int:
        return max(0, self.total_samples - self.dataset_size)

    @property
    def dropped_samples(self) -> int:
        return max(0, self.dataset_size - self.total_samples)

    def sampler_for_epoch(self, epoch: int) -> _EpochDistributedSampler:
        sampler = self._new_sampler()
        return _EpochDistributedSampler(sampler, epoch)

    def production_sampler_for_epoch(self, epoch: int) -> DistributedSampler:
        sampler = self._new_sampler()
        sampler.set_epoch(int(epoch))
        return sampler

    def _new_sampler(self) -> DistributedSampler:
        return DistributedSampler(
            self.dataset,
            num_replicas=self.context.world_size,
            rank=self.context.rank,
            shuffle=self.sampler_shuffle,
            seed=self.sampler_seed,
            drop_last=self.sampler_drop_last,
        )

    def build(self, config: LoaderConfig, *, epoch: int = 0) -> DataLoader:
        kwargs: dict[str, Any] = {
            "dataset": self.dataset,
            "batch_size": self.batch_size,
            "sampler": self.production_sampler_for_epoch(epoch),
            "drop_last": self.loader_drop_last,
            "collate_fn": self.collate_fn,
            "timeout": self.timeout,
            "worker_init_fn": self.worker_init_fn,
            "generator": (clone_generator(self.generator) if self.generator is not None else None),
            "in_order": self.in_order,
        }
        kwargs.update(config.to_dataloader_kwargs())
        if config.num_workers > 0 and self.multiprocessing_context is not None:
            kwargs["multiprocessing_context"] = self.multiprocessing_context
        if config.pin_memory and self.pin_memory_device:
            kwargs["pin_memory_device"] = self.pin_memory_device
        return DataLoader(**kwargs)

    def source(self, *, epoch: int, mode: str) -> LoaderSource:
        template = LoaderTemplate(
            dataset=self.dataset,
            batch_size=self.batch_size,
            sampler=self.sampler_for_epoch(epoch),
            batch_sampler=None,
            collate_fn=self.collate_fn,
            drop_last=self.loader_drop_last,
            timeout=self.timeout,
            worker_init_fn=self.worker_init_fn,
            generator=self.generator,
            multiprocessing_context=self.multiprocessing_context,
            in_order=self.in_order,
            pin_memory_device=self.pin_memory_device,
            sample_count_fn=self.sample_count_fn,
        )
        status = "factory_managed" if mode == "training" else "partial"
        isolation = ReproducibilityInfo(
            status=status,
            managed=(
                "distributed_sampler",
                "global_rng",
                "loader",
                "generator",
                "training_environment" if mode == "training" else "sampler",
            ),
            risks=(
                "DistributedSampler is reconstructed per trial and its epoch is set before "
                "every iterator; arbitrary dataset or transform state is not inspected.",
                "Training mode assumes the supplied fresh-state factory creates independent "
                "model, optimizer, and training objects on every rank invocation.",
            ),
            reason=(
                "The distributed adapter owns the standard DistributedSampler and global RNG "
                "isolation. It does not inspect arbitrary dataset, transform, or training "
                "state."
            ),
        )
        return LoaderSource(
            factory=None,
            template=template,
            expected_batches=self.expected_batches,
            unbatched=False,
            batch_size=self.batch_size,
            dataset_size=self.dataset_size,
            sample_count_fn=self.sample_count_fn,
            isolation=isolation,
            input_kind="distributed_dataloader",
        )

    def plan(self, max_batches: int | None) -> BatchPlan:
        batches = (
            self.expected_batches
            if max_batches is None
            else min(self.expected_batches, max_batches)
        )
        return BatchPlan(
            batches=batches,
            steady_samples=0,
            expected_batches=self.expected_batches,
            full_epoch=batches == self.expected_batches,
        )

    def sample_accounting(self) -> dict[str, Any]:
        return {
            "dataset_size": self.dataset_size,
            "local_samples": self.local_samples,
            "total_samples": self.total_samples,
            "unique_dataset_samples": min(self.dataset_size, self.total_samples),
            "local_batches": self.expected_batches,
            "batch_size": self.batch_size,
            "effective_global_batch_size": self.batch_size * self.context.world_size,
            "partial_batch_expected": (
                not self.loader_drop_last and (self.local_samples % self.batch_size != 0)
            ),
            "padding_samples": self.padding_samples,
            "dropped_samples": self.dropped_samples,
            "sampler_drop_last": self.sampler_drop_last,
            "loader_drop_last": self.loader_drop_last,
            "shuffle": self.sampler_shuffle,
            "seed": self.sampler_seed,
        }

    def expected_samples(self, batches: int) -> int | None:
        if self.sample_count_fn is not None:
            return None
        if batches >= self.expected_batches:
            if self.loader_drop_last:
                return self.expected_batches * self.batch_size
            return self.local_samples
        return batches * self.batch_size

    def count_samples(self, batch: Any) -> int:
        return count_batch_samples(batch, unbatched=False, fn=self.sample_count_fn)


def _expected_batches(local_samples: int, batch_size: int, drop_last: bool) -> int:
    if drop_last:
        return local_samples // batch_size
    return int(math.ceil(local_samples / batch_size))
