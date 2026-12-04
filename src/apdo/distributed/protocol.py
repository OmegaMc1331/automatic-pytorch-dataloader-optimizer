from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from apdo.config import LoaderConfig
from apdo.order import derive_seed

DISTRIBUTED_PROTOCOL_VERSION = "1.1"
TRIAL_PHASES = (
    "search_workers",
    "search_flags",
    "training_finalists",
    "validation_warmup",
    "validation",
)


def build_experiment_id(
    seed: int,
    *,
    backend: str,
    world_size: int,
    dataset_class: str,
    dataset_size: int,
    batch_size: int,
    sampler_seed: int,
    sampler_shuffle: bool,
    sampler_drop_last: bool,
) -> str:
    payload = "|".join(
        [
            str(seed),
            backend,
            str(world_size),
            dataset_class,
            str(dataset_size),
            str(batch_size),
            str(sampler_seed),
            str(sampler_shuffle),
            str(sampler_drop_last),
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"seed{seed}-{digest}"


@dataclass(frozen=True, slots=True)
class TrialSpec:
    experiment_id: str
    trial_id: str
    phase: str
    round_index: int
    position: int
    config: LoaderConfig
    epochs: int
    training: bool
    seed: int
    epoch_base: int
    expected_batches: int
    timing_profile: str
    selection_metric: str

    def local_seed(self, rank: int) -> int:
        return derive_seed(self.seed, "rank", str(rank))

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "trial_id": self.trial_id,
            "phase": self.phase,
            "round_index": self.round_index,
            "position": self.position,
            "config": self.config.to_dict(),
            "epochs": self.epochs,
            "training": self.training,
            "seed": self.seed,
            "epoch_base": self.epoch_base,
            "expected_batches": self.expected_batches,
            "timing_profile": self.timing_profile,
            "selection_metric": self.selection_metric,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrialSpec:
        config = value.get("config")
        if not isinstance(config, Mapping):
            raise ValueError("trial spec config must be an object")
        return cls(
            experiment_id=str(value["experiment_id"]),
            trial_id=str(value["trial_id"]),
            phase=str(value["phase"]),
            round_index=int(value["round_index"]),
            position=int(value["position"]),
            config=LoaderConfig(
                num_workers=int(config.get("num_workers", 0)),
                pin_memory=bool(config.get("pin_memory", False)),
                prefetch_factor=config.get("prefetch_factor"),
                persistent_workers=bool(config.get("persistent_workers", False)),
            ),
            epochs=int(value["epochs"]),
            training=bool(value["training"]),
            seed=int(value["seed"]),
            epoch_base=int(value["epoch_base"]),
            expected_batches=int(value["expected_batches"]),
            timing_profile=str(value["timing_profile"]),
            selection_metric=str(value["selection_metric"]),
        )


def make_trial_spec(
    *,
    experiment_id: str,
    phase: str,
    round_index: int,
    position: int,
    config: LoaderConfig,
    epochs: int,
    training: bool,
    seed: int,
    expected_batches: int,
    timing_profile: str,
    selection_metric: str,
) -> TrialSpec:
    base = derive_seed(seed, "distributed-trial", experiment_id, phase, str(round_index))
    epoch_base = derive_seed(base, "epoch") % 100000
    trial_digest = hashlib.sha256(
        f"{experiment_id}|{phase}|{round_index}|{position}|{config.describe()}".encode()
    ).hexdigest()[:16]
    return TrialSpec(
        experiment_id=experiment_id,
        trial_id=f"{experiment_id}:{phase}:{round_index}:{position}:{trial_digest}",
        phase=phase,
        round_index=round_index,
        position=position,
        config=config,
        epochs=epochs,
        training=training,
        seed=base,
        epoch_base=epoch_base,
        expected_batches=expected_batches,
        timing_profile=timing_profile,
        selection_metric=selection_metric,
    )
