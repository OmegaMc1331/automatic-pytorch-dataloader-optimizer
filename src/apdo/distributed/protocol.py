from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from apdo.config import LoaderConfig
from apdo.order import derive_seed

DISTRIBUTED_PROTOCOL_VERSION = "1.3"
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
    protocol_version: str = DISTRIBUTED_PROTOCOL_VERSION
    pair_id: str = ""
    mode: str = "loader"
    expected_total_batches: int = 0
    expected_samples_per_rank: int | None = None
    expected_total_samples: int | None = None
    expected_contributions: int | None = None
    comparability_policy: str = "warn"
    fingerprint_required: bool = False

    def local_seed(self, rank: int) -> int:
        return derive_seed(self.seed, "rank", str(rank))

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "experiment_id": self.experiment_id,
            "trial_id": self.trial_id,
            "pair_id": self.pair_id,
            "phase": self.phase,
            "round_index": self.round_index,
            "position": self.position,
            "config": self.config.to_dict(),
            "mode": self.mode,
            "training": self.training,
            "epochs": self.epochs,
            "seed": self.seed,
            "sampler_epoch": self.epoch_base,
            "epoch_base": self.epoch_base,
            "expected_batches": self.expected_batches,
            "expected_total_batches": self.expected_total_batches,
            "expected_samples_per_rank": self.expected_samples_per_rank,
            "expected_total_samples": self.expected_total_samples,
            "expected_contributions": self.expected_contributions,
            "timing_profile": self.timing_profile,
            "selection_metric": self.selection_metric,
            "comparability_policy": self.comparability_policy,
            "fingerprint_required": self.fingerprint_required,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrialSpec:
        protocol_version = str(value.get("protocol_version", ""))
        if protocol_version != DISTRIBUTED_PROTOCOL_VERSION:
            raise ValueError(
                "trial specification protocol mismatch: "
                f"received {protocol_version!r}, expected {DISTRIBUTED_PROTOCOL_VERSION!r}"
            )
        config = value.get("config")
        if not isinstance(config, Mapping):
            raise ValueError("trial spec config must be an object")
        mode = str(value.get("mode", "training" if value.get("training") else "loader"))
        if mode not in {"loader", "training"}:
            raise ValueError(f"trial spec mode must be 'loader' or 'training', got {mode!r}")
        training = bool(value.get("training", mode == "training"))
        if training != (mode == "training"):
            raise ValueError("trial spec mode and training flag disagree")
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
            training=training,
            seed=int(value["seed"]),
            epoch_base=int(value.get("epoch_base", value.get("sampler_epoch", 0))),
            expected_batches=int(value["expected_batches"]),
            timing_profile=str(value["timing_profile"]),
            selection_metric=str(value["selection_metric"]),
            protocol_version=protocol_version,
            pair_id=str(value.get("pair_id", "")),
            mode=mode,
            expected_total_batches=int(
                value.get(
                    "expected_total_batches",
                    int(value["expected_batches"]) * int(value["epochs"]),
                )
            ),
            expected_samples_per_rank=(
                int(value["expected_samples_per_rank"])
                if value.get("expected_samples_per_rank") is not None
                else None
            ),
            expected_total_samples=(
                int(value["expected_total_samples"])
                if value.get("expected_total_samples") is not None
                else None
            ),
            expected_contributions=(
                int(value["expected_contributions"])
                if value.get("expected_contributions") is not None
                else None
            ),
            comparability_policy=str(value.get("comparability_policy", "warn")),
            fingerprint_required=bool(value.get("fingerprint_required", False)),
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
    pair_id: str | None = None,
    expected_contributions: int | None = None,
    expected_samples_per_rank: int | None = None,
    comparability_policy: str = "warn",
    fingerprint_required: bool = False,
) -> TrialSpec:
    base = derive_seed(seed, "distributed-trial", experiment_id, phase, str(round_index))
    epoch_base = derive_seed(base, "epoch") % 100000
    trial_digest = hashlib.sha256(
        f"{experiment_id}|{phase}|{round_index}|{position}|{config.describe()}".encode()
    ).hexdigest()[:16]
    resolved_pair = pair_id or f"{experiment_id}:{phase}:{round_index}"
    mode = "training" if training else "loader"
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
        pair_id=resolved_pair,
        mode=mode,
        expected_total_batches=expected_batches * epochs,
        expected_samples_per_rank=expected_samples_per_rank,
        expected_total_samples=(
            expected_samples_per_rank * epochs if expected_samples_per_rank is not None else None
        ),
        expected_contributions=expected_contributions,
        comparability_policy=comparability_policy,
        fingerprint_required=fingerprint_required,
    )
