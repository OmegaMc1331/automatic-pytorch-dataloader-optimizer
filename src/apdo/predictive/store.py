from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from apdo._version import __version__
from apdo.config import BENCHMARK_PROTOCOL_VERSION, LoaderConfig
from apdo.diagnostics import classify_failure
from apdo.errors import ConfigurationError
from apdo.predictive.fingerprint import (
    WorkloadFingerprint,
    extract_fingerprint_from_measurement,
    extract_fingerprint_from_profile,
)
from apdo.resources import EnvironmentInfo, GpuInfo

if TYPE_CHECKING:
    from apdo.profiler.report import ProfileResult
    from apdo.report import OptimizationResult

KNOWLEDGE_STORE_SCHEMA_VERSION = "1.0"
DEFAULT_MAX_KNOWLEDGE_RECORDS = 5000
MAX_IMPORT_FILE_BYTES = 50 * 1024 * 1024
MAX_RECORD_LINE_BYTES = 256 * 1024

KNOWLEDGE_POLICIES = ("off", "read", "write", "read_write")
KNOWLEDGE_OUTCOMES = ("succeeded", "failed", "rejected")
KNOWLEDGE_PROVENANCES = (
    "optimization",
    "profile",
    "external_evidence",
    "imported",
    "runtime_observational",
    "runtime_confounded",
)


@dataclass(frozen=True, slots=True)
class KnowledgeRecord:
    record_id: str
    created_at: str
    provenance: str
    campaign_id: str | None
    workload_family: str | None
    protocol_version: str
    apdo_version: str
    environment_signature: str
    workload_signature: str
    fingerprint: WorkloadFingerprint
    config: LoaderConfig
    baseline_config: LoaderConfig
    outcome: str
    validation_status: str
    selection_metric: str
    sustained_throughput: float | None
    amortized_throughput: float | None
    relative_sustained_throughput: float | None
    relative_amortized_throughput: float | None
    median_batch_latency_s: float | None
    trial_duration_s: float | None
    worker_startup_s: float | None
    peak_process_rss_bytes: int | None
    peak_cuda_reserved_bytes: int | None
    error_category: str | None = None
    schema_version: str = KNOWLEDGE_STORE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "created_at": self.created_at,
            "provenance": self.provenance,
            "campaign_id": self.campaign_id,
            "workload_family": self.workload_family,
            "protocol_version": self.protocol_version,
            "apdo_version": self.apdo_version,
            "environment_signature": self.environment_signature,
            "workload_signature": self.workload_signature,
            "fingerprint": self.fingerprint.to_dict(),
            "config": self.config.to_dict(),
            "baseline_config": self.baseline_config.to_dict(),
            "outcome": self.outcome,
            "validation_status": self.validation_status,
            "selection_metric": self.selection_metric,
            "sustained_throughput": self.sustained_throughput,
            "amortized_throughput": self.amortized_throughput,
            "relative_sustained_throughput": self.relative_sustained_throughput,
            "relative_amortized_throughput": self.relative_amortized_throughput,
            "median_batch_latency_s": self.median_batch_latency_s,
            "trial_duration_s": self.trial_duration_s,
            "worker_startup_s": self.worker_startup_s,
            "peak_process_rss_bytes": self.peak_process_rss_bytes,
            "peak_cuda_reserved_bytes": self.peak_cuda_reserved_bytes,
            "error_category": self.error_category,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> KnowledgeRecord:
        if not isinstance(payload, Mapping):
            raise ValueError("knowledge record must be a JSON object")
        schema = payload.get("schema_version")
        if schema != KNOWLEDGE_STORE_SCHEMA_VERSION:
            raise ValueError(f"unsupported knowledge record schema version: {schema!r}")
        provenance = _req_str(payload.get("provenance"), "provenance")
        if provenance not in KNOWLEDGE_PROVENANCES:
            raise ValueError(f"unsupported provenance: {provenance!r}")
        outcome = _req_str(payload.get("outcome"), "outcome")
        if outcome not in KNOWLEDGE_OUTCOMES:
            raise ValueError(f"unsupported outcome: {outcome!r}")
        selection_metric = _req_str(payload.get("selection_metric"), "selection_metric")
        if selection_metric not in {"sustained", "amortized"}:
            raise ValueError(f"unsupported selection_metric: {selection_metric!r}")

        fp_raw = payload.get("fingerprint")
        if not isinstance(fp_raw, Mapping):
            raise ValueError("fingerprint must be a JSON object")
        fingerprint = WorkloadFingerprint.from_dict(fp_raw)
        config = _parse_config(payload.get("config"), "config")
        baseline_config = _parse_config(payload.get("baseline_config"), "baseline_config")

        record_id = _req_str(payload.get("record_id"), "record_id")
        if len(record_id) > 128:
            raise ValueError("record_id exceeds 128 characters")
        return cls(
            record_id=record_id,
            created_at=_req_str(payload.get("created_at"), "created_at"),
            provenance=provenance,
            campaign_id=_opt_str(payload.get("campaign_id")),
            workload_family=_opt_str(payload.get("workload_family")),
            protocol_version=_req_str(payload.get("protocol_version"), "protocol_version"),
            apdo_version=_req_str(payload.get("apdo_version"), "apdo_version"),
            environment_signature=_req_str(
                payload.get("environment_signature"), "environment_signature"
            ),
            workload_signature=_req_str(payload.get("workload_signature"), "workload_signature"),
            fingerprint=fingerprint,
            config=config,
            baseline_config=baseline_config,
            outcome=outcome,
            validation_status=_req_str(payload.get("validation_status"), "validation_status"),
            selection_metric=selection_metric,
            sustained_throughput=_opt_float(payload.get("sustained_throughput"), minimum=0.0),
            amortized_throughput=_opt_float(payload.get("amortized_throughput"), minimum=0.0),
            relative_sustained_throughput=_opt_float(
                payload.get("relative_sustained_throughput"), minimum=0.0, maximum=10000.0
            ),
            relative_amortized_throughput=_opt_float(
                payload.get("relative_amortized_throughput"), minimum=0.0, maximum=10000.0
            ),
            median_batch_latency_s=_opt_float(payload.get("median_batch_latency_s"), minimum=0.0),
            trial_duration_s=_opt_float(payload.get("trial_duration_s"), minimum=0.0),
            worker_startup_s=_opt_float(payload.get("worker_startup_s"), minimum=0.0),
            peak_process_rss_bytes=_opt_int(payload.get("peak_process_rss_bytes"), minimum=0),
            peak_cuda_reserved_bytes=_opt_int(payload.get("peak_cuda_reserved_bytes"), minimum=0),
            error_category=_opt_str(payload.get("error_category")),
            schema_version=schema,
        )


@dataclass(frozen=True, slots=True)
class KnowledgeStoreSummary:
    directory: str
    schema_version: str
    total_records: int
    succeeded_records: int
    failed_records: int
    rejected_records: int
    distinct_workloads: int
    distinct_environments: int
    distinct_families: int
    protocol_versions: tuple[str, ...]
    corrupted_lines: int
    incompatible_lines: int
    size_bytes: int
    max_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "schema_version": self.schema_version,
            "total_records": self.total_records,
            "succeeded_records": self.succeeded_records,
            "failed_records": self.failed_records,
            "rejected_records": self.rejected_records,
            "distinct_workloads": self.distinct_workloads,
            "distinct_environments": self.distinct_environments,
            "distinct_families": self.distinct_families,
            "protocol_versions": list(self.protocol_versions),
            "corrupted_lines": self.corrupted_lines,
            "incompatible_lines": self.incompatible_lines,
            "size_bytes": self.size_bytes,
            "max_records": self.max_records,
        }

    def summary(self) -> str:
        lines = [
            f"APDO Knowledge Store: {self.directory}",
            f"  schema: {self.schema_version}; size: {self.size_bytes:,} B "
            f"(limit {self.max_records} records)",
            f"  records: {self.total_records} total "
            f"({self.succeeded_records} succeeded, {self.failed_records} failed, "
            f"{self.rejected_records} rejected)",
            f"  coverage: {self.distinct_workloads} workloads, "
            f"{self.distinct_environments} environments, {self.distinct_families} families",
            f"  protocols: {', '.join(self.protocol_versions) or 'none'}",
        ]
        if self.corrupted_lines or self.incompatible_lines:
            lines.append(
                f"  skipped on read: {self.corrupted_lines} corrupted, "
                f"{self.incompatible_lines} incompatible"
            )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ImportReport:
    source_path: str
    imported: int
    deduplicated: int
    rejected_malformed: int
    rejected_incompatible: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "imported": self.imported,
            "deduplicated": self.deduplicated,
            "rejected_malformed": self.rejected_malformed,
            "rejected_incompatible": self.rejected_incompatible,
        }


def resolve_knowledge_directory(directory: str | Path | None = None) -> Path:
    if directory is not None:
        return Path(directory).expanduser()
    return Path.home() / ".apdo" / "knowledge"


def validate_knowledge_policy(policy: str) -> None:
    if policy not in KNOWLEDGE_POLICIES:
        raise ConfigurationError(f"knowledge_policy must be one of {KNOWLEDGE_POLICIES}")


def compute_record_id(
    *,
    provenance: str,
    campaign_id: str | None,
    protocol_version: str,
    environment_signature: str,
    workload_signature: str,
    config: LoaderConfig,
    baseline_config: LoaderConfig,
    outcome: str,
    selection_metric: str,
) -> str:
    payload = {
        "provenance": provenance,
        "campaign_id": campaign_id,
        "protocol_version": protocol_version,
        "environment_signature": environment_signature,
        "workload_signature": workload_signature,
        "config": config.to_dict(),
        "baseline_config": baseline_config.to_dict(),
        "outcome": outcome,
        "selection_metric": selection_metric,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class KnowledgeStore:
    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        max_records: int = DEFAULT_MAX_KNOWLEDGE_RECORDS,
    ) -> None:
        if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1:
            raise ConfigurationError("max_records must be a positive integer")
        self.directory = resolve_knowledge_directory(directory)
        self.max_records = max_records
        self._records_path = self.directory / "records.jsonl"
        self._lock_path = self.directory / ".knowledge.lock"

    @property
    def records_path(self) -> Path:
        return self._records_path

    def load_all(self) -> tuple[tuple[KnowledgeRecord, ...], int, int]:
        if not self._records_path.is_file():
            return (), 0, 0
        records: dict[str, KnowledgeRecord] = {}
        corrupted = 0
        incompatible = 0
        try:
            with self._records_path.open("rb") as handle:
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    if len(stripped) > MAX_RECORD_LINE_BYTES:
                        corrupted += 1
                        continue
                    try:
                        obj = json.loads(stripped.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        corrupted += 1
                        continue
                    if not isinstance(obj, Mapping):
                        corrupted += 1
                        continue
                    schema = obj.get("schema_version")
                    if schema != KNOWLEDGE_STORE_SCHEMA_VERSION:
                        incompatible += 1
                        continue
                    try:
                        rec = KnowledgeRecord.from_dict(obj)
                    except (ValueError, TypeError, ConfigurationError):
                        corrupted += 1
                        continue
                    records[rec.record_id] = rec
        except OSError:
            return (), corrupted, incompatible
        ordered = sorted(records.values(), key=lambda r: r.created_at)
        return tuple(ordered), corrupted, incompatible

    def list_records(
        self,
        *,
        outcome: str | None = None,
        protocol_version: str | None = None,
        device_type: str | None = None,
        benchmark_mode: str | None = None,
        workload_family: str | None = None,
    ) -> tuple[KnowledgeRecord, ...]:
        records, _, _ = self.load_all()
        filtered: list[KnowledgeRecord] = []
        for rec in records:
            if outcome is not None and rec.outcome != outcome:
                continue
            if protocol_version is not None and rec.protocol_version != protocol_version:
                continue
            if device_type is not None and rec.fingerprint.device_type != device_type:
                continue
            if benchmark_mode is not None and rec.fingerprint.benchmark_mode != benchmark_mode:
                continue
            if workload_family is not None and rec.workload_family != workload_family:
                continue
            filtered.append(rec)
        return tuple(filtered)

    def add_records(self, new_records: Sequence[KnowledgeRecord]) -> int:
        if not new_records:
            return 0
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._exclusive_lock():
            existing, _, _ = self.load_all()
            by_id: dict[str, KnowledgeRecord] = {rec.record_id: rec for rec in existing}
            added = 0
            for rec in new_records:
                if rec.record_id not in by_id:
                    added += 1
                by_id[rec.record_id] = rec
            pruned = self._prune_records(list(by_id.values()))
            self._write_records_atomic(pruned)
            return added

    def ingest_optimization_result(
        self,
        result: OptimizationResult,
        *,
        campaign_id: str | None = None,
        workload_family: str | None = None,
        provenance: str = "optimization",
    ) -> int:
        records = records_from_optimization_result(
            result,
            campaign_id=campaign_id,
            workload_family=workload_family,
            provenance=provenance,
        )
        return self.add_records(records)

    def ingest_profile_result(
        self,
        profile_result: ProfileResult,
        *,
        campaign_id: str | None = None,
        workload_family: str | None = None,
        provenance: str = "profile",
    ) -> int:
        record = record_from_profile_result(
            profile_result,
            campaign_id=campaign_id,
            workload_family=workload_family,
            provenance=provenance,
        )
        return self.add_records((record,))

    def delete(self, record_ids: Sequence[str]) -> int:
        id_set = set(record_ids)
        if not id_set or not self._records_path.is_file():
            return 0
        with self._exclusive_lock():
            existing, _, _ = self.load_all()
            kept = [rec for rec in existing if rec.record_id not in id_set]
            removed = len(existing) - len(kept)
            if removed > 0:
                self._write_records_atomic(kept)
            return removed

    def clear(self) -> int:
        if not self._records_path.is_file():
            return 0
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._exclusive_lock():
            existing, _, _ = self.load_all()
            count = len(existing)
            try:
                self._records_path.unlink()
            except FileNotFoundError:
                return 0
            return count

    def inspect(self) -> KnowledgeStoreSummary:
        records, corrupted, incompatible = self.load_all()
        size_bytes = self._records_path.stat().st_size if self._records_path.is_file() else 0
        succeeded = sum(1 for r in records if r.outcome == "succeeded")
        failed = sum(1 for r in records if r.outcome == "failed")
        rejected = sum(1 for r in records if r.outcome == "rejected")
        workloads = len({r.workload_signature for r in records})
        envs = len({r.environment_signature for r in records})
        families = len({r.workload_family for r in records if r.workload_family})
        protocols = tuple(sorted({r.protocol_version for r in records}))
        return KnowledgeStoreSummary(
            directory=str(self.directory),
            schema_version=KNOWLEDGE_STORE_SCHEMA_VERSION,
            total_records=len(records),
            succeeded_records=succeeded,
            failed_records=failed,
            rejected_records=rejected,
            distinct_workloads=workloads,
            distinct_environments=envs,
            distinct_families=families,
            protocol_versions=protocols,
            corrupted_lines=corrupted,
            incompatible_lines=incompatible,
            size_bytes=size_bytes,
            max_records=self.max_records,
        )

    def export_json(self, path: str | Path) -> int:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        records, _, _ = self.load_all()
        payload = {
            "schema_version": KNOWLEDGE_STORE_SCHEMA_VERSION,
            "apdo_version": __version__,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "record_count": len(records),
            "records": [rec.to_dict() for rec in records],
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".apdo-export-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return len(records)

    def import_json(self, path: str | Path) -> ImportReport:
        source = Path(path)
        if not source.is_file():
            raise ConfigurationError(f"import file does not exist: {source}")
        size = source.stat().st_size
        if size > MAX_IMPORT_FILE_BYTES:
            raise ConfigurationError(
                f"import file exceeds safety limit ({size} > {MAX_IMPORT_FILE_BYTES} bytes)"
            )
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"could not parse import JSON: {exc}") from exc

        if not isinstance(payload, Mapping):
            raise ConfigurationError("import JSON must be a top-level object")
        if payload.get("schema_version") != KNOWLEDGE_STORE_SCHEMA_VERSION:
            raise ConfigurationError(
                f"unsupported import schema version: {payload.get('schema_version')!r}"
            )
        raw_records = payload.get("records")
        if not isinstance(raw_records, list):
            raise ConfigurationError("import JSON 'records' field must be a list")

        valid_records: list[KnowledgeRecord] = []
        rejected_malformed = 0
        rejected_incompatible = 0
        for item in raw_records:
            if not isinstance(item, Mapping):
                rejected_malformed += 1
                continue
            if item.get("schema_version") != KNOWLEDGE_STORE_SCHEMA_VERSION:
                rejected_incompatible += 1
                continue
            try:
                rec = KnowledgeRecord.from_dict(item)
            except (ValueError, TypeError, ConfigurationError):
                rejected_malformed += 1
                continue
            valid_records.append(rec)

        existing, _, _ = self.load_all()
        existing_ids = {r.record_id for r in existing}
        added = self.add_records(valid_records)
        deduped = sum(1 for rec in valid_records if rec.record_id in existing_ids)
        return ImportReport(
            source_path=str(source),
            imported=added,
            deduplicated=deduped,
            rejected_malformed=rejected_malformed,
            rejected_incompatible=rejected_incompatible,
        )

    def record_runtime_observations(
        self,
        *,
        epochs: Sequence[Any],
        transitions: Sequence[Any],
        drift_events: Sequence[Any],
        failed_configs: Sequence[LoaderConfig],
        rejected_configs: Sequence[LoaderConfig],
        environment: EnvironmentInfo,
        device: Any,
        input_kind: str,
        dataset_size: int | None,
        batch_size: int | None,
        expected_batches: int | None,
        sampler_type: str | None,
        drop_last: bool | None,
        has_custom_collate: bool | None,
        planned_epochs: int | None,
        initial_config: LoaderConfig,
        campaign_id: str | None = None,
        workload_family: str | None = None,
    ) -> int:
        from apdo.runtime.monitor import extract_fingerprint_from_runtime

        if not epochs:
            return 0

        drift_epochs = {int(ev.epoch) for ev in drift_events}
        clean_initial = [
            e
            for e in epochs
            if e.completed_cleanly and e.config == initial_config and e.epoch not in drift_epochs
        ]
        ref_epoch = clean_initial[0] if clean_initial else epochs[0]
        base_fp = extract_fingerprint_from_runtime(
            epoch_metrics=ref_epoch,
            environment=environment,
            device=device,
            input_kind=input_kind,
            dataset_size=dataset_size,
            batch_size=batch_size,
            expected_batches=expected_batches,
            sampler_type=sampler_type,
            drop_last=drop_last,
            has_custom_collate=has_custom_collate,
            planned_epochs=planned_epochs,
        )
        base_sus = base_fp.baseline_sustained_throughput
        base_amo = base_fp.baseline_amortized_throughput
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        resolved_campaign = campaign_id or f"runtime-{now.strftime('%Y%m%dT%H%M%SZ')}"

        rejected_set = set(rejected_configs)
        failed_set = set(failed_configs)
        records: list[KnowledgeRecord] = []

        by_cfg: dict[LoaderConfig, list[Any]] = {}
        for ep in epochs:
            by_cfg.setdefault(ep.config, []).append(ep)

        for cfg, cfg_epochs in by_cfg.items():
            clean_eps = [e for e in cfg_epochs if e.completed_cleanly]
            has_confound = any(
                (not e.completed_cleanly) or (e.epoch in drift_epochs) for e in cfg_epochs
            )
            rep = clean_eps[-1] if clean_eps else cfg_epochs[-1]

            if cfg in failed_set:
                outcome = "failed"
                val_status = "runtime_failed"
                provenance = "runtime_observational"
            elif cfg in rejected_set:
                outcome = "rejected"
                val_status = "runtime_rejected"
                provenance = "runtime_observational"
            elif has_confound or not clean_eps:
                outcome = "succeeded"
                val_status = "runtime_confounded"
                provenance = "runtime_confounded"
            else:
                outcome = "succeeded"
                val_status = "runtime_observational"
                provenance = "runtime_observational"

            sus = rep.batch_latency.throughput_samples_per_s or rep.loader_throughput
            amo = rep.sample_throughput
            rel_sus = (
                sus / base_sus
                if (sus is not None and base_sus is not None and base_sus > 0.0)
                else None
            )
            rel_amo = (
                amo / base_amo
                if (amo is not None and base_amo is not None and base_amo > 0.0)
                else None
            )
            rec_id = compute_record_id(
                provenance=provenance,
                campaign_id=resolved_campaign,
                protocol_version=BENCHMARK_PROTOCOL_VERSION,
                environment_signature=base_fp.environment_signature,
                workload_signature=base_fp.workload_signature,
                config=cfg,
                baseline_config=initial_config,
                outcome=outcome,
                selection_metric="amortized",
            )
            records.append(
                KnowledgeRecord(
                    record_id=rec_id,
                    created_at=now_iso,
                    provenance=provenance,
                    campaign_id=resolved_campaign,
                    workload_family=workload_family,
                    protocol_version=BENCHMARK_PROTOCOL_VERSION,
                    apdo_version=__version__,
                    environment_signature=base_fp.environment_signature,
                    workload_signature=base_fp.workload_signature,
                    fingerprint=base_fp,
                    config=cfg,
                    baseline_config=initial_config,
                    outcome=outcome,
                    validation_status=val_status,
                    selection_metric="amortized",
                    sustained_throughput=sus,
                    amortized_throughput=amo,
                    relative_sustained_throughput=rel_sus,
                    relative_amortized_throughput=rel_amo,
                    median_batch_latency_s=rep.batch_latency.median_s,
                    trial_duration_s=rep.epoch_wall_s,
                    worker_startup_s=rep.worker_startup_estimate_s,
                    peak_process_rss_bytes=rep.parent_peak_rss_bytes,
                    peak_cuda_reserved_bytes=rep.cuda_reserved_bytes,
                    error_category=None,
                )
            )

        for fcfg in failed_set:
            if fcfg in by_cfg:
                continue
            err_cat = next(
                (
                    classify_failure(Exception(t.recovered_from_error))
                    for t in transitions
                    if t.recovered_from_error and t.kind == "safe_fallback"
                ),
                "runtime_transition_error",
            )
            rec_id = compute_record_id(
                provenance="runtime_observational",
                campaign_id=resolved_campaign,
                protocol_version=BENCHMARK_PROTOCOL_VERSION,
                environment_signature=base_fp.environment_signature,
                workload_signature=base_fp.workload_signature,
                config=fcfg,
                baseline_config=initial_config,
                outcome="failed",
                selection_metric="amortized",
            )
            records.append(
                KnowledgeRecord(
                    record_id=rec_id,
                    created_at=now_iso,
                    provenance="runtime_observational",
                    campaign_id=resolved_campaign,
                    workload_family=workload_family,
                    protocol_version=BENCHMARK_PROTOCOL_VERSION,
                    apdo_version=__version__,
                    environment_signature=base_fp.environment_signature,
                    workload_signature=base_fp.workload_signature,
                    fingerprint=base_fp,
                    config=fcfg,
                    baseline_config=initial_config,
                    outcome="failed",
                    validation_status="runtime_failed",
                    selection_metric="amortized",
                    sustained_throughput=None,
                    amortized_throughput=None,
                    relative_sustained_throughput=None,
                    relative_amortized_throughput=None,
                    median_batch_latency_s=None,
                    trial_duration_s=None,
                    worker_startup_s=None,
                    peak_process_rss_bytes=None,
                    peak_cuda_reserved_bytes=None,
                    error_category=err_cat,
                )
            )

        return self.add_records(records)

    def _prune_records(self, records: list[KnowledgeRecord]) -> list[KnowledgeRecord]:
        if len(records) <= self.max_records:
            return sorted(records, key=lambda r: r.created_at)

        # Prefer retaining validated and succeeded records over unvalidated older ones
        def _priority(rec: KnowledgeRecord) -> tuple[int, str]:
            tier = (
                2
                if rec.validation_status == "confirmed"
                else (1 if rec.outcome == "succeeded" else 0)
            )
            return (tier, rec.created_at)

        ranked = sorted(records, key=_priority, reverse=True)[: self.max_records]
        return sorted(ranked, key=lambda r: r.created_at)

    def _write_records_atomic(self, records: Sequence[KnowledgeRecord]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.directory, prefix=".records-", suffix=".jsonl.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                for rec in records:
                    line = json.dumps(
                        rec.to_dict(),
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._records_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    @contextlib.contextmanager
    def _exclusive_lock(self, timeout_s: float = 10.0) -> Iterator[None]:
        self.directory.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout_s
        with self._lock_path.open("a+b") as lock_file:
            if sys.platform == "win32":
                import msvcrt

                if lock_file.tell() == 0:
                    lock_file.write(b"\x00")
                    lock_file.flush()
                locked = False
                while not locked:
                    try:
                        lock_file.seek(0)
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"timed out waiting for knowledge store lock: {self._lock_path}"
                            ) from None
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    with contextlib.suppress(OSError):
                        lock_file.seek(0)
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                locked = False
                while not locked:
                    try:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"timed out waiting for knowledge store lock: {self._lock_path}"
                            ) from None
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def records_from_optimization_result(
    result: OptimizationResult,
    *,
    campaign_id: str | None = None,
    workload_family: str | None = None,
    provenance: str = "optimization",
) -> tuple[KnowledgeRecord, ...]:
    training_mode = result.settings.benchmark_mode == "training"
    baseline_cfg = result.settings.initial_config
    baseline_meas = next(
        (
            m
            for m in result.measurements
            if m.succeeded
            and m.config == baseline_cfg
            and m.training == training_mode
            and m.summary is not None
        ),
        None,
    )
    if baseline_meas is None:
        return ()

    baseline_fp = extract_fingerprint_from_measurement(
        baseline_meas,
        environment=result.environment,
        settings=result.settings,
        source=result.loader_source,
        diagnostic=None,
    )
    base_sus = baseline_fp.baseline_sustained_throughput
    base_amo = baseline_fp.baseline_amortized_throughput
    created_at = result.started_at.isoformat()
    resolved_campaign = campaign_id or f"opt-{result.started_at.strftime('%Y%m%dT%H%M%SZ')}"

    val = result.validation
    records: list[KnowledgeRecord] = []
    seen_configs: set[LoaderConfig] = set()
    for meas in result.measurements:
        if meas.training != training_mode:
            continue
        if meas.config in seen_configs:
            continue
        seen_configs.add(meas.config)

        if not meas.succeeded or meas.summary is None:
            diag = classify_failure(
                meas.error_type, meas.error_message, num_workers=meas.config.num_workers
            )
            outcome = "failed"
            val_status = "failed"
            sus = None
            amo = None
            rel_sus = None
            rel_amo = None
            med_lat = None
            trial_dur = None
            startup_s = None
            peak_rss = None
            peak_cuda = None
            err_cat = diag.category
        else:
            s = meas.summary
            sus = s.median_sustained_throughput or s.median_throughput
            amo = s.median_amortized_throughput
            rel_sus = (
                sus / base_sus
                if sus is not None and base_sus is not None and base_sus > 0.0
                else None
            )
            rel_amo = (
                amo / base_amo
                if amo is not None and base_amo is not None and base_amo > 0.0
                else None
            )
            med_lat = s.median_latency_s
            trial_dur = s.median_total_elapsed_s
            startup_s = s.median_startup_s
            peak_rss = s.peak_process_rss_bytes
            peak_cuda = None
            err_cat = None

            if meas.config == val.candidate_config and meas.config != baseline_cfg:
                val_status = val.status
                outcome = (
                    "rejected" if val.status in {"not_confirmed", "regression"} else "succeeded"
                )
            else:
                val_status = "search_only"
                outcome = "succeeded"

        rec_id = compute_record_id(
            provenance=provenance,
            campaign_id=resolved_campaign,
            protocol_version=result.settings.protocol_version,
            environment_signature=baseline_fp.environment_signature,
            workload_signature=baseline_fp.workload_signature,
            config=meas.config,
            baseline_config=baseline_cfg,
            outcome=outcome,
            selection_metric=result.settings.selection_metric,
        )
        records.append(
            KnowledgeRecord(
                record_id=rec_id,
                created_at=created_at,
                provenance=provenance,
                campaign_id=resolved_campaign,
                workload_family=workload_family,
                protocol_version=result.settings.protocol_version,
                apdo_version=result.version,
                environment_signature=baseline_fp.environment_signature,
                workload_signature=baseline_fp.workload_signature,
                fingerprint=baseline_fp,
                config=meas.config,
                baseline_config=baseline_cfg,
                outcome=outcome,
                validation_status=val_status,
                selection_metric=result.settings.selection_metric,
                sustained_throughput=sus,
                amortized_throughput=amo,
                relative_sustained_throughput=rel_sus,
                relative_amortized_throughput=rel_amo,
                median_batch_latency_s=med_lat,
                trial_duration_s=trial_dur,
                worker_startup_s=startup_s,
                peak_process_rss_bytes=peak_rss,
                peak_cuda_reserved_bytes=peak_cuda,
                error_category=err_cat,
            )
        )
    return tuple(records)


def record_from_profile_result(
    profile_result: ProfileResult,
    *,
    campaign_id: str | None = None,
    workload_family: str | None = None,
    provenance: str = "profile",
) -> KnowledgeRecord:
    fp = extract_fingerprint_from_profile(profile_result)
    created_at = profile_result.started_at.isoformat()
    resolved_campaign = (
        campaign_id or f"prof-{profile_result.started_at.strftime('%Y%m%dT%H%M%SZ')}"
    )
    cuda_res = (
        profile_result.resource_usage.cuda_memory.peak_reserved_observed_bytes
        if profile_result.resource_usage.cuda_memory is not None
        else None
    )
    rec_id = compute_record_id(
        provenance=provenance,
        campaign_id=resolved_campaign,
        protocol_version=BENCHMARK_PROTOCOL_VERSION,
        environment_signature=fp.environment_signature,
        workload_signature=fp.workload_signature,
        config=profile_result.config,
        baseline_config=profile_result.config,
        outcome="succeeded",
        selection_metric="sustained",
    )
    return KnowledgeRecord(
        record_id=rec_id,
        created_at=created_at,
        provenance=provenance,
        campaign_id=resolved_campaign,
        workload_family=workload_family,
        protocol_version=BENCHMARK_PROTOCOL_VERSION,
        apdo_version=profile_result.version,
        environment_signature=fp.environment_signature,
        workload_signature=fp.workload_signature,
        fingerprint=fp,
        config=profile_result.config,
        baseline_config=profile_result.config,
        outcome="succeeded",
        validation_status="profile_only",
        selection_metric="sustained",
        sustained_throughput=profile_result.metrics.sustained_throughput_samples_per_s,
        amortized_throughput=profile_result.metrics.amortized_throughput_samples_per_s,
        relative_sustained_throughput=1.0,
        relative_amortized_throughput=1.0,
        median_batch_latency_s=profile_result.metrics.batch_latency.median_s,
        trial_duration_s=profile_result.metrics.trial_elapsed_s,
        worker_startup_s=profile_result.metrics.lifecycle.first_epoch_startup_s,
        peak_process_rss_bytes=profile_result.resource_usage.parent_peak_rss_bytes,
        peak_cuda_reserved_bytes=cuda_res,
        error_category=None,
    )


def records_from_report_dict(
    payload: Mapping[str, Any],
    *,
    campaign_id: str | None = None,
    workload_family: str | None = None,
    provenance: str = "external_evidence",
) -> tuple[KnowledgeRecord, ...]:
    if payload.get("schema_version") != 5:
        return ()
    settings_d = payload.get("settings") or {}
    env_d = payload.get("environment") or {}
    configs_d = payload.get("configurations") or []
    protocol_d = payload.get("protocol") or {}
    baseline_d = payload.get("baseline") or {}
    val_d = payload.get("validation") or {}
    diag_d = payload.get("workload_diagnostic") or {}
    if not configs_d or not isinstance(baseline_d, Mapping):
        return ()

    protocol_version = str(protocol_d.get("protocol_version") or BENCHMARK_PROTOCOL_VERSION)
    apdo_version = str(payload.get("apdo_version") or __version__)
    created_at = str(payload.get("started_at_utc") or datetime.now(timezone.utc).isoformat())
    mode = str(settings_d.get("benchmark_mode") or "loader")
    selection_metric = str(settings_d.get("selection_metric") or "sustained")
    training_mode = mode == "training"

    try:
        baseline_cfg = _parse_config(baseline_d.get("config"), "baseline.config")
    except (ValueError, ConfigurationError):
        return ()

    base_summary_d = (
        baseline_d.get("training_summary")
        if training_mode and baseline_d.get("training_summary")
        else baseline_d.get("search_summary")
    )
    if not isinstance(base_summary_d, Mapping):
        return ()

    base_sus = _opt_float(
        base_summary_d.get("median_sustained_throughput")
        or base_summary_d.get("median_throughput"),
        minimum=0.0,
    )
    base_amo = _opt_float(base_summary_d.get("median_amortized_throughput"), minimum=0.0)

    cuda_devices = tuple(
        GpuInfo(
            index=int(g.get("index", 0)),
            name=str(g.get("name", "unknown")),
            total_memory_bytes=int(g.get("total_memory_bytes", 1)),
            capability=(
                int(g.get("capability", [0, 0])[0]),
                int(g.get("capability", [0, 0])[1]),
            ),
        )
        for g in (env_d.get("cuda_devices") or ())
        if isinstance(g, Mapping)
    )
    env = EnvironmentInfo(
        python_version=str(env_d.get("python_version") or "3.10.0"),
        python_implementation=str(env_d.get("python_implementation") or "CPython"),
        platform=str(env_d.get("platform") or "unknown"),
        machine=str(env_d.get("machine") or "unknown"),
        processor=str(env_d.get("processor") or "unknown"),
        cpu_count=max(1, int(env_d.get("cpu_count") or 1)),
        cpu_affinity_count=_opt_int(env_d.get("cpu_affinity_count"), minimum=1),
        torch_version=str(env_d.get("torch_version") or "2.10.0"),
        cuda_available=bool(env_d.get("cuda_available", False)),
        cuda_version=_opt_str(env_d.get("cuda_version")),
        cuda_devices=cuda_devices,
        total_memory_bytes=_opt_int(env_d.get("total_memory_bytes"), minimum=1),
        available_memory_bytes=_opt_int(env_d.get("available_memory_bytes"), minimum=0),
        torch_num_threads=max(1, int(env_d.get("torch_num_threads") or 1)),
        effective_cpu_count=max(
            1, int(env_d.get("effective_cpu_count") or env_d.get("cpu_count") or 1)
        ),
        multiprocessing_start_method=str(env_d.get("multiprocessing_start_method") or "spawn"),
        cgroup_memory_limit_bytes=_opt_int(env_d.get("cgroup_memory_limit_bytes"), minimum=1),
        cgroup_cpu_limit=_opt_float(env_d.get("cgroup_cpu_limit"), minimum=0.0),
    )

    device_str = str(settings_d.get("device") or "cpu")
    device_type = "cuda" if device_str.startswith("cuda") else "cpu"
    gpu_name = cuda_devices[0].name if device_type == "cuda" and cuda_devices else None
    gpu_mem = cuda_devices[0].total_memory_bytes if device_type == "cuda" and cuda_devices else None
    med_lat = _opt_float(base_summary_d.get("median_latency_s"), minimum=0.0)
    p95_lat = _opt_float(base_summary_d.get("p95_latency_s"), minimum=0.0)
    tail_ratio = (p95_lat / med_lat) if med_lat and p95_lat and med_lat > 0.0 else None
    startup_s = _opt_float(base_summary_d.get("median_startup_s"), minimum=0.0)
    shutdown_s = _opt_float(base_summary_d.get("median_worker_shutdown_s"), minimum=0.0)
    tot_wall = _opt_float(base_summary_d.get("median_total_elapsed_s"), minimum=0.0)
    startup_frac = _opt_float(diag_d.get("startup_fraction"), minimum=0.0, maximum=1.0)
    if startup_frac is None and tot_wall and tot_wall > 0.0:
        startup_frac = min(1.0, ((startup_s or 0.0) + (shutdown_s or 0.0)) / tot_wall)

    expected_b = _opt_int(settings_d.get("expected_batches"), minimum=0)
    max_b = _opt_int(settings_d.get("max_batches"), minimum=0)
    full_ep = bool(base_summary_d.get("full_epoch", False))
    measured_b = (
        expected_b if full_ep else (min(expected_b, max_b) if expected_b and max_b else max_b)
    )
    cov = (
        1.0
        if full_ep
        else (
            min(1.0, measured_b / expected_b)
            if measured_b and expected_b and expected_b > 0
            else None
        )
    )

    from apdo.predictive.fingerprint import _assemble_fingerprint, _minor_version, _normalize_os

    fp_values: dict[str, Any] = {
        "cpu_architecture": env.machine,
        "cpu_count": env.cpu_count,
        "effective_cpu_count": env.effective_cpu_count,
        "total_memory_bytes": env.total_memory_bytes,
        "available_memory_bytes": env.available_memory_bytes,
        "cuda_available": env.cuda_available,
        "gpu_name": gpu_name,
        "gpu_total_memory_bytes": gpu_mem,
        "device_type": device_type,
        "os_name": _normalize_os(env.platform),
        "multiprocessing_start_method": env.multiprocessing_start_method,
        "python_version_minor": _minor_version(env.python_version),
        "torch_version_minor": _minor_version(env.torch_version),
        "apdo_version": apdo_version,
        "benchmark_protocol_version": protocol_version,
        "input_kind": _opt_str(settings_d.get("input_kind")),
        "dataset_size": _opt_int(settings_d.get("dataset_size"), minimum=0),
        "batch_size": _opt_int(settings_d.get("batch_size"), minimum=1),
        "expected_batches": expected_b,
        "measured_batches": measured_b,
        "full_epoch": full_ep,
        "coverage_ratio": cov,
        "sampler_type": None,
        "drop_last": None,
        "has_custom_collate": None,
        "observed_batch_bytes": None,
        "benchmark_mode": mode,
        "epochs": _opt_int(settings_d.get("epochs"), minimum=1),
        "planned_epochs": _opt_int(settings_d.get("planned_epochs"), minimum=1),
        "planned_sessions": _opt_int(settings_d.get("planned_sessions"), minimum=1),
        "baseline_sustained_throughput": base_sus,
        "baseline_amortized_throughput": base_amo,
        "baseline_median_batch_latency_s": med_lat,
        "baseline_p95_batch_latency_s": p95_lat,
        "baseline_p99_batch_latency_s": None,
        "baseline_latency_cv": None,
        "baseline_tail_p95_p50_ratio": tail_ratio,
        "worker_startup_s": startup_s,
        "worker_shutdown_s": shutdown_s,
        "startup_and_teardown_fraction": startup_frac,
        "first_epoch_wall_s": tot_wall,
        "subsequent_epoch_wall_s": None,
        "worker_pids_persisted": None,
        "persistent_workers_observed": None,
        "stages_instrumented": False,
        "storage_share": None,
        "decode_share": None,
        "transform_share": None,
        "collate_share": None,
        "cpu_preprocessing_ms_per_batch": (med_lat * 1000.0 if med_lat is not None else None),
        "data_wait_fraction": _opt_float(
            diag_d.get("data_wait_fraction"), minimum=0.0, maximum=1.0
        ),
        "transfer_fraction": _opt_float(diag_d.get("transfer_fraction"), minimum=0.0, maximum=1.0),
        "step_wall_ms": (
            _opt_float(base_summary_d.get("median_step_latency_s"), minimum=0.0) * 1000.0
            if base_summary_d.get("median_step_latency_s") is not None
            else None
        ),
        "cuda_execution_ms": None,
        "sampled_gpu_utilization_percent": None,
        "bottleneck_classification": _opt_str(diag_d.get("classification")),
        "bottleneck_confidence": _opt_str(diag_d.get("confidence")),
        "memory_pressure_fraction": (
            max(0.0, min(1.0, 1.0 - env.available_memory_bytes / env.total_memory_bytes))
            if env.total_memory_bytes and env.available_memory_bytes is not None
            else None
        ),
    }
    fp = _assemble_fingerprint(values=fp_values, baseline_config=baseline_cfg)
    val_cand_d = val_d.get("candidate_config")
    val_cand_cfg = None
    if isinstance(val_cand_d, Mapping):
        with contextlib.suppress(ValueError, ConfigurationError):
            val_cand_cfg = _parse_config(val_cand_d, "validation.candidate_config")
    val_status_str = str(val_d.get("status") or "search_only")
    resolved_campaign = campaign_id or f"ev-{created_at[:19]}"

    records: list[KnowledgeRecord] = []
    seen: set[LoaderConfig] = set()
    for entry in configs_d:
        if not isinstance(entry, Mapping):
            continue
        if bool(entry.get("training", False)) != training_mode:
            continue
        try:
            cfg = _parse_config(entry.get("config"), "config")
        except (ValueError, ConfigurationError):
            continue
        if cfg in seen:
            continue
        seen.add(cfg)

        succeeded = bool(entry.get("succeeded", False))
        summ = entry.get("summary")
        if not succeeded or not isinstance(summ, Mapping):
            diag = classify_failure(
                entry.get("error_type"),
                entry.get("error_message"),
                num_workers=cfg.num_workers,
            )
            outcome = "failed"
            vstat = "failed"
            sus = amo = rel_sus = rel_amo = mlat = tdur = st_s = None
            rss = None
            err_cat = diag.category
        else:
            sus = _opt_float(
                summ.get("median_sustained_throughput") or summ.get("median_throughput"),
                minimum=0.0,
            )
            amo = _opt_float(summ.get("median_amortized_throughput"), minimum=0.0)
            rel_sus = (sus / base_sus) if sus and base_sus and base_sus > 0.0 else None
            rel_amo = (amo / base_amo) if amo and base_amo and base_amo > 0.0 else None
            mlat = _opt_float(summ.get("median_latency_s"), minimum=0.0)
            tdur = _opt_float(summ.get("median_total_elapsed_s"), minimum=0.0)
            st_s = _opt_float(summ.get("median_startup_s"), minimum=0.0)
            rss = _opt_int(summ.get("peak_process_rss_bytes"), minimum=0)
            err_cat = None
            if val_cand_cfg is not None and cfg == val_cand_cfg and cfg != baseline_cfg:
                vstat = val_status_str
                outcome = "rejected" if vstat in {"not_confirmed", "regression"} else "succeeded"
            else:
                vstat = "search_only"
                outcome = "succeeded"

        rec_id = compute_record_id(
            provenance=provenance,
            campaign_id=resolved_campaign,
            protocol_version=protocol_version,
            environment_signature=fp.environment_signature,
            workload_signature=fp.workload_signature,
            config=cfg,
            baseline_config=baseline_cfg,
            outcome=outcome,
            selection_metric=selection_metric,
        )
        records.append(
            KnowledgeRecord(
                record_id=rec_id,
                created_at=created_at,
                provenance=provenance,
                campaign_id=resolved_campaign,
                workload_family=workload_family,
                protocol_version=protocol_version,
                apdo_version=apdo_version,
                environment_signature=fp.environment_signature,
                workload_signature=fp.workload_signature,
                fingerprint=fp,
                config=cfg,
                baseline_config=baseline_cfg,
                outcome=outcome,
                validation_status=vstat,
                selection_metric=selection_metric,
                sustained_throughput=sus,
                amortized_throughput=amo,
                relative_sustained_throughput=rel_sus,
                relative_amortized_throughput=rel_amo,
                median_batch_latency_s=mlat,
                trial_duration_s=tdur,
                worker_startup_s=st_s,
                peak_process_rss_bytes=rss,
                peak_cuda_reserved_bytes=None,
                error_category=err_cat,
            )
        )
    return tuple(records)


def _parse_config(payload: Any, name: str) -> LoaderConfig:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    nw = payload.get("num_workers", 0)
    pm = payload.get("pin_memory", False)
    pf = payload.get("prefetch_factor")
    pw = payload.get("persistent_workers", False)
    if isinstance(nw, bool) or not isinstance(nw, int) or nw < 0 or nw > 256:
        raise ValueError(f"{name}.num_workers out of bounds")
    if not isinstance(pm, bool):
        raise ValueError(f"{name}.pin_memory must be bool")
    if pf is not None and (isinstance(pf, bool) or not isinstance(pf, int) or pf < 1 or pf > 256):
        raise ValueError(f"{name}.prefetch_factor out of bounds")
    if not isinstance(pw, bool):
        raise ValueError(f"{name}.persistent_workers must be bool")
    return LoaderConfig(
        num_workers=nw,
        pin_memory=pm,
        prefetch_factor=pf,
        persistent_workers=pw,
    )


def _req_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{name} must be a non-empty bounded string")
    return value.strip()


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("expected string or null")
    s = value.strip()
    if len(s) > 256:
        raise ValueError("string exceeds 256 characters")
    return s or None


def _opt_int(value: Any, *, minimum: int | None = None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expected integer or null")
    if minimum is not None and value < minimum:
        raise ValueError("integer below minimum")
    return value


def _opt_float(
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected finite float or null")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("float must be finite")
    if minimum is not None and f < minimum:
        raise ValueError("float below minimum")
    if maximum is not None and f > maximum:
        raise ValueError("float above maximum")
    return f
