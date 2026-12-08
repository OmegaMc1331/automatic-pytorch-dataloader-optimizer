from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import psutil
except Exception:  # pragma: no cover - optional qualification dependency
    psutil = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class ProcessSpec:
    rank: int
    target: Callable[..., Any]
    args: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class ProcessOutcome:
    rank: int
    exitcode: int | None
    terminated: bool
    forced: bool
    log_path: Path | None
    descendants_cleaned: bool
    cleanup_status: str = "not_verified"
    startup_error: str | None = None


@dataclass(frozen=True, slots=True)
class SupervisorResult:
    outcomes: tuple[ProcessOutcome, ...]
    timed_out: bool
    messages: tuple[Any, ...]
    elapsed_s: float
    message_count: int = 0
    startup_errors: tuple[tuple[int, str], ...] = ()

    @property
    def missing_messages(self) -> int:
        return max(0, self.message_count - len(self.messages))

    @property
    def startup_failed(self) -> bool:
        return bool(self.startup_errors)

    @property
    def cleanup_verified(self) -> bool:
        return all(
            item.cleanup_status in {"verified_clean", "not_applicable"} for item in self.outcomes
        )

    @property
    def failed(self) -> bool:
        return (
            self.timed_out
            or self.startup_failed
            or any(item.exitcode != 0 for item in self.outcomes if item.startup_error is None)
        )


@dataclass(frozen=True, slots=True)
class _ProcessIdentity:
    pid: int
    create_time: float | None


class ProcessSupervisor:
    def __init__(
        self,
        *,
        deadline_s: float,
        poll_interval_s: float = 0.1,
        log_directory: Path | None = None,
        graceful_timeout_s: float = 5.0,
        cleanup_timeout_s: float = 2.0,
    ) -> None:
        if deadline_s <= 0:
            raise ValueError("deadline_s must be positive")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        if cleanup_timeout_s <= 0:
            raise ValueError("cleanup_timeout_s must be positive")
        self.deadline_s = float(deadline_s)
        self.poll_interval_s = float(poll_interval_s)
        self.log_directory = Path(log_directory) if log_directory is not None else None
        self.graceful_timeout_s = float(graceful_timeout_s)
        self.cleanup_timeout_s = float(cleanup_timeout_s)

    def run(
        self,
        specs: Sequence[ProcessSpec],
        *,
        queue: Any = None,
        message_count: int = 0,
        context: Any = None,
    ) -> SupervisorResult:
        if not specs:
            return SupervisorResult((), False, (), 0.0, message_count=message_count)
        context = context or mp.get_context("spawn")
        if self.log_directory is not None:
            self.log_directory.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        processes: list[mp.Process] = []
        started_specs: list[ProcessSpec] = []
        log_paths: dict[int, Path | None] = {}
        startup_errors: list[tuple[int, str]] = []
        owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]] = {}
        inspected: dict[int, bool] = {}
        inspection_failed: dict[int, bool] = {}
        start_events: dict[int, Any] = {}

        for spec in specs:
            log_path = (
                self.log_directory / f"rank-{spec.rank}.log"
                if self.log_directory is not None
                else None
            )
            log_paths[spec.rank] = log_path
            start_event = context.Event()
            start_events[spec.rank] = start_event
            process = context.Process(
                target=_process_entry,
                args=(spec.target, spec.args, log_path, start_event),
                name=f"apdo-rank-{spec.rank}",
            )
            try:
                process.start()
            except Exception as exc:
                startup_errors.append((spec.rank, f"{type(exc).__name__}: {exc}"))
                break
            processes.append(process)
            started_specs.append(spec)
            _record_identity_snapshot(
                process,
                spec.rank,
                owned,
                inspected,
                inspection_failed,
            )
            start_event.set()

        if startup_errors:
            for spec, process in zip(started_specs, processes, strict=True):
                _terminate_tree(
                    process,
                    spec.rank,
                    force=False,
                    owned=owned,
                    inspected=inspected,
                    inspection_failed=inspection_failed,
                )
            _wait_for_join(processes, self.graceful_timeout_s)
            _terminate_leftovers(owned, force=True)
            _wait_for_identities(
                _all_identities(owned),
                self.cleanup_timeout_s,
            )
            outcomes = _startup_failure_outcomes(
                specs,
                started_specs,
                processes,
                log_paths,
                startup_errors,
                owned,
                inspected,
                inspection_failed,
            )
            messages = _collect_messages(queue, message_count, time.monotonic())
            return SupervisorResult(
                outcomes=outcomes,
                timed_out=False,
                messages=messages,
                elapsed_s=time.monotonic() - started,
                message_count=message_count,
                startup_errors=tuple(startup_errors),
            )

        messages: list[Any] = []
        deadline = started + self.deadline_s
        while time.monotonic() < deadline and any(item.is_alive() for item in processes):
            if queue is not None:
                _drain_queue(queue, messages)
            for spec, process in zip(started_specs, processes, strict=True):
                if process.is_alive():
                    _record_identity_snapshot(
                        process,
                        spec.rank,
                        owned,
                        inspected,
                        inspection_failed,
                    )
                process.join(0)
            time.sleep(min(self.poll_interval_s, 0.05))

        timed_out = any(item.is_alive() for item in processes)
        terminated = False
        forced = False
        if timed_out:
            terminated = True
            for spec, process in zip(started_specs, processes, strict=True):
                if process.is_alive():
                    _terminate_tree(
                        process,
                        spec.rank,
                        force=False,
                        owned=owned,
                        inspected=inspected,
                        inspection_failed=inspection_failed,
                    )
            grace_deadline = time.monotonic() + self.graceful_timeout_s
            while time.monotonic() < grace_deadline and any(item.is_alive() for item in processes):
                for process in processes:
                    process.join(0.1)
            if any(item.is_alive() for item in processes):
                forced = True
                for spec, process in zip(started_specs, processes, strict=True):
                    if process.is_alive():
                        _terminate_tree(
                            process,
                            spec.rank,
                            force=True,
                            owned=owned,
                            inspected=inspected,
                            inspection_failed=inspection_failed,
                        )
                _wait_for_join(processes, 5.0)

        _terminate_leftovers(owned, force=True)
        _wait_for_identities(_all_identities(owned), self.cleanup_timeout_s)

        if queue is not None:
            message_deadline = deadline + 2.0 if timed_out else time.monotonic() + 2.0
            messages = _collect_messages(
                queue,
                message_count,
                message_deadline,
                initial=messages,
            )

        cleanup_statuses = _cleanup_statuses(
            owned,
            inspected,
            inspection_failed,
            started_specs,
        )
        outcomes = tuple(
            ProcessOutcome(
                rank=spec.rank,
                exitcode=processes[index].exitcode,
                terminated=terminated,
                forced=forced,
                log_path=log_paths[spec.rank],
                descendants_cleaned=cleanup_statuses[spec.rank] == "verified_clean",
                cleanup_status=cleanup_statuses[spec.rank],
                startup_error=None,
            )
            for index, spec in enumerate(started_specs)
        )
        return SupervisorResult(
            outcomes=outcomes,
            timed_out=timed_out,
            messages=messages,
            elapsed_s=time.monotonic() - started,
            message_count=message_count,
        )


def _process_entry(
    target: Callable[..., Any],
    args: tuple[Any, ...],
    log_path: Path | None,
    start_event: Any,
) -> None:
    if not start_event.wait(timeout=30.0):
        raise RuntimeError("qualification process did not receive the supervisor start signal")
    if log_path is None:
        target(*args)
        return
    with log_path.open("a", encoding="utf-8", errors="replace") as handle:
        sys.stdout = handle
        sys.stderr = handle
        target(*args)


def _drain_queue(queue: Any, messages: list[Any]) -> None:
    while True:
        try:
            messages.append(queue.get_nowait())
        except Exception:
            return


def _collect_messages(
    queue: Any,
    message_count: int,
    deadline: float,
    *,
    initial: Sequence[Any] = (),
) -> tuple[Any, ...]:
    messages = list(initial)
    if queue is None:
        return tuple(messages)
    _drain_queue(queue, messages)
    while len(messages) < message_count and time.monotonic() < deadline:
        time.sleep(0.05)
        _drain_queue(queue, messages)
    return tuple(messages)


def _startup_failure_outcomes(
    specs: Sequence[ProcessSpec],
    started_specs: Sequence[ProcessSpec],
    processes: Sequence[mp.Process],
    log_paths: dict[int, Path | None],
    startup_errors: Sequence[tuple[int, str]],
    owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]],
    inspected: dict[int, bool],
    inspection_failed: dict[int, bool],
) -> tuple[ProcessOutcome, ...]:
    errors = dict(startup_errors)
    started_ranks = {spec.rank for spec in started_specs}
    statuses = _cleanup_statuses(owned, inspected, inspection_failed, started_specs)
    outcome_by_rank: dict[int, ProcessOutcome] = {}
    for index, spec in enumerate(started_specs):
        status = statuses[spec.rank]
        outcome_by_rank[spec.rank] = ProcessOutcome(
            rank=spec.rank,
            exitcode=processes[index].exitcode,
            terminated=True,
            forced=False,
            log_path=log_paths.get(spec.rank),
            descendants_cleaned=status == "verified_clean",
            cleanup_status=status,
            startup_error=None,
        )
    for spec in specs:
        if spec.rank in started_ranks:
            continue
        message = errors.get(spec.rank, "process was not started after an earlier failure")
        outcome_by_rank[spec.rank] = ProcessOutcome(
            rank=spec.rank,
            exitcode=None,
            terminated=False,
            forced=False,
            log_path=log_paths.get(spec.rank),
            descendants_cleaned=False,
            cleanup_status="not_applicable",
            startup_error=message,
        )
    return tuple(outcome_by_rank[spec.rank] for spec in specs)


def _record_identity_snapshot(
    process: mp.Process,
    rank: int,
    owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]],
    inspected: dict[int, bool],
    inspection_failed: dict[int, bool],
) -> None:
    snapshot = _snapshot_process_tree(process, attempts=3)
    if snapshot is None:
        if not inspected.get(rank, False) or process.is_alive():
            inspection_failed[rank] = True
        return
    inspected[rank] = True
    inspection_failed[rank] = False
    bucket = owned.setdefault(rank, {})
    for item in snapshot:
        bucket[(item.pid, item.create_time)] = item


def _snapshot_process_tree(
    process: mp.Process,
    *,
    attempts: int,
) -> list[_ProcessIdentity] | None:
    for attempt in range(attempts):
        identity = _process_identity(process.pid)
        if identity is not None:
            snapshot = _snapshot_tree(identity)
            if snapshot is not None:
                return snapshot
        if attempt + 1 < attempts and process.is_alive():
            time.sleep(0.01)
    return None


def _process_identity(pid: int | None) -> _ProcessIdentity | None:
    if pid is None or psutil is None:
        return None
    try:
        process = psutil.Process(pid)
        return _ProcessIdentity(pid=pid, create_time=float(process.create_time()))
    except Exception:
        return None


def _snapshot_tree(parent: _ProcessIdentity) -> list[_ProcessIdentity] | None:
    if psutil is None:
        return None
    try:
        process = psutil.Process(parent.pid)
        current = float(process.create_time())
        if parent.create_time is not None and not _same_identity(parent.create_time, current):
            return None
        identities = [_ProcessIdentity(pid=parent.pid, create_time=current)]
        for child in process.children(recursive=True):
            try:
                identities.append(
                    _ProcessIdentity(pid=child.pid, create_time=float(child.create_time()))
                )
            except Exception:
                return None
        return identities
    except Exception:
        return None


def _terminate_tree(
    process: mp.Process,
    rank: int,
    *,
    force: bool,
    owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]],
    inspected: dict[int, bool],
    inspection_failed: dict[int, bool],
) -> None:
    pid = process.pid
    if pid is None:
        return
    identity = _process_identity(pid)
    snapshot = _snapshot_tree(identity) if identity is not None else None
    if snapshot is not None:
        inspected[rank] = True
        bucket = owned.setdefault(rank, {})
        for item in snapshot:
            bucket[(item.pid, item.create_time)] = item
        for target in reversed(snapshot):
            _terminate_identity(target, force=force)
        return
    inspection_failed[rank] = True
    if sys.platform == "win32":
        command = ["taskkill", "/T", "/F", "/PID", str(pid)]
        subprocess.run(command, check=False, capture_output=True)
        return
    with contextlib.suppress(Exception):
        os.kill(pid, 9 if force else 15)


def _terminate_identity(identity: _ProcessIdentity, *, force: bool) -> None:
    if psutil is None:
        return
    try:
        process = psutil.Process(identity.pid)
        current = float(process.create_time())
        if identity.create_time is not None and not _same_identity(identity.create_time, current):
            return
        process.kill() if force else process.terminate()
    except Exception:
        return


def _terminate_leftovers(
    owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]],
    *,
    force: bool,
) -> None:
    alive, _ = _live_identities(_all_identities(owned))
    for identity in reversed(alive):
        _terminate_identity(identity, force=force)


def _all_identities(
    owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]],
) -> list[_ProcessIdentity]:
    seen: dict[tuple[int, float | None], _ProcessIdentity] = {}
    for bucket in owned.values():
        seen.update(bucket)
    return list(seen.values())


def _live_identities(
    identities: Sequence[_ProcessIdentity],
) -> tuple[list[_ProcessIdentity], bool]:
    if psutil is None:
        return [], True
    alive: list[_ProcessIdentity] = []
    unknown = False
    for identity in identities:
        try:
            process = psutil.Process(identity.pid)
            current = float(process.create_time())
            if identity.create_time is not None and not _same_identity(
                identity.create_time, current
            ):
                continue
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                alive.append(identity)
        except psutil.NoSuchProcess:
            continue
        except Exception:
            unknown = True
    return alive, unknown


def _wait_for_identities(
    identities: Sequence[_ProcessIdentity],
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        alive, unknown = _live_identities(identities)
        if not alive and not unknown:
            return
        time.sleep(0.05)


def _wait_for_join(processes: Sequence[mp.Process], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and any(item.is_alive() for item in processes):
        for process in processes:
            process.join(0.1)


def _cleanup_statuses(
    owned: dict[int, dict[tuple[int, float | None], _ProcessIdentity]],
    inspected: dict[int, bool],
    inspection_failed: dict[int, bool],
    specs: Sequence[ProcessSpec],
) -> dict[int, str]:
    statuses: dict[int, str] = {}
    for spec in specs:
        if psutil is None:
            statuses[spec.rank] = "not_verified"
            continue
        if not inspected.get(spec.rank, False) or inspection_failed.get(spec.rank, False):
            statuses[spec.rank] = "not_verified"
            continue
        identities = list(owned.get(spec.rank, {}).values())
        deadline = time.monotonic() + 1.0
        while True:
            alive, unknown = _live_identities(identities)
            if not unknown or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        if unknown:
            statuses[spec.rank] = "not_verified"
        elif alive:
            statuses[spec.rank] = "cleanup_failed"
        else:
            statuses[spec.rank] = "verified_clean"
    return statuses


def _same_identity(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-6
