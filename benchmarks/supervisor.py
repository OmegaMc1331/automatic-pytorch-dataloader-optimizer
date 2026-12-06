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


@dataclass(frozen=True, slots=True)
class SupervisorResult:
    outcomes: tuple[ProcessOutcome, ...]
    timed_out: bool
    messages: tuple[Any, ...]
    elapsed_s: float

    @property
    def failed(self) -> bool:
        return self.timed_out or any(item.exitcode != 0 for item in self.outcomes)


class ProcessSupervisor:
    def __init__(
        self,
        *,
        deadline_s: float,
        poll_interval_s: float = 0.1,
        log_directory: Path | None = None,
        graceful_timeout_s: float = 5.0,
    ) -> None:
        if deadline_s <= 0:
            raise ValueError("deadline_s must be positive")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        self.deadline_s = float(deadline_s)
        self.poll_interval_s = float(poll_interval_s)
        self.log_directory = Path(log_directory) if log_directory is not None else None
        self.graceful_timeout_s = float(graceful_timeout_s)

    def run(
        self,
        specs: Sequence[ProcessSpec],
        *,
        queue: Any = None,
        message_count: int = 0,
        context: Any = None,
    ) -> SupervisorResult:
        if not specs:
            return SupervisorResult((), False, (), 0.0)
        context = context or mp.get_context("spawn")
        if self.log_directory is not None:
            self.log_directory.mkdir(parents=True, exist_ok=True)
        processes: list[mp.Process] = []
        log_paths: dict[int, Path | None] = {}
        started = time.monotonic()
        for spec in specs:
            log_path = (
                self.log_directory / f"rank-{spec.rank}.log"
                if self.log_directory is not None
                else None
            )
            log_paths[spec.rank] = log_path
            process = context.Process(
                target=_process_entry,
                args=(spec.target, spec.args, log_path),
                name=f"apdo-rank-{spec.rank}",
            )
            process.start()
            processes.append(process)

        messages: list[Any] = []
        deadline = started + self.deadline_s
        while time.monotonic() < deadline and any(item.is_alive() for item in processes):
            if queue is not None:
                _drain_queue(queue, messages)
            for process in processes:
                process.join(self.poll_interval_s)

        timed_out = any(item.is_alive() for item in processes)
        terminated = False
        forced = False
        if timed_out:
            terminated = True
            for process in processes:
                if process.is_alive():
                    _terminate_tree(process, force=False)
            grace_deadline = time.monotonic() + self.graceful_timeout_s
            while time.monotonic() < grace_deadline and any(item.is_alive() for item in processes):
                for process in processes:
                    process.join(0.1)
            if any(item.is_alive() for item in processes):
                forced = True
                for process in processes:
                    if process.is_alive():
                        _terminate_tree(process, force=True)
                for process in processes:
                    process.join(5.0)

        if queue is not None:
            _drain_queue(queue, messages)
            while len(messages) < message_count and time.monotonic() < deadline + 2.0:
                _drain_queue(queue, messages)
                if len(messages) >= message_count:
                    break
                time.sleep(self.poll_interval_s)

        cleaned = all(not _descendants(process.pid) for process in processes)
        outcomes = tuple(
            ProcessOutcome(
                rank=specs[index].rank,
                exitcode=processes[index].exitcode,
                terminated=terminated,
                forced=forced,
                log_path=log_paths[specs[index].rank],
                descendants_cleaned=cleaned,
            )
            for index in range(len(specs))
        )
        return SupervisorResult(
            outcomes=outcomes,
            timed_out=timed_out,
            messages=tuple(messages),
            elapsed_s=time.monotonic() - started,
        )


def _process_entry(
    target: Callable[..., Any],
    args: tuple[Any, ...],
    log_path: Path | None,
) -> None:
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


def _terminate_tree(process: mp.Process, *, force: bool) -> None:
    pid = process.pid
    if pid is None:
        return
    children = _descendants(pid)
    if psutil is not None:
        try:
            parent = psutil.Process(pid)
            targets = [parent, *[psutil.Process(item) for item in children]]
        except Exception:
            targets = []
        for target in reversed(targets):
            with contextlib.suppress(Exception):
                target.terminate() if not force else target.kill()
        return
    if sys.platform == "win32":
        command = ["taskkill", "/T", "/F", "/PID", str(pid)]
        subprocess.run(command, check=False, capture_output=True)
        return
    with contextlib.suppress(Exception):
        os.kill(pid, 9 if force else 15)


def _descendants(pid: int | None) -> list[int]:
    if pid is None or psutil is None:
        return []
    try:
        return [item.pid for item in psutil.Process(pid).children(recursive=True)]
    except Exception:
        return []
