from __future__ import annotations

import subprocess
import sys
import time

import benchmarks.supervisor as supervisor
import psutil
from benchmarks.supervisor import ProcessSpec, ProcessSupervisor


def _sleep_forever() -> None:
    time.sleep(30.0)


def _exit_after_delay() -> None:
    time.sleep(0.5)


def _spawn_tree(pid_path: str) -> None:
    child_code = (
        "import os, subprocess, sys, time\n"
        "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "open(sys.argv[1], 'w', encoding='utf-8').write("
        "f'{os.getpid()} {grandchild.pid}')\n"
        "time.sleep(30)\n"
    )
    subprocess.Popen([sys.executable, "-c", child_code, pid_path])
    target = time.monotonic() + 10.0
    while time.monotonic() < target:
        try:
            with open(pid_path, encoding="utf-8") as handle:
                if handle.read().strip():
                    break
        except FileNotFoundError:
            pass
        time.sleep(0.05)
    time.sleep(30.0)


def _alive(pid: int) -> bool:
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_supervisor_terminates_owned_process_after_global_deadline() -> None:
    result = ProcessSupervisor(deadline_s=1.5, graceful_timeout_s=0.5).run(
        [ProcessSpec(rank=0, target=_sleep_forever)]
    )
    assert result.timed_out
    assert result.elapsed_s < 10.0
    assert result.outcomes[0].terminated
    assert result.outcomes[0].exitcode != 0
    assert result.outcomes[0].cleanup_status == "verified_clean"
    assert result.outcomes[0].descendants_cleaned


def test_clean_exit_with_inspection_is_verified() -> None:
    result = ProcessSupervisor(deadline_s=10.0).run([ProcessSpec(rank=0, target=_exit_after_delay)])
    assert not result.timed_out
    assert result.outcomes[0].exitcode == 0
    assert result.outcomes[0].cleanup_status == "verified_clean"
    assert result.outcomes[0].descendants_cleaned


def test_supervisor_terminates_child_and_grandchild(tmp_path) -> None:
    pid_path = tmp_path / "tree.txt"
    result = ProcessSupervisor(deadline_s=1.5, graceful_timeout_s=0.5).run(
        [ProcessSpec(rank=0, target=_spawn_tree, args=(str(pid_path),))]
    )
    assert result.timed_out
    assert result.outcomes[0].cleanup_status == "verified_clean"
    child_pid, grandchild_pid = (int(item) for item in pid_path.read_text().split())
    assert not _alive(child_pid)
    assert not _alive(grandchild_pid)


def test_inspection_unavailable_is_never_reported_as_clean(monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "psutil", None)
    result = ProcessSupervisor(deadline_s=1.0, graceful_timeout_s=0.5).run(
        [ProcessSpec(rank=0, target=_sleep_forever)]
    )
    assert result.timed_out
    assert result.outcomes[0].cleanup_status == "not_verified"
    assert not result.outcomes[0].descendants_cleaned


def test_cleanup_failure_is_reported(monkeypatch) -> None:
    fake = supervisor._ProcessIdentity(pid=999_999, create_time=None)
    monkeypatch.setattr(supervisor, "_live_identities", lambda identities: ([fake], False))
    result = ProcessSupervisor(deadline_s=1.0, graceful_timeout_s=0.5).run(
        [ProcessSpec(rank=0, target=_sleep_forever)]
    )
    assert result.outcomes[0].cleanup_status == "cleanup_failed"
    assert not result.outcomes[0].descendants_cleaned
