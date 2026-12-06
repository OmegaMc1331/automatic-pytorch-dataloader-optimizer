from __future__ import annotations

import time

from benchmarks.supervisor import ProcessSpec, ProcessSupervisor


def _sleep_forever() -> None:
    time.sleep(30.0)


def _exit_zero() -> None:
    return None


def test_supervisor_terminates_owned_process_after_global_deadline() -> None:
    result = ProcessSupervisor(deadline_s=1.5, graceful_timeout_s=0.5).run(
        [ProcessSpec(rank=0, target=_sleep_forever)]
    )
    assert result.timed_out
    assert result.elapsed_s < 10.0
    assert result.outcomes[0].terminated
    assert result.outcomes[0].exitcode != 0
    assert result.outcomes[0].descendants_cleaned


def test_supervisor_collects_clean_exit() -> None:
    result = ProcessSupervisor(deadline_s=10.0).run([ProcessSpec(rank=0, target=_exit_zero)])
    assert not result.timed_out
    assert result.outcomes[0].exitcode == 0
    assert result.outcomes[0].descendants_cleaned
