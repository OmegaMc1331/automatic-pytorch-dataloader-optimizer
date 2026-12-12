from __future__ import annotations

import pytest
from benchmarks.wait_pypi_simple import wait_for_simple_visibility


def test_wait_pypi_simple_retries_until_consecutive_hits_and_pip_dry_run() -> None:
    expected = {
        "apdo-1.1.0-py3-none-any.whl": "abc123",
        "apdo-1.1.0.tar.gz": "def456",
    }
    fetch_responses = [
        {"apdo-1.0.1-py3-none-any.whl": "old"},
        dict(expected),
        dict(expected),
        dict(expected),
    ]
    pip_responses = [
        (False, "pip dry-run failed: No matching distribution found for apdo==1.1.0"),
        (True, None),
        (True, None),
    ]
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def fake_fetch(_url: str) -> dict[str, str | None]:
        return fetch_responses.pop(0)

    def fake_pip(**_kwargs: object) -> tuple[bool, str | None]:
        return pip_responses.pop(0)

    result = wait_for_simple_visibility(
        index_url="https://test.pypi.org",
        project="apdo",
        version="1.1.0",
        expected_files=expected,
        timeout_s=60.0,
        interval_s=5.0,
        min_consecutive_hits=2,
        pip_python="python",
        fetcher=fake_fetch,
        pip_prober=fake_pip,
        sleeper=fake_sleep,
        clock=fake_clock,
    )
    assert result["status"] == "visible"
    assert result["attempts"] == 4
    assert result["consecutive_hits"] == 2
    assert result["pip_dry_run_verified"] is True


def test_wait_pypi_simple_fails_immediately_on_sha256_mismatch() -> None:
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        wait_for_simple_visibility(
            index_url="https://pypi.org",
            project="apdo",
            version="1.1.0",
            expected_files={"apdo-1.1.0-py3-none-any.whl": "expected_sha"},
            fetcher=lambda _url: {"apdo-1.1.0-py3-none-any.whl": "wrong_sha"},
        )


def test_wait_pypi_simple_times_out_when_missing() -> None:
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(TimeoutError, match="Timed out"):
        wait_for_simple_visibility(
            index_url="https://pypi.org",
            project="apdo",
            version="1.1.0",
            expected_files={"apdo-1.1.0-py3-none-any.whl": "abc123"},
            timeout_s=10.0,
            interval_s=5.0,
            fetcher=lambda _url: {},
            sleeper=fake_sleep,
            clock=fake_clock,
        )
