from __future__ import annotations

import json
from pathlib import Path

from benchmarks.verify_evidence import V091_DOCUMENTS, V1_DOCUMENTS, verify_evidence


def test_v090_evidence_passes_integrity_checks() -> None:
    assert verify_evidence(Path("benchmarks/evidence-v0.9.0")) == []


def test_v091_evidence_passes_integrity_checks() -> None:
    assert (
        verify_evidence(
            Path("benchmarks/evidence-v0.9.1"),
            V091_DOCUMENTS,
        )
        == []
    )


def test_v100_evidence_passes_integrity_checks() -> None:
    assert (
        verify_evidence(
            Path("benchmarks/evidence-v1.0.0"),
            V1_DOCUMENTS,
        )
        == []
    )


def test_evidence_integrity_detects_mismatched_training_device(tmp_path: Path) -> None:
    source = Path("benchmarks/evidence-v0.9.0")
    for relative in (
        "search-grid/summary.json",
        "search-adaptive/summary.json",
        "economics/summary.json",
        "training/summary.json",
        "distributed_qualification_long.json",
        "distributed_strict_rejection.json",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((source / relative).read_text(encoding="utf-8"), encoding="utf-8")
    training = (source / "training/training.json").read_text(encoding="utf-8")
    mutated = training.replace('"device": "cuda"', '"device": "cpu"', 1)
    assert mutated != training
    target = tmp_path / "training/training.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(mutated, encoding="utf-8")
    errors = verify_evidence(tmp_path)
    assert any("does not match resolved" in item for item in errors)


def test_evidence_integrity_rejects_two_rank_world_size(tmp_path: Path) -> None:
    source = Path("benchmarks/evidence-v1.0.0/distributed_two_rank.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["distributed"]["world_size"] = 4
    target = tmp_path / "distributed_two_rank.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    errors = verify_evidence(tmp_path, ("distributed_two_rank.json",))
    assert any("world_size is not 2" in item for item in errors)


def test_evidence_integrity_rejects_failed_stress_run(tmp_path: Path) -> None:
    source = Path("benchmarks/evidence-v0.9.1/stress20.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["successes"] -= 1
    payload["failures"] = 1
    payload["records"][0]["success"] = False
    target = tmp_path / "stress20.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    errors = verify_evidence(tmp_path, ("stress20.json",))
    assert any("contains failures" in item for item in errors)
    assert any("did not succeed" in item for item in errors)
