# APDO Migration Guide

## A. v0.9.0 to v0.9.1

v0.9.1 is a corrective reliability patch. No public function, class, CLI
command, or required call-site change is removed or renamed. Existing
`apdo.optimize`, `apdo.evaluate_stability`, CLI, cache, budget, report,
Lightning, Transformers, and distributed usage remains valid.

### Distributed protocol

The distributed protocol advances from `1.3` to `1.4`. All ranks must run the
same APDO version. A mixed `1.3`/`1.4` process group is rejected before trials
begin.

Protocol `1.4` adds preparation and decode consensus before and after variable
size payload collectives. A correct caller does not need a new argument. Code
that caught only `DistributedCollectiveError` should also account for
`DistributedFatalError`, which is raised when a transport failure leaves
process-group usability uncertain. A coordinated collective failure indicates a
recoverable decision failure; a fatal error indicates that continuing to use
the process group is unsafe without caller recovery.

The process group remains caller-owned. APDO still does not create, destroy, or
reset it.

### Reports and caches

JSON schema remains `5`, the benchmark protocol remains `6.0`, and the
integration protocol remains `2`. Distributed metadata changes its protocol
version to `1.4`. Cache entries remain version-scoped and no manual deletion is
required.

### Training report correction

The published v0.9.0 training evidence was a capped CUDA run on one RTX 4060
Laptop GPU, not a CPU run, and its measured epochs were partial. Read the
erratum at the top of `docs/V0.9.0_TRAINING_BENCHMARK_REPORT.md`. The result
remains inconclusive and the initial loader configuration was retained.

### Qualification tooling

`benchmarks/supervisor.py` now reports verified cleanup statuses rather than an
unverified cleanup claim. Qualification code that asserts
`cleanup_verified` should also inspect `cleanup_status` when diagnosing a
failure. Missing messages and startup errors are explicit.

### Recommended upgrade check

```bash
python -m pip install "git+https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer.git@v0.9.1"
apdo --version
python -c "import apdo; from apdo.distributed import DISTRIBUTED_PROTOCOL_VERSION; print(apdo.__version__, DISTRIBUTED_PROTOCOL_VERSION)"
```

Expected:

```text
apdo 0.9.1
0.9.1 1.4
```

## B. v0.8.0 to v0.9.0

No public API removal or required call-site change is introduced in v0.9.0.
Existing `apdo.optimize`, `apdo.evaluate_stability`, CLI, cache, budget, report,
Lightning, and Transformers usage remains valid.

### Distributed protocol

The distributed protocol advances from `1.2` to `1.3`. All ranks must run the
same APDO version. A mixed `1.2`/`1.3` process group is rejected rather than
silently proceeding.

Protocol `1.3` adds:

- expected samples per rank and expected total samples in the trial
  specification;
- sample-accounting verification metadata in distributed reports;
- status-first collective serialization for payloads and failures.

No caller-owned process group, DDP, model, optimizer, or device placement is
changed.

### Reports and caches

JSON schema remains `5`; new distributed fields are additive. Reports from
v0.8.0 remain readable by tooling that ignores unknown fields. Cache entries are
version-scoped, so v0.8.0 entries are ignored by v0.9.0 and no manual deletion is
required.

### Strict comparability

The strict policy still requires verified batch structure and sample identity.
If no fingerprint function is supplied, a strong observed gain remains
`not_possible` and the initial configuration is retained. This is intentional.

### Distributed training

Distributed training remains experimental and disabled by default. Existing
callers that explicitly pass `allow_experimental_training=True` keep the same
gate; training failures remain fatal for the collective result.

## C. v0.8.0 upgrade check

```bash
python -m pip install "git+https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer.git@v0.9.0"
apdo --version
python -c "import apdo; from apdo.distributed import DISTRIBUTED_PROTOCOL_VERSION; print(apdo.__version__, DISTRIBUTED_PROTOCOL_VERSION)"
```

Expected for the v0.9.0 release:

```text
apdo 0.9.0
0.9.0 1.3
```

## D. Unsupported migrations

There is no migration path from FSDP, DeepSpeed, multi-node, elastic training,
tensor/pipeline parallelism, `IterableDataset`, or custom distributed samplers
that are outside the documented scope. Those paths are rejected or remain
unqualified rather than silently emulated.
