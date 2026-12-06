# APDO Migration Guide

## A. v0.8.0 to v0.9.0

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

## B. Recommended upgrade check

```bash
python -m pip install "git+https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer.git@v0.9.0"
apdo --version
python -c "import apdo; from apdo.distributed import DISTRIBUTED_PROTOCOL_VERSION; print(apdo.__version__, DISTRIBUTED_PROTOCOL_VERSION)"
```

Expected:

```text
apdo 0.9.0
0.9.0 1.3
```

## C. Unsupported migrations

There is no migration path from FSDP, DeepSpeed, multi-node, elastic training,
tensor/pipeline parallelism, `IterableDataset`, or custom distributed samplers
that are outside the documented scope. Those paths are rejected or remain
unqualified rather than silently emulated.
