# APDO API Stability

## A. Purpose

This document defines the public surface that APDO intends to keep compatible
through v1.0.0. It does not promise that every internal module, report field, or
implementation detail is frozen.

## B. Stability tiers

| Tier | Surface | Commitment |
| --- | --- | --- |
| Stable | `apdo.optimize`, `apdo.evaluate_stability`, `apdo.OptimizationResult`, `apdo.LoaderConfig`, `apdo.BenchmarkSettings`, documented exceptions | Backward-compatible within the v0.x line; no removal before v1.0 |
| Stable | `apdo.distributed.optimize_distributed`, `apdo.distributed.DistributedContext`, `DISTRIBUTED_PROTOCOL_VERSION` | Same as above; distributed protocol changes are additive or versioned |
| Stable | JSON schema `5`, benchmark protocol `6.0`, integration protocol `2` | Additive fields only; no field removal or reinterpretation without a protocol bump |
| Stable | CLI commands documented in `README.md` | Backward-compatible flags; new flags are additive |
| Experimental | Distributed training via `allow_experimental_training=True` | May change; still requires explicit opt-in |
| Internal | Modules, helpers, caches, and private attributes not exported from `apdo` or `apdo.distributed` | No compatibility promise |

## C. Public Python surface

The stable top-level exports are listed in `src/apdo/__init__.py`. The stable
distributed exports are listed in `src/apdo/distributed/__init__.py`.

The main call remains:

```python
result = apdo.optimize(dataset, batch_size=32, device="cpu")
```

The distributed call remains:

```python
result = apdo.distributed.optimize_distributed(
    dataloader,
    device="cpu",
    max_batches=100,
)
```

Configuration objects are data classes. New optional fields may be added with
defaults. Existing positional argument order is not part of the stable contract;
callers should use keyword arguments for optional settings.

## D. Result and report compatibility

`OptimizationResult` exposes documented attributes and a schema-v5 JSON report.
New report fields may be added. Consumers must ignore unknown fields. Existing
fields must not change type or meaning within schema `5`.

Distributed reports add a `distributed` object. Its protocol version is
`1.4` in v0.9.1. New protocol metadata may be added; existing metadata must
remain readable.

## E. Deprecation policy

- A public API is deprecated before removal.
- Deprecation warnings identify the replacement.
- Removal requires at least one minor release of notice, except for security or
  correctness issues.
- Protocol versions are not silently reinterpreted. A breaking protocol change
  requires a new version and explicit rejection of incompatible peers.

## F. Exclusions

The following are not stable: benchmark workload implementations, HTML styling,
cache file layout beyond validation rules, internal scheduling order, private
attributes, and exact numeric results. Measurements are machine- and
workload-specific.

## G. v1.0.0 freeze intent

v1.0.0 will freeze the stable tier above. Experimental distributed training,
NCCL/multi-GPU qualification, and any new integrations remain outside that
freeze unless separately qualified and documented.
