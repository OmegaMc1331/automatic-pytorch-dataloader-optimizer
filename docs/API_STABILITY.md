# APDO API Stability

## A. Purpose

This document defines the public stability commitments for the APDO `v1.x` release
line (frozen in `v1.0.0`, preserved in `v1.0.1`, extended additively in `v1.1.0`, refined additively in `v1.1.1`, extended additively with the DataLoader Profiler in `v1.2.0`, extended additively with the Predictive Configuration Engine in `v1.3.0`, extended additively with Runtime Adaptive Optimization in `v1.4.0`, and extended additively with Advanced Dataset Pipeline Optimization in `v1.5.0`). It does not promise that
every internal module, HTML style, or implementation detail is frozen.

## B. Stability tiers

| Tier | Surface | Commitment |
| --- | --- | --- |
| Stable | `apdo.optimize`, `apdo.profile`, `apdo.compare_profiles`, `apdo.predict_configurations`, `apdo.extract_fingerprint_from_profile`, `apdo.KnowledgeStore`, `apdo.WorkloadFingerprint`, `apdo.PredictionResult`, `apdo.RuntimeOptimizer`, `apdo.RuntimeConstraints`, `apdo.RuntimeReport`, `apdo.WorkloadDriftDetector`, `apdo.analyze_pipeline`, `apdo.optimize_pipeline`, `apdo.PipelineStage`, `apdo.DatasetPipelineSpec`, `apdo.StagedDataset`, `apdo.CachedPipelineDataset`, `apdo.BatchedPipelineDataset`, `apdo.BoundedSampleCache`, `apdo.SafeDiskSampleCache`, `apdo.PipelineAnalysis`, `apdo.PipelineOptimizationPlan`, `apdo.PipelineEconomics`, `apdo.evaluate_stability`, `apdo.OptimizationResult`, `apdo.ProfileResult`, `apdo.LoaderConfig`, `apdo.BenchmarkSettings`, `apdo.instrument_dataset`, `apdo.instrument_transform`, `apdo.instrument_collate`, documented exceptions | Backward-compatible within the `v1.x` line; removal follows the deprecation policy |
| Stable | `apdo.distributed.optimize_distributed`, `apdo.distributed.DistributedContext`, `DISTRIBUTED_PROTOCOL_VERSION` | Same as above; distributed protocol changes are additive or explicitly versioned |
| Stable | JSON schema `5` (optimization), profiler JSON schema `1.0`, fingerprint/knowledge/model/prediction schemas `1.0`, runtime JSON schema `1.0`, pipeline JSON schema `1.0`, benchmark protocol `6.0`, integration protocol `2`, distributed protocol `1.5` | Additive fields only; no field removal or reinterpretation without a protocol bump |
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

For `OptimizationResult`, the initial baseline configuration is exposed at both
`result.settings.initial_config` (all `v1.x`) and the read-only `result.initial_config`
property added in `v1.1.0`. `v1.1.0` also adds read-only `result.validated_config`,
`search_strategy="efficient"`, `recommendation_policy="profitable"` (default
`"performance"`), and `early_stopping` while preserving all `v1.0.x` defaults.

## D. Result and report compatibility

`OptimizationResult` exposes documented attributes and a schema-v5 JSON report.
New report fields may be added (for example, additive `category` and `hint`
diagnostic fields inside `failures` entries in `v1.0.1`). Consumers must ignore
unknown fields. Existing fields must not change type or meaning within schema
`5`.

Distributed reports add a `distributed` object. Its protocol version is `1.4`
in `v1.0.0` and `1.5` in `v1.0.1` (reflecting deterministic canonical code
hashing in collective contracts). All ranks in a process group must run the
same APDO version and distributed protocol. New protocol metadata may be added;
existing metadata remains readable.

## E. Deprecation policy

- A public API is deprecated before removal.
- Deprecation warnings identify the replacement.
- Removal requires at least one minor release of notice, except for security or
  correctness issues.
- Protocol versions are not silently reinterpreted. A breaking protocol or
  digest change requires a new protocol version and explicit rejection of
  incompatible peers.

## F. Exclusions

The following are not stable: benchmark workload implementations, HTML styling,
cache file layout beyond validation rules, internal scheduling order, private
attributes, and exact numeric results. Measurements are machine- and
workload-specific.

## G. Current `v1.x` scope

The `v1.x` freeze covers the stable tier above. Experimental distributed
training (`allow_experimental_training=True`), NCCL/multi-GPU qualification,
multi-node distributed execution, and any new framework integrations remain
outside the stable freeze unless separately qualified and documented.
