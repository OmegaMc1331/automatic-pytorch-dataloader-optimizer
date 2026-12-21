# APDO Migration Guide

## 0b. v1.4.0 to v1.5.0

`v1.5.0` is a backward-compatible minor release introducing opt-in Advanced Dataset
Pipeline Optimization (`src/apdo/pipeline/`).

- **Zero breaking changes**: Existing `v1.0–v1.4` APIs, defaults, Optimization JSON
  Schema `5`, Profiler Schema `1.0`, Predictive Schema `1.0`, Runtime Schema `1.0`,
  Benchmark Protocol `6.0`, Distributed Protocol `1.5`, and Integration Protocol `2`
  remain unchanged.
- **Opt-in `v1.5.0` capabilities**:
  - Declare explicit dataset stages with `apdo.DatasetPipelineSpec` and `apdo.PipelineStage`,
    marking only verified deterministic stages with `determinism="deterministic"` and
    `cacheable=True` (unknown stages remain non-cacheable by default).
  - Analyze stage costs and opportunities with `apdo.analyze_pipeline(loader)` or
    `apdo pipeline-analyze --dataset MODULE:FACTORY`.
  - Economically evaluate and validate caching or explicit batched retrieval with
    `apdo.optimize_pipeline(loader, pipeline=spec, allow_cache=True, planned_epochs=...)`
    and materialize the optimized standard PyTorch `DataLoader` via `plan.create_dataloader()`.
  - Dataset sample caches (`BoundedSampleCache`, optional non-pickle `SafeDiskSampleCache`)
    are strictly separate from `ConfigCache` and `KnowledgeStore`. Any pipeline change
    automatically updates `apdo_pipeline_signature` so stale `ConfigCache` and predictive
    exact matches are invalidated.
  - Export Pipeline Schema `1.0` JSON and offline SVG HTML reports via `plan.to_json(...)`,
    `plan.to_html(...)`, or `apdo pipeline-report <json> --html <out.html>`.

## 0a. v1.3.0 to v1.4.0

`v1.4.0` is a backward-compatible minor release introducing opt-in Runtime Adaptive
Optimization (`src/apdo/runtime/`).

- **Zero breaking changes**: Existing `v1.0–v1.3` APIs, defaults, Optimization JSON
  Schema `5`, Profiler Schema `1.0`, Predictive Schema `1.0`, Benchmark Protocol `6.0`,
  Distributed Protocol `1.5`, and Integration Protocol `2` remain unchanged.
- **Opt-in `v1.4.0` capabilities**:
  - Wrap epoch loops with `apdo.RuntimeOptimizer(loader_factory=..., mode="observe"|"recommend"|"adaptive")`
    and `with controller.epoch(epoch) as loader:`.
  - Pass `allow_stochastic_adaptation=True` only when you explicitly accept per-worker
    RNG stream differences across worker count changes on template `DataLoader`s with
    stochastic transforms; otherwise APDO safely stays in `recommend` mode.
  - Export Schema `1.0` runtime reports with `controller.to_json(...)` and offline SVG
    timelines with `controller.to_html(...)` or `apdo runtime-report <json> --html <out.html>`.
  - Opt into local runtime knowledge ingestion with `knowledge_policy="write"` or
    `"read_write"`; runtime observations are tagged `runtime_observational` /
    `runtime_confounded` and never acquire independently validated `"confirmed"` status.

## 0. v1.2.0 to v1.3.0

`v1.3.0` is a backward-compatible minor release introducing the opt-in Predictive
Configuration Engine (`src/apdo/predictive/`).

- **Zero breaking changes**: Existing `v1.0–v1.2` call sites, defaults
  (`search_strategy="grid"`, `knowledge_policy="off"` for non-predictive runs),
  Optimization JSON Schema `5`, Profiler Schema `1.0`, Benchmark Protocol `6.0`,
  Distributed Protocol `1.5`, and Integration Protocol `2` remain unchanged.
- **Opt-in `v1.3.0` capabilities**:
  - Pass `search_strategy="predictive"` to `apdo.optimize(...)` (or `--search-strategy predictive`
    in the CLI) to prioritize candidates from baseline fingerprints and optional local
    history (`~/.apdo/knowledge`) with online re-ranking and safe fallback before
    independent statistical validation.
  - Use `apdo.predict_configurations(profile_result)` or `apdo predict` to inspect
    predicted rankings and uncertainty without executing a full search.
  - Manage local historical observations with `apdo.KnowledgeStore` or
    `apdo knowledge {inspect,list,export,import,clear}`.
  - Control local persistence explicitly with `knowledge_policy="off"|"read"|"write"|"read_write"`
    and `knowledge_directory=...`.

## A. v1.0.1 to v1.1.0

`v1.1.0` is a backward-compatible minor release focused on search efficiency,
dynamic validation budget reservation, full-epoch lifecycle projections,
training-aware compute-bound diagnostics, and profitability-aware
recommendations.

- **Zero breaking changes**: All `v1.0.1` call sites, defaults
  (`search_strategy="grid"`, `selection_metric="sustained"`,
  `validation_policy="minimum"`, `recommendation_policy="performance"`),
  statistical gates, JSON schema (`5`), benchmark protocol (`6.0`),
  distributed protocol (`1.5`), and integration protocol (`2`) remain intact.
- **Opt-in `v1.1.0` capabilities**:
  - Pass `search_strategy="efficient"` to enable baseline-first screening,
    conservative multi-worker pruning, and early dynamic validation budget
    reservation.
  - Pass `recommendation_policy="profitable"` alongside `planned_epochs` to
    adopt a statistically confirmed candidate only when modeled net savings
    (including the conservative bound) are positive over the declared horizon.
  - Pass `early_stopping=True` (enabled automatically for
    `search_strategy="efficient"`) to stop compute-bound training searches
    early without weakening validation guarantees.
  - Access `result.initial_config` directly as a read-only alias for
    `result.settings.initial_config`, and inspect `result.validated_config`,
    `result.economically_preferred_config`, `result.adoption_decision`,
    `result.workload_diagnostic`, `result.lifecycle_projection`, and
    `result.early_stop`.
- **Distributed note**: `optimize_distributed` continues to use protocol `1.5`
  and supports `search_strategy="grid"` and `"adaptive"` only; passing
  `search_strategy="efficient"` in distributed mode raises `ConfigurationError`.

## B. v1.0.0 to v1.0.1

v1.0.1 is a strictly corrective, backward-compatible patch release. No stable
public function, class, default value, CLI flag, or statistical guarantee is
changed or removed. Existing `apdo.optimize`, `apdo.evaluate_stability`, CLI,
cache, budget, report, Lightning, Transformers, and distributed call sites
remain valid.

### Distributed protocol

The distributed protocol advances from `1.4` to `1.5` because `v1.0.1` replaces
non-deterministic `repr(code.co_consts)` hashing with a canonical recursive
type-tagged code representation in `src/apdo/distributed/contract.py`.

- All ranks in a process group must run the same APDO version and compatible
  Python minor version.
- A mixed `1.4`/`1.5` process group is rejected explicitly during preflight
  contract consensus and `TrialSpec` validation rather than silently proceeding.
- Top-level `training_step_factory` functions that define a nested `def step(batch):`
  now produce deterministic `code_sha256` digests across spawned ranks. Top-level
  callable classes continue to work as before.
- `generator_contract()` no longer requires NumPy to hash `torch.Generator` state.

### Reports, diagnostics, and caches

- JSON schema remains `5`, benchmark protocol remains `6.0`, and integration
  protocol remains `2`.
- Distributed metadata records `"protocol_version": "1.5"`.
- JSON `failures` entries preserve `config`, `phase`, `error_type`, and
  `error_message` unchanged and add optional `category` and `hint` fields.
- Cache entries remain package-version-scoped (`entry.apdo_version == __version__`)
  and distributed cache identities include `distributed_protocol`, so `v1.0.0`
  entries are ignored automatically without manual deletion.
- `IterableDataset` rejection still raises `DatasetError`, with the stale
  `"in v0.4.0"` phrase replaced by `"by APDO"`.

### Recommended upgrade check

```bash
python -m pip install --upgrade apdo
apdo --version
python -c "import apdo; from apdo.distributed import DISTRIBUTED_PROTOCOL_VERSION; print(apdo.__version__, DISTRIBUTED_PROTOCOL_VERSION)"
```

Expected:

```text
apdo 1.0.1
1.0.1 1.5
```

## B. v0.9.0 to v0.9.1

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
