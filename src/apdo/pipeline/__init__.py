from __future__ import annotations

from apdo.pipeline.analyzer import (
    PipelineAnalysis,
    PipelineFinding,
    PipelineRecommendation,
    analyze_pipeline,
)
from apdo.pipeline.batched import BatchedPipelineDataset, unwrap_precollated_batch
from apdo.pipeline.cache import (
    CACHE_ADMISSION_POLICIES,
    CACHE_EVICTION_POLICIES,
    BoundedSampleCache,
    CachedPipelineDataset,
    CacheMemoryAccounting,
    CacheStats,
    SafeDiskSampleCache,
    build_sample_cache_key,
    clone_cached_value,
    estimate_payload_bytes,
)
from apdo.pipeline.economics import (
    PipelineEconomics,
    estimate_cache_hit_rate,
    evaluate_pipeline_economics,
)
from apdo.pipeline.optimizer import (
    PIPELINE_STRATEGIES,
    PipelineOptimizationPlan,
    PipelineValidationSummary,
    RejectedOptimization,
    optimize_pipeline,
)
from apdo.pipeline.report import (
    load_pipeline_report_json,
    render_pipeline_html,
    summarize_pipeline_report_dict,
)
from apdo.pipeline.spec import (
    DETERMINISM_MODES,
    PIPELINE_SCHEMA_VERSION,
    STAGE_KINDS,
    DatasetPipelineSpec,
    PipelineStage,
    StagedDataset,
)

__all__ = [
    "CACHE_ADMISSION_POLICIES",
    "CACHE_EVICTION_POLICIES",
    "DETERMINISM_MODES",
    "PIPELINE_SCHEMA_VERSION",
    "PIPELINE_STRATEGIES",
    "STAGE_KINDS",
    "BatchedPipelineDataset",
    "BoundedSampleCache",
    "CacheMemoryAccounting",
    "CacheStats",
    "CachedPipelineDataset",
    "DatasetPipelineSpec",
    "PipelineAnalysis",
    "PipelineEconomics",
    "PipelineFinding",
    "PipelineOptimizationPlan",
    "PipelineRecommendation",
    "PipelineStage",
    "PipelineValidationSummary",
    "RejectedOptimization",
    "SafeDiskSampleCache",
    "StagedDataset",
    "analyze_pipeline",
    "build_sample_cache_key",
    "clone_cached_value",
    "estimate_cache_hit_rate",
    "estimate_payload_bytes",
    "evaluate_pipeline_economics",
    "load_pipeline_report_json",
    "optimize_pipeline",
    "render_pipeline_html",
    "summarize_pipeline_report_dict",
    "unwrap_precollated_batch",
]
