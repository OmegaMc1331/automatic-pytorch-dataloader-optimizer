from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from apdo._version import __version__
from apdo.cache import ConfigCache
from apdo.config import KNOWLEDGE_POLICIES, SEARCH_STRATEGIES
from apdo.errors import ApdoError
from apdo.optimizer import optimize
from apdo.pipeline import (
    analyze_pipeline,
    load_pipeline_report_json,
    render_pipeline_html,
    summarize_pipeline_report_dict,
)
from apdo.predictive import (
    PREDICTIVE_MODEL_KINDS,
    KnowledgeStore,
    WorkloadFingerprint,
    predict_configurations,
    predict_from_fingerprint,
)
from apdo.profiler import profile
from apdo.runtime import (
    load_runtime_report_json,
    render_runtime_html,
    summarize_runtime_report_dict,
)
from apdo.stability import evaluate_stability


class _CliError(Exception):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apdo",
        description=(
            "Benchmark PyTorch DataLoader configurations and recommend settings "
            "for the current machine."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    benchmark = subparsers.add_parser(
        "benchmark",
        help="benchmark candidate DataLoader configurations",
        description=(
            "Load a map-style dataset, an existing DataLoader, or an explicit "
            "DataLoader factory, benchmark loader or end-to-end training settings, "
            "validate the recommendation, and print the result."
        ),
        epilog=(
            "Examples:\n"
            "  apdo benchmark --dataset my_project.data:build_loader "
            "--device auto --json report.json --html report.html\n"
            "  apdo benchmark --factory my_project.data:make_loader --mode training "
            "--training-step-factory my_project.train:make_step --epochs 3\n\n"
            "Dataset factories are zero-argument callables returning a map-style "
            "dataset or DataLoader. Dataloader factories accept one LoaderConfig "
            "argument and return an independent DataLoader. Training step factories "
            "are zero-argument callables returning a step(batch) callable that performs "
            "forward, loss, backward, and optimizer work. On Windows, classes must be "
            "defined at module level so worker processes can import them."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    input_group = benchmark.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--dataset",
        metavar="MODULE:FACTORY",
        help="import path of a zero-argument dataset or DataLoader factory",
    )
    input_group.add_argument(
        "--factory",
        metavar="MODULE:FACTORY",
        help=(
            "import path of a callable accepting LoaderConfig and returning an "
            "independent DataLoader"
        ),
    )
    benchmark.add_argument(
        "--mode",
        choices=("loader", "training"),
        default="loader",
        help="benchmark DataLoader only or end-to-end training (default: loader)",
    )
    benchmark.add_argument(
        "--epochs",
        type=_positive_int,
        default=None,
        help="epochs per trial; default 1 in loader mode and 3 in training mode",
    )
    benchmark.add_argument(
        "--training-step-factory",
        metavar="MODULE:FACTORY",
        default=None,
        help="import path of a zero-argument training step factory",
    )
    benchmark.add_argument(
        "--training-rounds",
        type=_at_least_two,
        default=2,
        help="measured training finalist rounds (default: 2)",
    )
    benchmark.add_argument(
        "--training-validation-rounds",
        type=_at_least_two,
        default=None,
        help="paired validation rounds in training mode (default: validation rounds)",
    )
    benchmark.add_argument(
        "--max-training-candidates",
        type=_positive_int,
        default=3,
        help="maximum end-to-end training finalists (default: 3)",
    )
    benchmark.add_argument(
        "--validation-policy",
        choices=("minimum", "positive"),
        default="minimum",
        help=(
            "minimum: lower 95%% bound must reach min-improvement; "
            "positive: lower bound must exceed zero (default: minimum)"
        ),
    )
    benchmark.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="batch size for dataset factories (default: 32); DataLoader batch size is preserved",
    )
    benchmark.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', 'cuda', or 'cuda:N' (default: auto)",
    )
    benchmark.add_argument(
        "--max-ram-gb",
        type=_positive_float,
        default=None,
        help="soft limit on observed benchmark memory growth",
    )
    benchmark.add_argument(
        "--warmup-runs",
        type=_positive_int,
        default=1,
        help="discarded warmup rounds per configuration (default: 1)",
    )
    benchmark.add_argument(
        "--repetitions",
        type=_at_least_two,
        default=3,
        help="legacy alias for measured search rounds (default: 3)",
    )
    benchmark.add_argument(
        "--rounds",
        type=_at_least_two,
        default=None,
        help="measured balanced search rounds per configuration (default: repetitions)",
    )
    benchmark.add_argument(
        "--seed",
        type=_nonnegative_int,
        default=42,
        help="seed for reproducible execution order (default: 42)",
    )
    benchmark.add_argument(
        "--validation-rounds",
        type=_at_least_two,
        default=10,
        help="independent paired validation rounds (default: 10; at least 8 valid pairs needed)",
    )
    benchmark.add_argument(
        "--min-improvement",
        type=_fraction,
        default=0.05,
        help="minimum validated relative gain, as a fraction (default: 0.05)",
    )
    benchmark.add_argument(
        "--no-validation",
        dest="validation",
        action="store_false",
        help=(
            "skip independent validation; the initial configuration is retained "
            "for an unconfirmed search result"
        ),
    )
    benchmark.add_argument(
        "--time-budget-s",
        type=_positive_float,
        default=None,
        help="cooperative optimization time budget in seconds",
    )
    benchmark.add_argument(
        "--search-strategy",
        choices=SEARCH_STRATEGIES,
        default="grid",
        help=(
            "grid search, adaptive screening, efficient diagnostic/pruned search, or "
            "predictive candidate prioritization (default: grid)"
        ),
    )
    benchmark.add_argument(
        "--knowledge-policy",
        choices=KNOWLEDGE_POLICIES,
        default=None,
        help=(
            "local predictive knowledge store policy "
            "(default: read_write for predictive, off otherwise)"
        ),
    )
    benchmark.add_argument(
        "--knowledge-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="local predictive knowledge store directory (default: ~/.apdo/knowledge)",
    )
    benchmark.add_argument(
        "--predictive-model",
        choices=PREDICTIVE_MODEL_KINDS,
        default="hybrid",
        help=(
            "predictive ranking model kind when using --search-strategy predictive "
            "(default: hybrid)"
        ),
    )
    benchmark.add_argument(
        "--recommendation-policy",
        choices=("performance", "profitable"),
        default="performance",
        help=(
            "performance: adopt any confirmed gain; profitable: also require positive "
            "modeled net savings (default: performance)"
        ),
    )
    benchmark.add_argument(
        "--early-stopping",
        dest="early_stopping",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "enable or disable diagnostic/economic early stopping "
            "(default: enabled for efficient search)"
        ),
    )
    benchmark.add_argument(
        "--planned-epochs",
        type=_positive_int,
        default=None,
        help="future epoch horizon for the profitability estimate",
    )
    benchmark.add_argument(
        "--planned-sessions",
        type=_positive_int,
        default=1,
        help="future training sessions for the profitability estimate (default: 1)",
    )
    benchmark.add_argument(
        "--cache-policy",
        choices=("off", "hint", "revalidate"),
        default="off",
        help="local recommendation cache behavior (default: off)",
    )
    benchmark.add_argument(
        "--cache-key",
        default=None,
        help="explicit cache key; otherwise a deterministic identity is used",
    )
    benchmark.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="local cache directory (default: ~/.apdo/cache)",
    )
    benchmark.add_argument(
        "--sample-count-fn",
        metavar="MODULE:FACTORY",
        default=None,
        help="optional factory returning a callable that counts samples in a batch",
    )
    batch_group = benchmark.add_mutually_exclusive_group()
    batch_group.add_argument(
        "--max-batches",
        type=_at_least_two,
        default=100,
        help="maximum batches per pass, including the first (default: 100)",
    )
    batch_group.add_argument(
        "--full-dataset",
        action="store_true",
        help="iterate every batch in each pass instead of limiting max_batches",
    )
    benchmark.add_argument(
        "--max-workers",
        type=_positive_int,
        default=None,
        help="maximum num_workers value to test (default: min(8, available CPUs))",
    )
    benchmark.add_argument(
        "--timing-profile",
        choices=("standard", "detailed"),
        default="standard",
        help=(
            "standard: whole-cycle CUDA events; detailed: add transfer and per-step "
            "device events without per-batch synchronization (default: standard)"
        ),
    )
    benchmark.add_argument(
        "--selection-metric",
        choices=("sustained", "amortized"),
        default="sustained",
        help=(
            "sustained: execution throughput excluding first loader batch; "
            "amortized: all samples divided by complete trial wall (default: sustained)"
        ),
    )
    benchmark.add_argument(
        "--comparability-policy",
        choices=("off", "warn", "strict"),
        default="warn",
        help=(
            "off: no comparison diagnostics; warn: report observed mismatches; "
            "strict: require verified sample identity (default: warn)"
        ),
    )
    benchmark.add_argument(
        "--sample-fingerprint",
        metavar="MODULE:FACTORY",
        default=None,
        help=(
            "import path of a factory returning a callable that hashes stable sample "
            "identifiers for batch comparability"
        ),
    )
    benchmark.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the structured JSON report to PATH",
    )
    benchmark.add_argument(
        "--html",
        dest="html_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the standalone HTML report to PATH",
    )
    benchmark.set_defaults(handler=_run_benchmark, validation=True)
    stability = subparsers.add_parser(
        "stability",
        help="repeat independent optimizations and summarize recommendation stability",
        description=(
            "Run the same optimization experiment multiple times with independent "
            "seeds, retain partial failures, and report recommendation agreement, "
            "gain uncertainty, throughput spread, and comparability outcomes."
        ),
        epilog=(
            "Examples:\n"
            "  apdo stability --dataset my_project.data:build_loader --runs 5 "
            "--json stability.json --html stability.html\n"
            "  apdo stability --factory my_project.data:make_loader --mode training "
            "--training-step-factory my_project.train:make_step --runs 3"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    stability_input = stability.add_mutually_exclusive_group(required=True)
    stability_input.add_argument(
        "--dataset",
        metavar="MODULE:FACTORY",
        help="import path of a zero-argument dataset or DataLoader factory",
    )
    stability_input.add_argument(
        "--factory",
        metavar="MODULE:FACTORY",
        help=(
            "import path of a callable accepting LoaderConfig and returning "
            "an independent DataLoader"
        ),
    )
    stability.add_argument(
        "--mode",
        choices=("loader", "training"),
        default="loader",
        help="benchmark DataLoader only or end-to-end training (default: loader)",
    )
    stability.add_argument("--epochs", type=_positive_int, default=None)
    stability.add_argument("--training-step-factory", metavar="MODULE:FACTORY", default=None)
    stability.add_argument("--training-rounds", type=_at_least_two, default=2)
    stability.add_argument("--training-validation-rounds", type=_at_least_two, default=None)
    stability.add_argument("--max-training-candidates", type=_positive_int, default=3)
    stability.add_argument(
        "--validation-policy", choices=("minimum", "positive"), default="minimum"
    )
    stability.add_argument("--batch-size", type=_positive_int, default=None)
    stability.add_argument("--device", default="auto")
    stability.add_argument("--max-ram-gb", type=_positive_float, default=None)
    stability.add_argument("--warmup-runs", type=_positive_int, default=1)
    stability.add_argument("--rounds", type=_at_least_two, default=3)
    stability.add_argument("--validation-rounds", type=_at_least_two, default=10)
    stability.add_argument("--min-improvement", type=_fraction, default=0.05)
    stability.add_argument("--max-workers", type=_positive_int, default=None)
    stability.add_argument("--max-batches", type=_at_least_two, default=100)
    stability.add_argument("--sample-count-fn", metavar="MODULE:FACTORY", default=None)
    stability.add_argument("--sample-fingerprint", metavar="MODULE:FACTORY", default=None)
    stability.add_argument("--timing-profile", choices=("standard", "detailed"), default="standard")
    stability.add_argument(
        "--selection-metric", choices=("sustained", "amortized"), default="sustained"
    )
    stability.add_argument(
        "--comparability-policy", choices=("off", "warn", "strict"), default="warn"
    )
    stability.add_argument("--time-budget-s", type=_positive_float, default=None)
    stability.add_argument(
        "--search-strategy",
        choices=SEARCH_STRATEGIES,
        default="grid",
    )
    stability.add_argument(
        "--knowledge-policy",
        choices=KNOWLEDGE_POLICIES,
        default=None,
    )
    stability.add_argument("--knowledge-dir", type=Path, default=None, metavar="PATH")
    stability.add_argument(
        "--predictive-model",
        choices=PREDICTIVE_MODEL_KINDS,
        default="hybrid",
    )
    stability.add_argument(
        "--recommendation-policy",
        choices=("performance", "profitable"),
        default="performance",
    )
    stability.add_argument(
        "--early-stopping",
        dest="early_stopping",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    stability.add_argument("--planned-epochs", type=_positive_int, default=None)
    stability.add_argument("--planned-sessions", type=_positive_int, default=1)
    stability.add_argument("--cache-policy", choices=("off", "hint", "revalidate"), default="off")
    stability.add_argument("--cache-key", default=None)
    stability.add_argument("--cache-dir", type=Path, default=None, metavar="PATH")
    stability.add_argument(
        "--runs",
        type=_positive_int,
        default=5,
        help="independent optimization runs (default: 5)",
    )
    stability.add_argument(
        "--base-seed",
        type=_nonnegative_int,
        default=42,
        help="first seed; later runs use base_seed + run_index (default: 42)",
    )
    stability.add_argument("--no-validation", dest="validation", action="store_false")
    stability.add_argument("--json", dest="json_path", type=Path, default=None, metavar="PATH")
    stability.add_argument("--html", dest="html_path", type=Path, default=None, metavar="PATH")
    stability.set_defaults(handler=_run_stability, validation=True)
    cache = subparsers.add_parser(
        "cache",
        help="inspect or clear the local recommendation cache",
        description="Inspect or clear the opt-in local recommendation cache.",
    )
    cache_commands = cache.add_subparsers(dest="cache_command", metavar="command", required=True)
    cache_list = cache_commands.add_parser("list", help="list cached recommendations")
    cache_list.add_argument("--directory", type=Path, default=None, metavar="PATH")
    cache_list.set_defaults(handler=_run_cache)
    cache_clear = cache_commands.add_parser("clear", help="delete cached recommendations")
    cache_clear.add_argument("--directory", type=Path, default=None, metavar="PATH")
    cache_clear.add_argument(
        "--yes",
        action="store_true",
        help="confirm deletion of all cached recommendations",
    )
    cache_clear.set_defaults(handler=_run_cache)

    prof = subparsers.add_parser(
        "profile",
        help="profile a DataLoader configuration and diagnose bottlenecks",
        description=(
            "Measure a single DataLoader configuration in loader-only or training-aware mode, "
            "report latency, lifecycle, resources, and bottleneck findings, and export JSON, "
            "offline HTML, or Chrome/Perfetto trace files."
        ),
        epilog=(
            "Examples:\n"
            "  apdo profile --dataset my_project.data:build_loader "
            "--device auto --json profile.json --html profile.html\n"
            "  apdo profile --dataset my_project.data:build_loader --mode training "
            "--training-step-factory my_project.train:make_step --trace trace.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    prof_input = prof.add_mutually_exclusive_group(required=True)
    prof_input.add_argument(
        "--dataset",
        metavar="MODULE:FACTORY",
        help="import path of a zero-argument dataset or DataLoader factory",
    )
    prof_input.add_argument(
        "--factory",
        metavar="MODULE:FACTORY",
        help=(
            "import path of a callable accepting LoaderConfig and returning an "
            "independent DataLoader"
        ),
    )
    prof.add_argument(
        "--mode",
        choices=("loader", "training"),
        default="loader",
        help="profile DataLoader only or end-to-end training (default: loader)",
    )
    prof.add_argument(
        "--epochs",
        type=_positive_int,
        default=1,
        help="number of epochs to profile (default: 1)",
    )
    prof.add_argument(
        "--training-step-factory",
        metavar="MODULE:FACTORY",
        default=None,
        help="import path of a zero-argument training step factory",
    )
    prof.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="batch size for dataset factories (default: 32); DataLoader batch size is preserved",
    )
    prof.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', 'cuda', or 'cuda:N' (default: auto)",
    )
    prof_batch = prof.add_mutually_exclusive_group()
    prof_batch.add_argument(
        "--max-batches",
        type=_at_least_two,
        default=100,
        help="maximum batches per epoch (default: 100)",
    )
    prof_batch.add_argument(
        "--full-dataset",
        action="store_true",
        help="iterate every batch in each epoch instead of limiting max_batches",
    )
    prof.add_argument(
        "--timing-profile",
        choices=("standard", "detailed"),
        default="standard",
        help="standard: whole-cycle CUDA events; detailed: per-batch transfer/step events",
    )
    prof.add_argument(
        "--sync-per-batch",
        action="store_true",
        help="opt-in per-batch CUDA synchronization (destroys async overlap; adds warning)",
    )
    prof.add_argument(
        "--instrument-stages",
        action="store_true",
        help="wrap dataset __getitem__ and collate_fn on the isolated profiling loader",
    )
    prof.add_argument(
        "--torch-profiler",
        action="store_true",
        help="collect an optional PyTorch Profiler top-operator summary",
    )
    prof.add_argument(
        "--max-timeline-batches",
        type=_positive_int,
        default=2000,
        help="maximum per-batch timeline entries kept in memory (default: 2000)",
    )
    prof.add_argument(
        "--max-ram-gb",
        type=_positive_float,
        default=None,
        help="soft limit on observed profiling memory growth",
    )
    prof.add_argument(
        "--seed",
        type=_nonnegative_int,
        default=42,
        help="seed for isolated RNG state (default: 42)",
    )
    prof.add_argument(
        "--planned-epochs",
        type=_positive_int,
        default=None,
        help="optional planned epoch horizon for lifecycle projection",
    )
    prof.add_argument(
        "--sample-count-fn",
        metavar="MODULE:FACTORY",
        default=None,
        help="optional factory returning a callable that counts samples in a batch",
    )
    prof.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the structured profiler JSON report to PATH",
    )
    prof.add_argument(
        "--html",
        dest="html_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the offline HTML profiler dashboard to PATH",
    )
    prof.add_argument(
        "--trace",
        dest="trace_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write a Perfetto / Chrome Trace Event JSON file of observed host spans to PATH",
    )
    prof.set_defaults(handler=_run_profile)

    pred = subparsers.add_parser(
        "predict",
        help="predict candidate DataLoader rankings from a profile without running full search",
        description=(
            "Profile a DataLoader configuration (or load an exported fingerprint JSON) and "
            "predict candidate rankings using local historical evidence and physics heuristics."
        ),
    )
    pred_input = pred.add_mutually_exclusive_group(required=True)
    pred_input.add_argument(
        "--dataset",
        metavar="MODULE:FACTORY",
        help="import path of a zero-argument dataset or DataLoader factory",
    )
    pred_input.add_argument(
        "--factory",
        metavar="MODULE:FACTORY",
        help="import path of a callable accepting LoaderConfig and returning a DataLoader",
    )
    pred_input.add_argument(
        "--fingerprint-json",
        type=Path,
        metavar="PATH",
        help="path to a JSON file containing a serialized WorkloadFingerprint",
    )
    pred.add_argument("--mode", choices=("loader", "training"), default="loader")
    pred.add_argument("--epochs", type=_positive_int, default=1)
    pred.add_argument("--training-step-factory", metavar="MODULE:FACTORY", default=None)
    pred.add_argument("--batch-size", type=_positive_int, default=None)
    pred.add_argument("--device", default="auto")
    pred.add_argument("--max-batches", type=_at_least_two, default=100)
    pred.add_argument("--max-workers", type=_positive_int, default=None)
    pred.add_argument("--max-ram-gb", type=_positive_float, default=None)
    pred.add_argument("--planned-epochs", type=_positive_int, default=None)
    pred.add_argument("--planned-sessions", type=_positive_int, default=1)
    pred.add_argument("--selection-metric", choices=("sustained", "amortized"), default="sustained")
    pred.add_argument(
        "--model",
        dest="predictive_model",
        choices=PREDICTIVE_MODEL_KINDS,
        default="hybrid",
    )
    pred.add_argument("--knowledge-dir", type=Path, default=None, metavar="PATH")
    pred.add_argument("--seed", type=_nonnegative_int, default=42)
    pred.add_argument("--json", dest="json_path", type=Path, default=None, metavar="PATH")
    pred.set_defaults(handler=_run_predict)

    know = subparsers.add_parser(
        "knowledge",
        help="inspect, export, import, or clear the local predictive knowledge store",
        description="Manage the optional local APDO historical benchmark knowledge store.",
    )
    know_cmds = know.add_subparsers(dest="knowledge_command", metavar="command", required=True)
    know_inspect = know_cmds.add_parser("inspect", help="show knowledge store statistics")
    know_inspect.add_argument("--directory", type=Path, default=None, metavar="PATH")
    know_inspect.set_defaults(handler=_run_knowledge)
    know_list = know_cmds.add_parser("list", help="list stored knowledge records")
    know_list.add_argument("--directory", type=Path, default=None, metavar="PATH")
    know_list.add_argument("--limit", type=_positive_int, default=20)
    know_list.set_defaults(handler=_run_knowledge)
    know_export = know_cmds.add_parser("export", help="export knowledge store to JSON")
    know_export.add_argument("path", type=Path, metavar="PATH")
    know_export.add_argument("--directory", type=Path, default=None, metavar="PATH")
    know_export.set_defaults(handler=_run_knowledge)
    know_import = know_cmds.add_parser("import", help="import knowledge records from JSON")
    know_import.add_argument("path", type=Path, metavar="PATH")
    know_import.add_argument("--directory", type=Path, default=None, metavar="PATH")
    know_import.set_defaults(handler=_run_knowledge)
    know_clear = know_cmds.add_parser("clear", help="delete all local knowledge records")
    know_clear.add_argument("--directory", type=Path, default=None, metavar="PATH")
    know_clear.add_argument(
        "--yes",
        action="store_true",
        help="confirm deletion of all local knowledge records",
    )
    know_clear.set_defaults(handler=_run_knowledge)

    rt_rep = subparsers.add_parser(
        "runtime-report",
        help="inspect or render an offline HTML timeline from a saved RuntimeReport JSON",
        description=(
            "Read a serialized APDO RuntimeReport JSON file, display a concise summary, "
            "and optionally render an offline interactive HTML timeline."
        ),
    )
    rt_rep.add_argument("path", type=Path, metavar="PATH", help="path to RuntimeReport JSON")
    rt_rep.add_argument(
        "--html",
        dest="html_path",
        type=Path,
        default=None,
        metavar="HTML_PATH",
        help="write an offline HTML timeline report to HTML_PATH",
    )
    rt_rep.set_defaults(handler=_run_runtime_report)

    pl_an = subparsers.add_parser(
        "pipeline-analyze",
        help="analyze dataset pipeline stage costs and caching/batching opportunities",
        description=(
            "Profile a dataset or DataLoader pipeline using APDO's profiler, diagnose "
            "stage bottlenecks, estimate cache footprints, and export Pipeline Schema 1.0 "
            "JSON and offline HTML reports."
        ),
    )
    pl_an.add_argument(
        "--dataset",
        required=True,
        metavar="MODULE:FACTORY",
        help="import path of a zero-argument dataset or DataLoader factory",
    )
    pl_an.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="batch size when --dataset returns a Dataset (default: 32)",
    )
    pl_an.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', 'cuda', or 'cuda:N' (default: auto)",
    )
    pl_an.add_argument(
        "--max-batches",
        type=_at_least_two,
        default=64,
        help="maximum batches measured during pipeline analysis (default: 64)",
    )
    pl_an.add_argument(
        "--planned-epochs",
        type=_positive_int,
        default=10,
        help="planned training epochs for cache reuse estimation (default: 10)",
    )
    pl_an.add_argument(
        "--max-cache-mb",
        type=_positive_float,
        default=256.0,
        help="per-process cache memory budget in MiB for analysis (default: 256)",
    )
    pl_an.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the Pipeline Schema 1.0 JSON analysis report to PATH",
    )
    pl_an.add_argument(
        "--html",
        dest="html_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write an offline HTML pipeline report to PATH",
    )
    pl_an.set_defaults(handler=_run_pipeline_analyze)

    pl_rep = subparsers.add_parser(
        "pipeline-report",
        help="inspect or render offline HTML from a saved Pipeline Schema 1.0 JSON report",
        description=(
            "Read a serialized APDO PipelineAnalysis or PipelineOptimizationPlan JSON file, "
            "print a concise summary, and optionally render an offline HTML report."
        ),
    )
    pl_rep.add_argument("path", type=Path, metavar="PATH", help="path to pipeline JSON report")
    pl_rep.add_argument(
        "--html",
        dest="html_path",
        type=Path,
        default=None,
        metavar="HTML_PATH",
        help="write an offline HTML pipeline report to HTML_PATH",
    )
    pl_rep.set_defaults(handler=_run_pipeline_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("apdo: benchmark interrupted", file=sys.stderr)
        return 130


def _run_benchmark(args: argparse.Namespace) -> int:
    try:
        data = _load_dataset(args.dataset) if args.dataset is not None else None
        dataloader_factory = (
            _load_attribute(args.factory, "loader factory") if args.factory is not None else None
        )
        training_step_factory = (
            _load_attribute(args.training_step_factory, "training step factory")
            if args.training_step_factory is not None
            else None
        )
        sample_count_fn = (
            _load_factory(args.sample_count_fn, "sample-count")
            if args.sample_count_fn is not None
            else None
        )
        sample_fingerprint = (
            _load_factory(args.sample_fingerprint, "sample-fingerprint")
            if args.sample_fingerprint is not None
            else None
        )
    except _CliError as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1

    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    try:
        result = optimize(
            data,
            batch_size=args.batch_size,
            device=args.device,
            max_ram_gb=args.max_ram_gb,
            dataloader_factory=dataloader_factory,
            mode=args.mode,
            epochs=args.epochs,
            training_step_factory=training_step_factory,
            training_rounds=args.training_rounds,
            training_validation_rounds=args.training_validation_rounds,
            max_training_candidates=args.max_training_candidates,
            validation_policy=args.validation_policy,
            warmup_runs=args.warmup_runs,
            repetitions=args.repetitions,
            rounds=args.rounds,
            max_batches=None if args.full_dataset else args.max_batches,
            max_workers=args.max_workers,
            seed=args.seed,
            validation=args.validation,
            validation_rounds=args.validation_rounds,
            min_improvement=args.min_improvement,
            time_budget_s=args.time_budget_s,
            search_strategy=args.search_strategy,
            planned_epochs=args.planned_epochs,
            planned_sessions=args.planned_sessions,
            cache_policy=args.cache_policy,
            cache_key=args.cache_key,
            cache_directory=args.cache_dir,
            sample_count_fn=sample_count_fn,
            timing_profile=args.timing_profile,
            selection_metric=args.selection_metric,
            comparability_policy=args.comparability_policy,
            sample_fingerprint_fn=sample_fingerprint,
            progress=progress,
            recommendation_policy=args.recommendation_policy,
            early_stopping=args.early_stopping,
            knowledge_policy=args.knowledge_policy,
            knowledge_directory=args.knowledge_dir,
            predictive_model=args.predictive_model,
        )
    except (ApdoError, OSError) as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1

    print(result.summary())
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    try:
        if args.json_path is not None:
            result.to_json(args.json_path)
            print(f"JSON report written to {args.json_path}")
        if args.html_path is not None:
            result.to_html(args.html_path)
            print(f"HTML report written to {args.html_path}")
    except OSError as exc:
        print(f"apdo: could not write report: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stability(args: argparse.Namespace) -> int:
    try:
        data = _load_dataset(args.dataset) if args.dataset is not None else None
        dataloader_factory = (
            _load_attribute(args.factory, "loader factory") if args.factory is not None else None
        )
        training_step_factory = (
            _load_attribute(args.training_step_factory, "training step factory")
            if args.training_step_factory is not None
            else None
        )
        sample_count_fn = (
            _load_factory(args.sample_count_fn, "sample-count")
            if args.sample_count_fn is not None
            else None
        )
        sample_fingerprint = (
            _load_factory(args.sample_fingerprint, "sample-fingerprint")
            if args.sample_fingerprint is not None
            else None
        )
    except _CliError as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1

    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    def experiment(seed: int) -> Any:
        return optimize(
            data,
            batch_size=args.batch_size,
            device=args.device,
            max_ram_gb=args.max_ram_gb,
            dataloader_factory=dataloader_factory,
            mode=args.mode,
            epochs=args.epochs,
            training_step_factory=training_step_factory,
            training_rounds=args.training_rounds,
            training_validation_rounds=args.training_validation_rounds,
            max_training_candidates=args.max_training_candidates,
            validation_policy=args.validation_policy,
            warmup_runs=args.warmup_runs,
            repetitions=args.rounds,
            rounds=None,
            max_batches=args.max_batches,
            max_workers=args.max_workers,
            seed=seed,
            validation=args.validation,
            validation_rounds=args.validation_rounds,
            min_improvement=args.min_improvement,
            time_budget_s=args.time_budget_s,
            search_strategy=args.search_strategy,
            planned_epochs=args.planned_epochs,
            planned_sessions=args.planned_sessions,
            cache_policy=args.cache_policy,
            cache_key=args.cache_key,
            cache_directory=args.cache_dir,
            sample_count_fn=sample_count_fn,
            timing_profile=args.timing_profile,
            selection_metric=args.selection_metric,
            comparability_policy=args.comparability_policy,
            sample_fingerprint_fn=sample_fingerprint,
            progress=progress,
            recommendation_policy=args.recommendation_policy,
            early_stopping=args.early_stopping,
            knowledge_policy=args.knowledge_policy,
            knowledge_directory=args.knowledge_dir,
            predictive_model=args.predictive_model,
        )

    report = evaluate_stability(
        experiment,
        runs=args.runs,
        base_seed=args.base_seed,
        progress=progress,
    )
    print(report.summary_text())
    for warning in report.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    try:
        if args.json_path is not None:
            report.to_json(args.json_path)
            print(f"JSON stability report written to {args.json_path}")
        if args.html_path is not None:
            report.to_html(args.html_path)
            print(f"HTML stability report written to {args.html_path}")
    except OSError as exc:
        print(f"apdo: could not write stability report: {exc}", file=sys.stderr)
        return 1
    return 0 if report.summary.runs_succeeded else 1


def _run_cache(args: argparse.Namespace) -> int:
    cache = ConfigCache(args.directory)
    if args.cache_command == "list":
        entries = cache.list_entries()
        if not entries:
            print(f"No cached recommendations in {cache.directory}")
            return 0
        print(f"Cached recommendations in {cache.directory}: {len(entries)}")
        for entry in entries:
            gain = (
                f"{entry.improvement_percent:+.1f}%"
                if entry.improvement_percent is not None
                else "n/a"
            )
            print(
                f"  {entry.created_at}  {entry.key[:12]}  "
                f"{entry.validation_status}  gain={gain}  "
                f"{entry.recommended_config.describe()}"
            )
        return 0
    if not args.yes:
        print(
            "apdo: cache clear requires --yes to delete cached recommendations",
            file=sys.stderr,
        )
        return 2
    try:
        removed = cache.clear()
    except OSError as exc:
        print(f"apdo: could not clear cache: {exc}", file=sys.stderr)
        return 1
    print(f"Removed {removed} cached recommendation(s) from {cache.directory}")
    return 0


def _run_profile(args: argparse.Namespace) -> int:
    try:
        data = _load_dataset(args.dataset) if args.dataset is not None else None
        dataloader_factory = (
            _load_attribute(args.factory, "loader factory") if args.factory is not None else None
        )
        training_step_factory = (
            _load_attribute(args.training_step_factory, "training step factory")
            if args.training_step_factory is not None
            else None
        )
        sample_count_fn = (
            _load_factory(args.sample_count_fn, "sample-count")
            if args.sample_count_fn is not None
            else None
        )
    except _CliError as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1

    try:
        result = profile(
            data,
            batch_size=args.batch_size,
            device=args.device,
            dataloader_factory=dataloader_factory,
            mode=args.mode,
            epochs=args.epochs,
            training_step_factory=training_step_factory,
            max_batches=None if args.full_dataset else args.max_batches,
            timing_profile=args.timing_profile,
            sync_per_batch=args.sync_per_batch,
            instrument_stages=args.instrument_stages,
            max_timeline_batches=args.max_timeline_batches,
            max_ram_gb=args.max_ram_gb,
            seed=args.seed,
            sample_count_fn=sample_count_fn,
            planned_epochs=args.planned_epochs,
            torch_profiler=args.torch_profiler,
        )
    except (ApdoError, OSError) as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1

    print(result.summary())
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    try:
        if args.json_path is not None:
            result.to_json(args.json_path)
            print(f"JSON profile report written to {args.json_path}")
        if args.html_path is not None:
            result.to_html(args.html_path)
            print(f"HTML profile report written to {args.html_path}")
        if args.trace_path is not None:
            result.to_chrome_trace(args.trace_path)
            print(f"Chrome trace written to {args.trace_path}")
    except OSError as exc:
        print(f"apdo: could not write profile report: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_predict(args: argparse.Namespace) -> int:
    import json as _json

    try:
        if args.fingerprint_json is not None:
            raw = _json.loads(args.fingerprint_json.read_text(encoding="utf-8"))
            if (
                isinstance(raw, dict)
                and "fingerprint" in raw
                and isinstance(raw["fingerprint"], dict)
            ):
                raw = raw["fingerprint"]
            fp = WorkloadFingerprint.from_dict(raw)
            store = KnowledgeStore(args.knowledge_dir)
            records, _, _ = store.load_all()
            pred = predict_from_fingerprint(
                fp,
                records=records,
                selection_metric=args.selection_metric,
                max_workers=args.max_workers,
                max_ram_gb=args.max_ram_gb,
                model_kind=args.predictive_model,
            )
        else:
            data = _load_dataset(args.dataset) if args.dataset is not None else None
            dataloader_factory = (
                _load_attribute(args.factory, "loader factory")
                if args.factory is not None
                else None
            )
            training_step_factory = (
                _load_attribute(args.training_step_factory, "training step factory")
                if args.training_step_factory is not None
                else None
            )
            prof = profile(
                data,
                batch_size=args.batch_size,
                device=args.device,
                dataloader_factory=dataloader_factory,
                mode=args.mode,
                epochs=args.epochs,
                training_step_factory=training_step_factory,
                max_batches=args.max_batches,
                max_ram_gb=args.max_ram_gb,
                seed=args.seed,
                planned_epochs=args.planned_epochs,
            )
            pred = predict_configurations(
                prof,
                knowledge_directory=args.knowledge_dir,
                selection_metric=args.selection_metric,
                max_workers=args.max_workers,
                planned_epochs=args.planned_epochs,
                planned_sessions=args.planned_sessions,
                max_ram_gb=args.max_ram_gb,
                model_kind=args.predictive_model,
            )
    except (_CliError, ApdoError, OSError, ValueError, TypeError) as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1

    print(pred.summary())
    if args.json_path is not None:
        try:
            pred.to_json(args.json_path)
            print(f"JSON prediction written to {args.json_path}")
        except OSError as exc:
            print(f"apdo: could not write prediction report: {exc}", file=sys.stderr)
            return 1
    return 0


def _run_knowledge(args: argparse.Namespace) -> int:
    store = KnowledgeStore(args.directory)
    cmd = args.knowledge_command
    if cmd == "inspect":
        print(store.inspect().summary())
        return 0
    if cmd == "list":
        records = store.list_records()
        if not records:
            print(f"No knowledge records in {store.directory}")
            return 0
        shown = records[-args.limit :]
        print(f"Knowledge records in {store.directory}: showing {len(shown)} of {len(records)}")
        for rec in shown:
            rel = (
                f"{rec.relative_sustained_throughput:.2f}x"
                if rec.relative_sustained_throughput is not None
                else "n/a"
            )
            print(
                f"  {rec.created_at[:19]}  {rec.record_id[:10]}  {rec.outcome:<9}  "
                f"{rec.validation_status:<13}  rel={rel:<6}  {rec.config.describe()}"
            )
        return 0
    if cmd == "export":
        try:
            count = store.export_json(args.path)
        except OSError as exc:
            print(f"apdo: could not export knowledge store: {exc}", file=sys.stderr)
            return 1
        print(f"Exported {count} knowledge record(s) to {args.path}")
        return 0
    if cmd == "import":
        try:
            report = store.import_json(args.path)
        except (ApdoError, OSError) as exc:
            print(f"apdo: could not import knowledge store: {exc}", file=sys.stderr)
            return 1
        print(
            f"Imported {report.imported} record(s) from {report.source_path} "
            f"(deduplicated: {report.deduplicated}, malformed: {report.rejected_malformed}, "
            f"incompatible: {report.rejected_incompatible})"
        )
        return 0
    if not args.yes:
        print(
            "apdo: knowledge clear requires --yes to delete local knowledge records",
            file=sys.stderr,
        )
        return 2
    try:
        removed = store.clear()
    except OSError as exc:
        print(f"apdo: could not clear knowledge store: {exc}", file=sys.stderr)
        return 1
    print(f"Removed {removed} knowledge record(s) from {store.directory}")
    return 0


def _run_runtime_report(args: argparse.Namespace) -> int:
    try:
        payload = load_runtime_report_json(args.path)
    except (OSError, ValueError) as exc:
        print(f"apdo: could not read runtime report: {exc}", file=sys.stderr)
        return 1
    print(summarize_runtime_report_dict(payload))
    if args.html_path is not None:
        try:
            args.html_path.parent.mkdir(parents=True, exist_ok=True)
            args.html_path.write_text(render_runtime_html(payload), encoding="utf-8")
            print(f"HTML runtime report written to {args.html_path}")
        except OSError as exc:
            print(f"apdo: could not write HTML runtime report: {exc}", file=sys.stderr)
            return 1
    return 0


def _run_pipeline_analyze(args: argparse.Namespace) -> int:
    from torch.utils.data import DataLoader as TorchDataLoader

    try:
        data = _load_dataset(args.dataset)
    except _CliError as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1
    try:
        max_cache_bytes = max(1, int(args.max_cache_mb * 1024 * 1024))
        if isinstance(data, TorchDataLoader):
            analysis = analyze_pipeline(
                dataloader=data,
                device=args.device,
                max_batches=args.max_batches,
                planned_epochs=args.planned_epochs,
                max_cache_bytes=max_cache_bytes,
            )
        else:
            analysis = analyze_pipeline(
                dataset=data,
                batch_size=args.batch_size,
                device=args.device,
                max_batches=args.max_batches,
                planned_epochs=args.planned_epochs,
                max_cache_bytes=max_cache_bytes,
            )
    except (ApdoError, OSError) as exc:
        print(f"apdo: {exc}", file=sys.stderr)
        return 1
    print(analysis.summary())
    if args.json_path is not None:
        analysis.to_json(args.json_path)
        print(f"JSON pipeline analysis written to {args.json_path}")
    if args.html_path is not None:
        analysis.to_html(args.html_path)
        print(f"HTML pipeline analysis written to {args.html_path}")
    return 0


def _run_pipeline_report(args: argparse.Namespace) -> int:
    try:
        payload = load_pipeline_report_json(args.path)
    except (OSError, ValueError) as exc:
        print(f"apdo: could not read pipeline report: {exc}", file=sys.stderr)
        return 1
    print(summarize_pipeline_report_dict(payload))
    if args.html_path is not None:
        try:
            args.html_path.parent.mkdir(parents=True, exist_ok=True)
            args.html_path.write_text(render_pipeline_html(payload), encoding="utf-8")
            print(f"HTML pipeline report written to {args.html_path}")
        except OSError as exc:
            print(f"apdo: could not write HTML pipeline report: {exc}", file=sys.stderr)
            return 1
    return 0


def _load_dataset(specification: str) -> Any:
    return _load_factory(specification, "dataset")


def _load_attribute(specification: str, kind: str) -> Any:
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name or not attribute:
        raise _CliError(f"invalid {kind} specification {specification!r}; expected MODULE:FACTORY")

    current_directory = str(Path.cwd())
    if current_directory not in sys.path:
        sys.path.insert(0, current_directory)

    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise _CliError(
            f"could not import {kind} module {module_name!r}: {type(exc).__name__}: {exc}"
        ) from exc

    value = getattr(module, attribute, None)
    if value is None:
        raise _CliError(f"{kind} module {module_name!r} has no attribute {attribute!r}")
    if not callable(value):
        raise _CliError(f"{kind} attribute {module_name}:{attribute} is not callable")
    return value


def _load_factory(specification: str, kind: str) -> Any:
    factory = _load_attribute(specification, kind)
    try:
        return factory()
    except Exception as exc:
        raise _CliError(
            f"{kind} factory {specification!r} failed: {type(exc).__name__}: {exc}"
        ) from exc


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be at least 0")
    return parsed


def _at_least_two(value: str) -> int:
    parsed = _positive_int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("value must be at least 2")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from exc
    if parsed <= 0 or parsed != parsed or parsed == float("inf"):
        raise argparse.ArgumentTypeError("value must be a positive finite number")
    return parsed


def _fraction(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from exc
    if parsed < 0 or parsed >= 1 or parsed != parsed:
        raise argparse.ArgumentTypeError("value must be a finite fraction from 0 up to 1")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
