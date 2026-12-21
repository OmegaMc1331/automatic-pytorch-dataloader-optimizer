from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from apdo.pipeline.spec import PIPELINE_SCHEMA_VERSION


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt_bytes(nbytes: int | float | None) -> str:
    if nbytes is None:
        return "n/a"
    val = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(val) < 1024.0 or unit == "GiB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} GiB"


def _fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if abs(seconds) < 0.01:
        return f"{seconds * 1000.0:.2f} ms"
    return f"{seconds:.3f} s"


def _fmt_pct(frac: float | None) -> str:
    if frac is None:
        return "n/a"
    return f"{frac * 100.0:.1f}%"


def _render_stage_bar_svg(stages: Mapping[str, Any]) -> str:
    items = []
    for name, data in stages.items():
        if name == "dataset_getitem":
            continue
        share = data.get("share_of_instrumented_work")
        if isinstance(share, (int, float)) and share > 0.0:
            items.append((name, float(share), float(data.get("cumulative_worker_time_s", 0.0))))
    if not items:
        return "<p class='muted'>No per-stage timing breakdown was instrumented.</p>"
    items.sort(key=lambda x: x[1], reverse=True)
    items = items[:10]
    row_h = 28
    width = 680
    height = 24 + len(items) * row_h
    label_w = 210
    bar_max_w = 340
    lines = [
        f"<svg viewBox='0 0 {width} {height}' width='100%' height='{height}' "
        "role='img' aria-label='Pipeline stage cost breakdown'>",
        "<style>.lbl{font:12px system-ui,sans-serif;fill:#1f2937;}"
        ".val{font:12px monospace;fill:#374151;}</style>",
    ]
    palette = ("#2563eb", "#0891b2", "#7c3aed", "#d97706", "#059669", "#dc2626")
    for idx, (name, share, cum_s) in enumerate(items):
        y = 12 + idx * row_h
        bar_w = max(4.0, min(bar_max_w, share * bar_max_w))
        color = palette[idx % len(palette)]
        lines.append(
            f"<text x='4' y='{y + 16}' class='lbl'>{_esc(name[:28])}</text>"
            f"<rect x='{label_w}' y='{y + 4}' width='{bar_w:.1f}' height='16' "
            f"rx='3' fill='{color}'/>"
            f"<text x='{label_w + bar_w + 8:.1f}' y='{y + 16}' class='val'>"
            f"{share * 100.0:.1f}% ({cum_s * 1000.0:.1f} ms)</text>"
        )
    lines.append("</svg>")
    return "\n".join(lines)


def render_pipeline_html(payload: Mapping[str, Any]) -> str:
    """Render an offline, XSS-escaped HTML report for a Pipeline Schema 1.0 document."""
    kind = str(payload.get("report_kind", "pipeline_analysis"))
    title = (
        "APDO Dataset Pipeline Optimization Plan"
        if kind == "pipeline_optimization_plan"
        else "APDO Dataset Pipeline Analysis"
    )
    apdo_version = payload.get("apdo_version", "")
    schema_version = payload.get("schema_version", PIPELINE_SCHEMA_VERSION)
    created_at = payload.get("created_at", "")

    analysis = payload.get("analysis") if kind == "pipeline_optimization_plan" else payload
    if not isinstance(analysis, Mapping):
        analysis = {}
    stage_costs = analysis.get("stage_costs") or {}
    findings = analysis.get("findings") or []
    recommendations = analysis.get("recommendations") or []
    limitations = list(payload.get("semantic_limitations") or analysis.get("limitations") or [])

    cards: list[tuple[str, str]] = []
    if kind == "pipeline_optimization_plan":
        econ = payload.get("economics") or {}
        val = payload.get("validation") or {}
        cards.extend(
            [
                ("Recommended Strategy", str(payload.get("recommended_strategy", "none"))),
                ("Validated", "Yes" if payload.get("validated") else "No"),
                ("Validation Status", str(val.get("status", "not_run"))),
                ("Equivalence Status", str(val.get("equivalence_status", "skipped"))),
                ("Evidence Level", str(val.get("validation_evidence_level", "none"))),
                ("Expected Net Savings", _fmt_s(econ.get("net_savings_s"))),
                (
                    "Break-Even Horizon",
                    (
                        f"{econ['break_even_epochs']:.1f} ep"
                        if isinstance(econ.get("break_even_epochs"), (int, float))
                        else "n/a"
                    ),
                ),
                ("Est. Cache Hit Rate", _fmt_pct(econ.get("estimated_cache_hit_rate"))),
                ("Est. Extra RAM", _fmt_bytes(econ.get("extra_memory_bytes"))),
                ("Total Optimization Cost", _fmt_s(payload.get("total_optimization_cost_s"))),
            ]
        )
    else:
        cards.extend(
            [
                ("Dataset Size", str(analysis.get("dataset_size", "n/a"))),
                ("Batch Size", str(analysis.get("batch_size", "n/a"))),
                ("Bottleneck", str(analysis.get("primary_bottleneck", "unknown"))),
                ("Data Wait Fraction", _fmt_pct(analysis.get("data_wait_fraction"))),
                ("Est. Sample Bytes", _fmt_bytes(analysis.get("estimated_sample_bytes"))),
                ("Est. Dataset Bytes", _fmt_bytes(analysis.get("estimated_dataset_bytes"))),
                ("Analysis Cost", _fmt_s(analysis.get("analysis_cost_s"))),
            ]
        )

    cards_html = "".join(
        f"<div class='card'><div class='k'>{_esc(k)}</div><div class='v'>{_esc(v)}</div></div>"
        for k, v in cards
    )

    findings_rows = (
        "".join(
            "<tr>"
            f"<td><code>{_esc(f.get('kind'))}</code></td>"
            f"<td>{_esc(f.get('severity'))}</td>"
            f"<td>{_esc(f.get('confidence'))}</td>"
            f"<td>{_esc(f.get('summary'))}</td>"
            "</tr>"
            for f in findings
        )
        or "<tr><td colspan='4' class='muted'>No pipeline findings triggered.</td></tr>"
    )

    rec_rows = (
        "".join(
            "<tr>"
            f"<td><code>{_esc(r.get('strategy'))}</code></td>"
            f"<td>{_esc(r.get('reason'))}</td>"
            f"<td>{_esc(r.get('estimated_cost_note'))}</td>"
            "</tr>"
            for r in recommendations
        )
        or "<tr><td colspan='3' class='muted'>No pipeline optimization recommendations.</td></tr>"
    )

    rejected_section = ""
    if kind == "pipeline_optimization_plan":
        rejected = payload.get("rejected_optimizations") or []
        rej_rows = (
            "".join(
                f"<tr><td><code>{_esc(r.get('strategy'))}</code></td><td>{_esc(r.get('reason'))}</td></tr>"
                for r in rejected
            )
            or "<tr><td colspan='2' class='muted'>None</td></tr>"
        )
        cache_stats = payload.get("validation_cache_stats")
        cache_html = ""
        if isinstance(cache_stats, Mapping):
            mem = cache_stats.get("memory") or {}
            hit_pct = _fmt_pct(cache_stats.get("hit_rate"))
            log_b = _fmt_bytes(mem.get("logical_payload_bytes"))
            proc_b = _fmt_bytes(mem.get("per_process_allocated_bytes"))
            agg_b = _fmt_bytes(mem.get("aggregate_estimated_memory_bytes"))
            rss_prov = _esc(mem.get("observed_process_rss_provenance"))
            rss_b = _fmt_bytes(mem.get("observed_process_rss_bytes"))
            disk_b = _fmt_bytes(cache_stats.get("disk_bytes"))
            cache_html = (
                "<h2>Validation Cache &amp; Memory Accounting</h2>"
                "<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>"
                f"<tr><td>Hits / Misses (Hit Rate)</td><td>{_esc(cache_stats.get('hits'))} / "
                f"{_esc(cache_stats.get('misses'))} ({hit_pct})</td></tr>"
                f"<tr><td>Entries / Evictions</td><td>{_esc(cache_stats.get('entries'))} / "
                f"{_esc(cache_stats.get('evictions'))}</td></tr>"
                f"<tr><td>Logical Payload Bytes</td><td>{log_b}</td></tr>"
                f"<tr><td>Per-Process Allocated Estimate</td><td>{proc_b}</td></tr>"
                f"<tr><td>Aggregate Worker-Replicated Estimate</td><td>{agg_b} "
                f"(x{_esc(mem.get('worker_replication_factor', 1))})</td></tr>"
                f"<tr><td>Observed Process RSS ({rss_prov})</td><td>{rss_b}</td></tr>"
                f"<tr><td>Disk Usage</td><td>{disk_b} "
                f"({_esc(cache_stats.get('disk_entries', 0))} entries)</td></tr>"
                "</tbody></table>"
            )
        rejected_section = (
            "<h2>Rejected Optimizations</h2>"
            "<table><thead><tr><th>Strategy</th><th>Reason</th></tr></thead>"
            f"<tbody>{rej_rows}</tbody></table>" + cache_html
        )

    lim_items = "".join(f"<li>{_esc(item)}</li>" for item in limitations) or (
        "<li class='muted'>No additional limitations recorded.</li>"
    )
    svg_chart = _render_stage_bar_svg(stage_costs)

    meta_line = (
        f"APDO {_esc(apdo_version)} | Pipeline Schema {_esc(schema_version)} "
        f"| Generated {_esc(created_at)}"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_esc(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:980px;margin:24px auto;
padding:0 16px;color:#111827;background:#f9fafb;}}
h1{{margin:0 0 6px 0;font-size:1.5rem;}}
h2{{margin:24px 0 10px 0;font-size:1.1rem;border-bottom:1px solid #e5e7eb;padding-bottom:4px;}}
.meta{{color:#6b7280;font-size:0.875rem;margin-bottom:18px;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;
margin:12px 0 20px 0;}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px;}}
.card .k{{font-size:0.75rem;color:#6b7280;text-transform:uppercase;letter-spacing:0.04em;}}
.card .v{{font-size:1.1rem;font-weight:600;margin-top:4px;}}
.panel{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px;
margin-bottom:16px;}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;
border-radius:8px;overflow:hidden;}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #e5e7eb;font-size:0.875rem;
vertical-align:top;}}
th{{background:#f3f4f6;font-weight:600;}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-size:0.82rem;}}
.muted{{color:#6b7280;}}
</style>
</head>
<body>
<h1>{_esc(title)}</h1>
<div class="meta">{meta_line}</div>
<div class="grid">{cards_html}</div>
<h2>Observed Stage Cost Breakdown</h2>
<div class="panel">{svg_chart}</div>
<h2>Pipeline Findings</h2>
<table><thead><tr><th>Finding</th><th>Severity</th><th>Confidence</th><th>Summary</th></tr></thead>
<tbody>{findings_rows}</tbody></table>
<h2>Recommendations</h2>
<table><thead><tr><th>Strategy</th><th>Reason</th><th>Cost / Caveats</th></tr></thead>
<tbody>{rec_rows}</tbody></table>
{rejected_section}
<h2>Semantic Limitations &amp; Caveats</h2>
<ul>{lim_items}</ul>
</body>
</html>
"""


def load_pipeline_report_json(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("pipeline report JSON must be an object")
    schema = raw.get("schema_version")
    if schema != PIPELINE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported pipeline schema_version {schema!r}; expected {PIPELINE_SCHEMA_VERSION!r}"
        )
    return raw


def summarize_pipeline_report_dict(payload: Mapping[str, Any]) -> str:
    kind = str(payload.get("report_kind", "pipeline_analysis"))
    lines: list[str] = []
    if kind == "pipeline_optimization_plan":
        econ = payload.get("economics") or {}
        val = payload.get("validation") or {}
        lines.append(
            f"APDO Pipeline Optimization Plan (schema {payload.get('schema_version')}, "
            f"apdo {payload.get('apdo_version')})"
        )
        lines.append(f"  Recommended strategy : {payload.get('recommended_strategy', 'none')}")
        applied_txt = ", ".join(payload.get("applied_optimizations") or ()) or "none"
        lines.append(f"  Applied optimizations: {applied_txt}")
        lines.append(
            f"  Cached stages        : {', '.join(payload.get('cached_stages') or ()) or 'none'}"
        )
        lines.append(
            f"  Validation           : {val.get('status', 'not_run')} "
            f"(validated={payload.get('validated', False)}, "
            f"evidence={val.get('validation_evidence_level', 'none')}, "
            f"equivalence={val.get('equivalence_status', 'skipped')})"
        )
        lines.append(
            f"  Economics            : {econ.get('status', 'n/a')} | "
            f"net={_fmt_s(econ.get('net_savings_s'))} | "
            f"gross={_fmt_s(econ.get('gross_processing_savings_s'))} | "
            f"overhead={_fmt_s(econ.get('total_overhead_s'))}"
        )
        lines.append(
            f"  Cache estimate       : hit_rate={_fmt_pct(econ.get('estimated_cache_hit_rate'))} | "
            f"extra_ram={_fmt_bytes(econ.get('extra_memory_bytes'))} | "
            f"disk={_fmt_bytes(econ.get('disk_usage_bytes'))}"
        )
    else:
        lines.append(
            f"APDO Pipeline Analysis (schema {payload.get('schema_version')}, "
            f"apdo {payload.get('apdo_version')})"
        )
        lines.append(
            f"  Dataset / Batch      : size={payload.get('dataset_size')} | "
            f"batch_size={payload.get('batch_size')}"
        )
        lines.append(
            f"  Primary bottleneck   : {payload.get('primary_bottleneck')} "
            f"(data_wait={_fmt_pct(payload.get('data_wait_fraction'))})"
        )
        sample_b = _fmt_bytes(payload.get("estimated_sample_bytes"))
        dataset_b = _fmt_bytes(payload.get("estimated_dataset_bytes"))
        lines.append(f"  Estimated footprint  : sample={sample_b} | dataset={dataset_b}")
        lines.append(f"  Analysis cost        : {_fmt_s(payload.get('analysis_cost_s'))}")
        findings = payload.get("findings") or []
        if findings:
            lines.append("  Findings:")
            for item in findings:
                lines.append(
                    f"    - [{item.get('severity')}] {item.get('kind')}: {item.get('summary')}"
                )
    return "\n".join(lines)
