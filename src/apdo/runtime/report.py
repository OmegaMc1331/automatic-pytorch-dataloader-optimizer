from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apdo._version import __version__
from apdo.config import BENCHMARK_PROTOCOL_VERSION, LoaderConfig
from apdo.predictive.engine import PredictionUncertainty
from apdo.resources import EnvironmentInfo
from apdo.runtime.config import RUNTIME_SCHEMA_VERSION, RuntimeConstraints
from apdo.runtime.drift import DriftEvent
from apdo.runtime.economics import AdaptationEconomicDecision, RuntimeEconomicsSummary
from apdo.runtime.monitor import EpochMetrics
from apdo.runtime.transitions import TransitionSafetyReport


@dataclass(frozen=True, slots=True)
class StateTransitionEvent:
    epoch: int
    from_state: str
    to_state: str
    reason: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class RuntimeRecommendation:
    epoch: int
    current_config: LoaderConfig
    recommended_config: LoaderConfig
    trigger: str
    applied: bool
    reason: str
    predicted_loader_speedup: float | None
    economic_decision: AdaptationEconomicDecision | None
    uncertainty: PredictionUncertainty | None
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "current_config": self.current_config.to_dict(),
            "recommended_config": self.recommended_config.to_dict(),
            "trigger": self.trigger,
            "applied": self.applied,
            "reason": self.reason,
            "predicted_loader_speedup": self.predicted_loader_speedup,
            "economic_decision": (
                self.economic_decision.to_dict() if self.economic_decision is not None else None
            ),
            "uncertainty": self.uncertainty.to_dict() if self.uncertainty is not None else None,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    epoch: int
    kind: str  # "adaptation", "rollback", "safe_fallback"
    from_config: LoaderConfig
    to_config: LoaderConfig
    trigger: str
    reason: str
    teardown_s: float
    rebuild_s: float
    recovered_from_error: str | None = None
    observed_delta_epoch_s: float | None = None
    observed_speedup: float | None = None
    outcome: str = "applied"  # "applied", "confirmed_beneficial", "rolled_back", "failed_recovered"
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "kind": self.kind,
            "from_config": self.from_config.to_dict(),
            "to_config": self.to_config.to_dict(),
            "trigger": self.trigger,
            "reason": self.reason,
            "teardown_s": self.teardown_s,
            "rebuild_s": self.rebuild_s,
            "recovered_from_error": self.recovered_from_error,
            "observed_delta_epoch_s": self.observed_delta_epoch_s,
            "observed_speedup": self.observed_speedup,
            "outcome": self.outcome,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class RuntimeReport:
    schema_version: str
    apdo_version: str
    benchmark_protocol_version: str
    requested_mode: str
    effective_mode: str
    final_state: str
    device: str
    environment: EnvironmentInfo
    constraints: RuntimeConstraints
    safety: TransitionSafetyReport
    initial_config: LoaderConfig
    final_config: LoaderConfig
    epochs: tuple[EpochMetrics, ...]
    drift_events: tuple[DriftEvent, ...]
    recommendations: tuple[RuntimeRecommendation, ...]
    transitions: tuple[TransitionRecord, ...]
    state_history: tuple[StateTransitionEvent, ...]
    economics: RuntimeEconomicsSummary
    total_samples_processed: int
    total_batches_processed: int
    total_optimizer_steps_recorded: int
    knowledge_records_written: int
    warnings: tuple[str, ...]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "apdo_version": self.apdo_version,
            "benchmark_protocol_version": self.benchmark_protocol_version,
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "final_state": self.final_state,
            "device": self.device,
            "environment": self.environment.to_dict(),
            "constraints": self.constraints.to_dict(),
            "safety": self.safety.to_dict(),
            "initial_config": self.initial_config.to_dict(),
            "final_config": self.final_config.to_dict(),
            "config_history": [
                {"epoch": e.epoch, "config": e.config.to_dict()} for e in self.epochs
            ],
            "epochs": [e.to_dict() for e in self.epochs],
            "drift_events": [d.to_dict() for d in self.drift_events],
            "recommendations": [r.to_dict() for r in self.recommendations],
            "transitions": [t.to_dict() for t in self.transitions],
            "state_history": [s.to_dict() for s in self.state_history],
            "economics": self.economics.to_dict(),
            "accounting": {
                "epochs_completed": sum(1 for e in self.epochs if e.completed_cleanly),
                "epochs_total": len(self.epochs),
                "total_samples_processed": self.total_samples_processed,
                "total_batches_processed": self.total_batches_processed,
                "total_optimizer_steps_recorded": self.total_optimizer_steps_recorded,
            },
            "knowledge_records_written": self.knowledge_records_written,
            "warnings": list(self.warnings),
            "created_at": self.created_at,
            "validation_notice": (
                "Runtime epoch measurements are observational across distinct training epochs "
                "and are not equivalent to independently paired statistical validation."
            ),
        }

    def to_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return target

    def summary(self) -> str:
        lines = [
            f"APDO Runtime Report (v{self.apdo_version}, schema {self.schema_version})",
            f"  mode: {self.effective_mode} (requested: {self.requested_mode}); "
            f"state: {self.final_state}; device: {self.device}",
            f"  initial config: {self.initial_config.describe()}",
            f"  final config:   {self.final_config.describe()}",
            f"  accounting:     {len(self.epochs)} epochs "
            f"({sum(1 for e in self.epochs if e.completed_cleanly)} complete), "
            f"{self.total_batches_processed:,} batches, "
            f"{self.total_samples_processed:,} samples, "
            f"{self.total_optimizer_steps_recorded:,} optimizer steps",
            f"  events:         {len(self.drift_events)} drift events, "
            f"{len(self.recommendations)} recommendations, "
            f"{self.economics.adaptations_performed} adaptations, "
            f"{self.economics.rollbacks_performed} rollbacks",
        ]
        mon_pct = (
            f"{self.economics.monitoring_overhead_fraction * 100:.2f}%"
            if self.economics.monitoring_overhead_fraction is not None
            else "n/a"
        )
        tot_pct = (
            f"{self.economics.total_overhead_fraction * 100:.2f}%"
            if self.economics.total_overhead_fraction is not None
            else "n/a"
        )
        lines.append(
            f"  wall & overhead: training {self.economics.total_training_wall_s:.2f} s; "
            f"monitoring {self.economics.monitoring_overhead_s:.4f} s ({mon_pct}); "
            f"total runtime overhead {self.economics.total_runtime_overhead_s:.3f} s ({tot_pct})"
        )
        if self.economics.estimated_realized_net_savings_s is not None:
            lines.append(
                f"  economics (observational): est. realized net "
                f"{self.economics.estimated_realized_net_savings_s:+.2f} s "
                f"(gross {self.economics.estimated_realized_gross_savings_s or 0.0:+.2f} s)"
            )
        if self.warnings:
            lines.append("  warnings:")
            for warning in self.warnings[:5]:
                lines.append(f"    - {warning}")
        return "\n".join(lines)

    def to_html(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_runtime_html(self.to_dict()), encoding="utf-8")
        return target


def _svg_line_chart(
    *,
    title: str,
    values: list[float],
    labels: list[str],
    unit: str,
    color: str,
    transition_indices: list[int],
    rollback_indices: list[int],
) -> str:
    w, h = 760, 210
    pad_l, pad_r, pad_t, pad_b = 58, 20, 28, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    if not values:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="chart">'
            f'<text x="20" y="40" fill="#666">No data for {html.escape(title)}</text></svg>'
        )

    vmin = min(0.0, min(values))
    vmax = max(values)
    if vmax <= vmin:
        vmax = vmin + 1.0
    n = len(values)

    def _x(idx: int) -> float:
        if n == 1:
            return pad_l + plot_w / 2.0
        return pad_l + (idx / (n - 1)) * plot_w

    def _y(val: float) -> float:
        return pad_t + plot_h * (1.0 - (val - vmin) / (vmax - vmin))

    pts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(values))
    markers: list[str] = []
    for idx in transition_indices:
        if 0 <= idx < n:
            x = _x(idx)
            markers.append(
                f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="#d97706" stroke-dasharray="4 3" stroke-width="1.5"/>'
            )
    for idx in rollback_indices:
        if 0 <= idx < n:
            x = _x(idx)
            markers.append(
                f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="#dc2626" stroke-dasharray="2 2" stroke-width="1.8"/>'
            )
    dots: list[str] = []
    for i, v in enumerate(values):
        dots.append(
            f'<circle cx="{_x(i):.1f}" cy="{_y(v):.1f}" r="3.5" fill="{color}">'
            f"<title>Epoch {html.escape(labels[i])}: {v:.3f} {html.escape(unit)}</title></circle>"
        )

    grid_lines: list[str] = []
    for step in range(4):
        frac = step / 3.0
        yv = vmin + (vmax - vmin) * (1.0 - frac)
        y = pad_t + plot_h * frac
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{yv:.2g}</text>'
        )

    x_ticks: list[str] = []
    tick_step = max(1, n // 10)
    for i in range(0, n, tick_step):
        x_ticks.append(
            f'<text x="{_x(i):.1f}" y="{h - 10}" text-anchor="middle" '
            f'font-size="11" fill="#4b5563">{html.escape(labels[i])}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{html.escape(title)}">'
        f'<text x="{pad_l}" y="18" font-size="13" font-weight="600" fill="#111827">'
        f"{html.escape(title)} ({html.escape(unit)})</text>"
        + "".join(grid_lines)
        + "".join(markers)
        + f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts}"/>'
        + "".join(dots)
        + "".join(x_ticks)
        + "</svg>"
    )


def render_runtime_html(payload: dict[str, Any]) -> str:
    esc = html.escape
    epochs = payload.get("epochs", [])
    transitions = payload.get("transitions", [])
    drift_events = payload.get("drift_events", [])
    econ = payload.get("economics", {})
    acct = payload.get("accounting", {})

    ep_labels = [str(e.get("epoch", i)) for i, e in enumerate(epochs)]
    ep_index_by_num = {e.get("epoch", i): i for i, e in enumerate(epochs)}
    adapt_idx = [
        ep_index_by_num[t["epoch"]]
        for t in transitions
        if t.get("kind") == "adaptation" and t.get("epoch") in ep_index_by_num
    ]
    rb_idx = [
        ep_index_by_num[t["epoch"]]
        for t in transitions
        if t.get("kind") in {"rollback", "safe_fallback"} and t.get("epoch") in ep_index_by_num
    ]

    throughputs = [float(e.get("sample_throughput") or 0.0) for e in epochs]
    durations = [float(e.get("epoch_wall_s") or 0.0) for e in epochs]
    dwf_pct = [float(e.get("data_wait_fraction") or 0.0) * 100.0 for e in epochs]

    chart_tp = _svg_line_chart(
        title="Training Sample Throughput",
        values=throughputs,
        labels=ep_labels,
        unit="samples/s",
        color="#2563eb",
        transition_indices=adapt_idx,
        rollback_indices=rb_idx,
    )
    chart_dur = _svg_line_chart(
        title="Epoch Wall Duration",
        values=durations,
        labels=ep_labels,
        unit="s",
        color="#059669",
        transition_indices=adapt_idx,
        rollback_indices=rb_idx,
    )
    chart_dwf = _svg_line_chart(
        title="Data-Wait Fraction",
        values=dwf_pct,
        labels=ep_labels,
        unit="%",
        color="#7c3aed",
        transition_indices=adapt_idx,
        rollback_indices=rb_idx,
    )

    def _fmt_cfg(c: dict[str, Any]) -> str:
        return (
            f"nw={c.get('num_workers')}, pin={c.get('pin_memory')}, "
            f"pf={c.get('prefetch_factor')}, pw={c.get('persistent_workers')}"
        )

    epoch_rows = []
    for e in epochs:
        bl = e.get("batch_latency", {})
        status_txt = "clean" if e.get("completed_cleanly") else str(e.get("interrupted_reason"))
        epoch_rows.append(
            "<tr>"
            f"<td>{esc(str(e.get('epoch')))}</td>"
            f"<td><code>{esc(_fmt_cfg(e.get('config', {})))}</code></td>"
            f"<td>{float(e.get('epoch_wall_s') or 0.0):.3f}</td>"
            f"<td>{float(e.get('sample_throughput') or 0.0):.1f}</td>"
            f"<td>{(float(e.get('data_wait_fraction') or 0.0) * 100.0):.1f}%</td>"
            f"<td>{(float(bl.get('p50_s') or 0.0) * 1000.0):.2f}</td>"
            f"<td>{esc(str(e.get('samples_processed')))}</td>"
            f"<td>{esc(str(e.get('optimizer_steps_recorded')))}</td>"
            f"<td>{esc(status_txt)}</td>"
            "</tr>"
        )

    trans_rows = [
        "<tr>"
        f"<td>{esc(str(t.get('epoch')))}</td>"
        f"<td>{esc(str(t.get('kind')))}</td>"
        f"<td><code>{esc(_fmt_cfg(t.get('from_config', {})))}</code></td>"
        f"<td><code>{esc(_fmt_cfg(t.get('to_config', {})))}</code></td>"
        f"<td>{esc(str(t.get('outcome')))}</td>"
        f"<td>{float(t.get('teardown_s') or 0.0) + float(t.get('rebuild_s') or 0.0):.3f}s</td>"
        f"<td>{esc(str(t.get('reason')))}</td>"
        "</tr>"
        for t in transitions
    ]

    drift_rows = [
        "<tr>"
        f"<td>{esc(str(d.get('epoch')))}</td>"
        f"<td>{esc(str(d.get('event_type')))}</td>"
        f"<td>{esc(str(d.get('metric_name')))}</td>"
        f"<td>{float(d.get('relative_change') or 0.0) * 100.0:+.1f}%</td>"
        f"<td>{esc(str(d.get('detector')))}</td>"
        f"<td>{esc(str(d.get('note')))}</td>"
        "</tr>"
        for d in drift_events
    ]

    mon_pct = econ.get("monitoring_overhead_fraction")
    mon_pct_str = f"{mon_pct * 100.0:.2f}%" if isinstance(mon_pct, (int, float)) else "n/a"
    net_s = econ.get("estimated_realized_net_savings_s")
    net_str = f"{net_s:+.2f} s" if isinstance(net_s, (int, float)) else "n/a"

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        "<title>APDO Runtime Adaptive Report</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1040px;"
        "margin:24px auto;padding:0 16px;color:#111827;background:#f9fafb;line-height:1.45}"
        "h1,h2{color:#0f172a}.cards{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:16px 0}"
        ".card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px}"
        ".label{font-size:12px;color:#6b7280;text-transform:uppercase}"
        ".val{font-size:20px;font-weight:700}"
        ".chart-wrap{background:#fff;border:1px solid #e5e7eb;"
        "border-radius:8px;padding:12px;margin:14px 0}"
        "svg.chart{width:100%;height:auto;display:block}"
        "table{width:100%;border-collapse:collapse;background:#fff;"
        "border:1px solid #e5e7eb;margin:12px 0;font-size:13px}"
        "th,td{padding:8px 10px;border-bottom:1px solid #e5e7eb;text-align:left}"
        "th{background:#f3f4f6;font-weight:600}.notice{background:#eff6ff;"
        "border-left:4px solid #2563eb;padding:10px 14px;border-radius:4px;"
        "font-size:13px;margin:12px 0}.legend{font-size:12px;color:#4b5563;margin:6px 0}"
        "</style></head><body>"
        f"<h1>APDO Runtime Adaptive Report "
        f"(v{esc(str(payload.get('apdo_version', __version__)))})</h1>"
        f'<div class="notice">{esc(str(payload.get("validation_notice", "")))}</div>'
        '<div class="cards">'
        f'<div class="card"><div class="label">Mode / State</div>'
        f'<div class="val">{esc(str(payload.get("effective_mode")))} / '
        f"{esc(str(payload.get('final_state')))}</div></div>"
        f'<div class="card"><div class="label">Total Wall Time</div>'
        f'<div class="val">{float(econ.get("total_training_wall_s") or 0.0):.2f} s</div></div>'
        f'<div class="card"><div class="label">Monitoring Overhead</div>'
        f'<div class="val">{mon_pct_str}</div></div>'
        f'<div class="card"><div class="label">Adaptations / Rollbacks</div>'
        f'<div class="val">{esc(str(econ.get("adaptations_performed", 0)))} / '
        f"{esc(str(econ.get('rollbacks_performed', 0)))}</div></div>"
        f'<div class="card"><div class="label">Samples / Steps</div>'
        f'<div class="val">{int(acct.get("total_samples_processed", 0)):,} / '
        f"{int(acct.get('total_optimizer_steps_recorded', 0)):,}</div></div>"
        f'<div class="card"><div class="label">Est. Realized Net</div>'
        f'<div class="val">{esc(net_str)}</div></div>'
        "</div>"
        '<div class="legend">Dashed orange lines: configuration adaptations. '
        "Dotted red lines: rollbacks / safe fallbacks.</div>"
        f'<div class="chart-wrap">{chart_tp}</div>'
        f'<div class="chart-wrap">{chart_dur}</div>'
        f'<div class="chart-wrap">{chart_dwf}</div>'
        "<h2>Configuration Transitions</h2>"
        "<table><thead><tr><th>Epoch</th><th>Kind</th><th>From</th><th>To</th>"
        "<th>Outcome</th><th>Cost</th><th>Reason</th></tr></thead><tbody>"
        + ("".join(trans_rows) or '<tr><td colspan="7">No configuration transitions.</td></tr>')
        + "</tbody></table>"
        "<h2>Detected Workload Drift Events</h2>"
        "<table><thead><tr><th>Epoch</th><th>Event</th><th>Metric</th><th>Shift</th>"
        "<th>Detector</th><th>Note</th></tr></thead><tbody>"
        + ("".join(drift_rows) or '<tr><td colspan="6">No drift events detected.</td></tr>')
        + "</tbody></table>"
        "<h2>Per-Epoch Timeline</h2>"
        "<table><thead><tr><th>Epoch</th><th>Config</th><th>Wall (s)</th>"
        "<th>Throughput (s/s)</th><th>Data Wait</th><th>P50 Batch (ms)</th>"
        "<th>Samples</th><th>Steps</th><th>Status</th></tr></thead><tbody>"
        + ("".join(epoch_rows) or '<tr><td colspan="9">No epochs recorded.</td></tr>')
        + "</tbody></table>"
        "</body></html>\n"
    )


def load_runtime_report_json(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != RUNTIME_SCHEMA_VERSION:
        actual = raw.get("schema_version") if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"unsupported runtime report schema: {actual}")
    return raw


def summarize_runtime_report_dict(payload: dict[str, Any]) -> str:
    econ = payload.get("economics", {})
    acct = payload.get("accounting", {})
    init_c = payload.get("initial_config", {})
    fin_c = payload.get("final_config", {})
    return "\n".join(
        [
            f"APDO Runtime Report (v{payload.get('apdo_version', '?')}, "
            f"schema {payload.get('schema_version', '?')})",
            f"  mode: {payload.get('effective_mode')} "
            f"(requested: {payload.get('requested_mode')}); state: {payload.get('final_state')}",
            f"  initial config: nw={init_c.get('num_workers')}, pin={init_c.get('pin_memory')}, "
            f"pf={init_c.get('prefetch_factor')}, pw={init_c.get('persistent_workers')}",
            f"  final config:   nw={fin_c.get('num_workers')}, pin={fin_c.get('pin_memory')}, "
            f"pf={fin_c.get('prefetch_factor')}, pw={fin_c.get('persistent_workers')}",
            f"  accounting:     {acct.get('epochs_total', 0)} epochs "
            f"({acct.get('epochs_completed', 0)} complete), "
            f"{acct.get('total_samples_processed', 0):,} samples, "
            f"{acct.get('total_optimizer_steps_recorded', 0):,} optimizer steps",
            f"  events:         {len(payload.get('drift_events', []))} drift events, "
            f"{econ.get('adaptations_performed', 0)} adaptations, "
            f"{econ.get('rollbacks_performed', 0)} rollbacks",
            f"  wall & overhead: training {float(econ.get('total_training_wall_s') or 0.0):.2f} s; "
            f"monitoring {float(econ.get('monitoring_overhead_s') or 0.0):.4f} s",
        ]
    )


__all__ = [
    "BENCHMARK_PROTOCOL_VERSION",
    "RUNTIME_SCHEMA_VERSION",
    "RuntimeRecommendation",
    "RuntimeReport",
    "StateTransitionEvent",
    "TransitionRecord",
    "load_runtime_report_json",
    "render_runtime_html",
    "summarize_runtime_report_dict",
]
