"""Zero-dependency, print-to-PDF-ready HTML/CSS PDR/CDR proof package generator (Phase 4).

Implements docs/SPEC.md §10 with strict Review-2 decision-boundary integrity:
- 100% self-contained single HTML5 file with embedded CSS (`@media print`, `@page`)
  and zero external CDN `<script>` or `<link>` dependencies.
- Validates EVERY caller-supplied precomputed result (`cascade_result`, `mc_result`,
  `tornado_result`, `rail_rollup`, `cosite_result`, `coherence_result`) against a
  canonical `EvaluationIdentity` (covering chain parameters, tolerances, RBW/SNR,
  grid, temperature corners, conservatism, and referenced `.s2p`/CSV file digests).
- Uses the unified `corede.engine.compliance.evaluate_compliance` evaluator so condition
  mismatches, out-of-coverage extrapolation, partial coverage, and unevaluated
  requirements are surfaced consistently across engine, UI, and report.
- Reports parameter-level provenance (separating measured S-params from unmeasured
  ratings and flagging bundled synthetic demo data) and explicit Monte Carlo yield
  provenance (uncertainty regime, sample count, corners, dependence assumption,
  checked criteria, and 95% empirical failure-rate upper bound).
- Zero NiceGUI imports.
"""

from __future__ import annotations

from collections.abc import Sequence
import datetime
import html
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from corede.engine.budget import SupplyRailRollup, SystemBudget, compute_budget, compute_supply_rail_rollup, resolve_adc_fullscale
from corede.engine.cascade import ADCInterfaceResult, CascadeResult, LPIAuditResult, evaluate_cascade
from corede.engine.coherence import CoherenceResult
from corede.engine.compare import EVBDiffResult
from corede.engine.compliance import (
    SUPPORTED_COMPLIANCE_METRICS,
    ComplianceResult,
    ComplianceRow,
    ComplianceStatus,
    _compute_mc_yield,
    evaluate_compliance,
    resolve_mc_spec_limits,
    validate_spec_limits,
)
from corede.engine.evaluation import SharedEvaluationRecord
from corede.engine.cosite import CoSiteResult
from corede.engine.identity import (
    EvaluationIdentity,
    build_evaluation_identity,
    canonical_digest,
    resolve_eval_temp_corners,
)
from corede.engine.models import AuditWarning, Chain, ChannelArray, ConservatismConfig, Fidelity, RequirementSpec
from corede.engine.montecarlo import MonteCarloResult, TornadoResult, run_monte_carlo, run_oat_tornado
from corede.engine.spurs import SpurPlanResult
from corede.render.diagram import render_chain_svg
from corede.render.plots import evaluate_reference_adc, extract_level_ladder_traces
from corede.render.system_diagram import render_multichannel_system_svg, render_system_svg
from corede.render.tables import (
    build_stage_table,
    format_stage_table_html,
    format_supply_rail_table_html,
)

_REPORT_CSS = """
@page { size: letter landscape; margin: 10mm; }
@media print {
  body { background: #fff !important; color: #0f172a !important; font-size: 8.5pt; padding: 0 !important; }
  .section { box-shadow: none !important; border: 1px solid #cbd5e1 !important; page-break-inside: auto; break-inside: auto; }
  .kpi-grid, .callout, .callout-info, .svg-wrap, .report-figure, tr { break-inside: avoid; page-break-inside: avoid; }
  h2, .figure-caption { break-after: avoid; page-break-after: avoid; }
  thead { display: table-header-group; }
  table { font-size: 7.5pt !important; }
  table.corede-stage-table { font-size: 6.8pt !important; table-layout: fixed; }
  table.corede-stage-table th, table.corede-stage-table td { padding: 3px 4px !important; overflow-wrap: anywhere; }
  .no-print { display: none !important; }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #f8fafc; color: #0f172a; margin: 0; padding: 20px; line-height: 1.45;
}
.container { max-width: 1380px; margin: 0 auto; }
svg, .svg-wrap svg { max-width: 100%; height: auto; display: block; }
.header-banner {
  background: #0f172a; color: #f8fafc; padding: 18px 24px; border-radius: 8px;
  margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center;
}
.header-banner h1 { margin: 0; font-size: 20px; letter-spacing: -0.01em; }
.header-meta { font-size: 12px; color: #cbd5e1; text-align: right; }
.section {
  background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;
  padding: 16px 20px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
}
.section h2 {
  margin: 0 0 10px 0; font-size: 15px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px;
}
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 10px; }
.kpi-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px 12px; }
.kpi-label { font-size: 11px; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-val { font-size: 18px; font-weight: 700; color: #0f172a; margin-top: 2px; }
table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }
th, td { border: 1px solid #cbd5e1; padding: 5px 8px; text-align: left; overflow-wrap: anywhere; }
th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
tr.row-total td { font-weight: 700; background: #f1f5f9; }
tr.row-removed_stage td { color: #64748b; background: #f8fafc; font-style: italic; }
tr.row-overcurrent td { background: #fef2f2; color: #991b1b; font-weight: 600; }
.badge {
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700;
}
.badge-pass { background: #dcfce7; color: #166534; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.badge-info { background: #dbeafe; color: #1e40af; }
.badge-warning { background: #fef3c7; color: #92400e; }
.badge-critical { background: #fee2e2; color: #991b1b; }
.badge-neutral { background: #e2e8f0; color: #334155; }
.callout {
  background: #fffbeb; border: 1px solid #f59e0b; border-radius: 6px; padding: 8px 12px;
  font-size: 12px; color: #78350f; margin: 8px 0;
}
.callout-info {
  background: #eff6ff; border: 1px solid #60a5fa; border-radius: 6px; padding: 8px 12px;
  font-size: 12px; color: #1e3a8a; margin: 8px 0;
}
.svg-wrap { overflow-x: auto; padding: 6px 0; }
.report-figure { margin: 8px 0 12px 0; padding: 0; break-inside: avoid; page-break-inside: avoid; }
.figure-caption { font-size: 12px; font-weight: 600; color: #1e293b; margin: 0 0 4px 0; }
"""


def _inline_tornado_svg(tornado: TornadoResult, *, top_n: int = 10) -> str:
    """Render pure-Python inline SVG bars for the OAT Tornado Risk Register."""
    entries = list(tornado.entries[:top_n])
    if not entries:
        return "<p><em>No uncertain parameter tolerances populated for Tornado ranking.</em></p>"
    width = 860
    row_h = 26
    pad_l = 230
    pad_r = 90
    pad_t = 24
    height = pad_t + row_h * len(entries) + 18
    max_swing = max((e.swing_abs for e in entries), default=1.0) or 1.0
    bar_max_w = width - pad_l - pad_r
    fid_fill = {
        Fidelity.ESTIMATED: "#dc2626",
        Fidelity.DATASHEET: "#d97706",
        Fidelity.SPARAM: "#2563eb",
        Fidelity.EVB_MEASURED: "#16a34a",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="max-width:100%;height:auto;">',
        f'<text x="{pad_l}" y="15" font-size="11" font-weight="700" fill="#334155">'
        f'OAT {html.escape(tornado.target_metric)} Swing ({html.escape(tornado.unit)})</text>',
    ]
    for i, e in enumerate(entries):
        y = pad_t + i * row_h
        bw = max(3.0, (e.swing_abs / max_swing) * bar_max_w)
        col = fid_fill.get(e.fidelity, "#2563eb")
        lbl = html.escape(f"{e.stage_id}.{e.parameter}")
        lines.append(
            f'<text x="{pad_l - 8}" y="{y + 15}" font-size="11" text-anchor="end" fill="#0f172a">{lbl}</text>'
        )
        lines.append(
            f'<rect x="{pad_l}" y="{y + 3}" width="{bw:.1f}" height="{row_h - 8}" rx="3" fill="{col}" opacity="0.88"/>'
        )
        lines.append(
            f'<text x="{pad_l + bw + 6:.1f}" y="{y + 15}" font-size="10" fill="#334155">'
            f'{e.swing_abs:.2f} ({html.escape(e.fidelity.value)})</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _inline_level_ladder_svg(
    chain: Chain,
    casc: CascadeResult,
    *,
    freq_idx: int,
    max_blocker_dbm: float,
    adc_interface: ADCInterfaceResult | None = None,
    corner_temp_c: float | None = None,
) -> str:
    """Render a full-featured static pure-Python SVG RF Level Ladder sharing live ladder data."""
    n = len(chain.stages)
    if n == 0:
        return ""
    tr = extract_level_ladder_traces(
        chain, casc, freq_idx=freq_idx, max_blocker_dbm=max_blocker_dbm, corner_temp_c=corner_temp_c,
    )
    if bool(tr["oscillation_hazard"]):
        return "<p><em>Level ladder suppressed: oscillation hazard at reference frequency.</em></p>"

    labels: list[str] = tr["x_labels"]  # type: ignore[assignment]
    sig_pts = [float(v) for v in tr["signal_mds_dbm"]]  # type: ignore[arg-type]
    blk_pts = [float(v) for v in tr["blocker_env_dbm"]]  # type: ignore[arg-type]
    noi_rbw = [float(v) for v in tr["noise_rbw_dbm"]]  # type: ignore[arg-type]
    noi_rtbw = [float(v) for v in tr["noise_rtbw_dbm"]]  # type: ignore[arg-type]
    noi_elint = [float(v) for v in tr["noise_elint_dbm"]] if tr["noise_elint_dbm"] is not None else None  # type: ignore[arg-type]
    mds_elint = [float(v) for v in tr["signal_mds_elint_dbm"]] if tr["signal_mds_elint_dbm"] is not None else None  # type: ignore[arg-type]
    ip1_pts: list[float | None] = tr["ip1db_del_dbm"]  # type: ignore[assignment]
    iip3_pts: list[float | None] = tr["iip3_del_dbm"]  # type: ignore[assignment]

    if any(not math.isfinite(v) for v in sig_pts) or any(not math.isfinite(v) for v in blk_pts):
        return "<p><em>Level ladder suppressed: non-finite cascade result at reference frequency.</em></p>"

    all_y: list[float] = [*sig_pts, *blk_pts, *noi_rbw, *noi_rtbw]
    if noi_elint:
        all_y.extend(v for v in noi_elint if math.isfinite(v))
    if mds_elint:
        all_y.extend(v for v in mds_elint if math.isfinite(v))
    all_y.extend(v for v in ip1_pts if v is not None and math.isfinite(v))
    all_y.extend(v for v in iip3_pts if v is not None and math.isfinite(v))

    adc_p_fs: float | None = None
    adc_nsd_rbw: float | None = None
    adc_nsd_rtbw: float | None = None
    adc_comp_eq: float | None = None
    if chain.adc is not None and (chain.adc.v_fs_pp_v is not None or chain.adc.p_fs_dbm is not None):
        adc_p_fs, _, adc_nsd_hz, _ = resolve_adc_fullscale(chain.adc)
        adc_nsd_rbw = adc_nsd_hz + 10.0 * math.log10(chain.rbw_hz)
        adc_nsd_rtbw = adc_nsd_hz + 10.0 * math.log10(chain.rtbw_hz)
        all_y.extend([adc_p_fs, adc_nsd_rbw, adc_nsd_rtbw])
        if adc_interface is not None and math.isfinite(adc_interface.clipping_margin_hard_db):
            adc_comp_eq = adc_p_fs - float(adc_interface.clipping_margin_hard_db)
            all_y.append(adc_comp_eq)

    y_min = math.floor((min(all_y) - 8.0) / 20.0) * 20.0
    y_max = math.ceil((max(all_y) + 8.0) / 20.0) * 20.0
    if y_max <= y_min:
        y_min, y_max = -160.0, 40.0

    rotated_x = len(labels) >= 8
    width = 980
    height = 320 if rotated_x else 290
    pad_l, pad_r, pad_t, pad_b = 64, 54, 42, (74 if rotated_x else 48)
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def _xy(idx: int, dbm: float) -> tuple[float, float]:
        x = pad_l + (idx / max(len(labels) - 1, 1)) * plot_w
        y = pad_t + (y_max - dbm) / max(y_max - y_min, 1.0) * plot_h
        return x, y

    def _poly(vals: list[float]) -> str:
        return " ".join(f"{_xy(i, v)[0]:.1f},{_xy(i, v)[1]:.1f}" for i, v in enumerate(vals) if math.isfinite(v))

    freq_mhz = float(casc.freqs_rf_hz[freq_idx]) / 1e6
    corner_txt = ""
    if tr["multi_corner"] and isinstance(tr["noise_corner_c"], float) and isinstance(tr["blocker_corner_c"], float):
        corner_txt = f" | Noise@{tr['noise_corner_c']:+.0f}C, Blk@{tr['blocker_corner_c']:+.0f}C"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="max-width:100%;height:auto;">',
        f'<text x="{pad_l}" y="15" font-size="11" font-weight="700" fill="#0f172a">'
        f'RF Level Ladder @ {freq_mhz:.2f} MHz (Blk={max_blocker_dbm:.0f} dBm, RBW={chain.rbw_hz/1e3:.1f} kHz{html.escape(corner_txt)})</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Y-axis gridlines & numeric dBm ticks
    y_step = 20.0 if (y_max - y_min) <= 180.0 else 40.0
    tick_val = y_min
    while tick_val <= y_max + 1e-6:
        _, yt = _xy(0, tick_val)
        lines.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{pad_l + plot_w}" y2="{yt:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{yt + 3.5:.1f}" font-size="9.5" text-anchor="end" fill="#475569">{tick_val:+.0f}</text>')
        tick_val += y_step
    lines.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" font-size="10" fill="#334155" font-weight="600" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})" text-anchor="middle">Level (dBm)</text>'
    )

    # ADC nominal & composite die-pin reference brackets scoped strictly to the ADC / Load plane
    x_load, _ = _xy(len(labels) - 1, 0.0)
    bracket_half = min(38.0, plot_w / max(len(labels) * 1.8, 3.0))
    bx1 = max(float(pad_l), x_load - bracket_half)
    bx2 = min(float(pad_l + plot_w + 18), x_load + 16.0)
    if adc_p_fs is not None:
        lines.append(
            f'<rect x="{bx1:.1f}" y="{pad_t}" width="{bx2 - bx1:.1f}" height="{plot_h}" '
            f'fill="rgba(124, 58, 237, 0.05)" stroke="rgba(124, 58, 237, 0.25)" stroke-dasharray="3,3"/>'
        )
        _, y_fs = _xy(len(labels) - 1, adc_p_fs)
        lines.append(
            f'<line x1="{bx1:.1f}" y1="{y_fs:.1f}" x2="{bx2:.1f}" y2="{y_fs:.1f}" '
            f'stroke="#991b1b" stroke-width="1.8" stroke-dasharray="6,3"/>'
        )
        if adc_interface is not None and math.isfinite(adc_interface.clipping_margin_hard_db):
            fs_lbl = f"ADC P_FS Nom ({adc_p_fs:+.1f} dBm) | Die-Pin Mgn {adc_interface.clipping_margin_hard_db:+.1f} dB"
        else:
            fs_lbl = f"ADC P_FS Nom ({adc_p_fs:+.1f} dBm; composite uneval)"
        lines.append(
            f'<text x="{bx2 - 2:.1f}" y="{y_fs - 4:.1f}" font-size="8.8" font-weight="600" text-anchor="end" fill="#991b1b">'
            f'{html.escape(fs_lbl)}</text>'
        )
    if adc_comp_eq is not None:
        _, y_cmp = _xy(len(labels) - 1, adc_comp_eq)
        mgn_col = "#dc2626" if (adc_interface and adc_interface.clipping_margin_hard_db < 0.0) else "#7c3aed"
        lines.append(
            f'<polygon points="{x_load:.1f},{y_cmp - 5.5:.1f} {x_load + 5:.1f},{y_cmp:.1f} '
            f'{x_load:.1f},{y_cmp + 5.5:.1f} {x_load - 5:.1f},{y_cmp:.1f}" fill="{mgn_col}" stroke="#ffffff" stroke-width="0.8"/>'
        )
    if adc_nsd_rtbw is not None:
        _, y_rtbw = _xy(len(labels) - 1, adc_nsd_rtbw)
        lines.append(
            f'<line x1="{bx1:.1f}" y1="{y_rtbw:.1f}" x2="{bx2:.1f}" y2="{y_rtbw:.1f}" '
            f'stroke="#0369a1" stroke-width="1.3" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{bx2 - 2:.1f}" y="{y_rtbw - 4:.1f}" font-size="8.6" text-anchor="end" fill="#0369a1">'
            f'ADC NSD@RTBW ({adc_nsd_rtbw:.1f} dBm)</text>'
        )
    if adc_nsd_rbw is not None:
        _, y_nsd = _xy(len(labels) - 1, adc_nsd_rbw)
        lines.append(
            f'<line x1="{bx1:.1f}" y1="{y_nsd:.1f}" x2="{bx2:.1f}" y2="{y_nsd:.1f}" '
            f'stroke="#1e40af" stroke-width="1.3" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{bx2 - 2:.1f}" y="{y_nsd + 10:.1f}" font-size="8.6" text-anchor="end" fill="#1e40af">'
            f'ADC NSD@RBW ({adc_nsd_rbw:.1f} dBm)</text>'
        )

    # Main envelopes
    lines.append(f'<polyline fill="none" stroke="#0284c7" stroke-width="1.6" stroke-dasharray="3,3" points="{_poly(noi_rtbw)}"/>')
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,3" points="{_poly(noi_rbw)}"/>')
    if noi_elint is not None:
        lines.append(f'<polyline fill="none" stroke="#0d9488" stroke-width="1.8" stroke-dasharray="6,2,2,2" points="{_poly(noi_elint)}"/>')
    if mds_elint is not None:
        lines.append(f'<polyline fill="none" stroke="#15803d" stroke-width="2.0" stroke-dasharray="2,2" points="{_poly(mds_elint)}"/>')
    lines.append(f'<polyline fill="none" stroke="#16a34a" stroke-width="2.4" points="{_poly(sig_pts)}"/>')
    lines.append(f'<polyline fill="none" stroke="#ea580c" stroke-width="2.6" points="{_poly(blk_pts)}"/>')

    # Compact legend strip above plot box
    legend_items = [
        ("#ea580c", "Max Blocker"),
        ("#16a34a", "MDS RBW"),
        ("#2563eb", "Noise RBW"),
        ("#0284c7", "Noise RTBW"),
        ("#dc2626", "Stage IP1dB"),
        ("#7e22ce", "Stage IIP3"),
    ]
    if mds_elint is not None:
        legend_items.insert(2, ("#0d9488", "ELINT B_det/MDS"))
    lx = pad_l
    for col, lbl in legend_items:
        lines.append(f'<rect x="{lx}" y="22" width="9" height="9" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 13}" y="30" font-size="9.5" fill="#334155">{html.escape(lbl)}</text>')
        lx += 20 + len(lbl) * 6

    # Per-stage dots, IP1dB triangles, IIP3 diamonds & X labels
    for i, lbl in enumerate(labels):
        x, ys = _xy(i, sig_pts[i])
        _, yb = _xy(i, blk_pts[i])
        lines.append(f'<circle cx="{x:.1f}" cy="{ys:.1f}" r="3.2" fill="#16a34a"/>')
        lines.append(f'<circle cx="{x:.1f}" cy="{yb:.1f}" r="3.2" fill="#ea580c"/>')
        if ip1_pts[i] is not None and math.isfinite(ip1_pts[i]):  # type: ignore[arg-type]
            _, yp1 = _xy(i, float(ip1_pts[i]))  # type: ignore[arg-type]
            lines.append(f'<polygon points="{x:.1f},{yp1 + 4.5:.1f} {x - 4.2:.1f},{yp1 - 3.5:.1f} {x + 4.2:.1f},{yp1 - 3.5:.1f}" fill="#dc2626"/>')
        if iip3_pts[i] is not None and math.isfinite(iip3_pts[i]):  # type: ignore[arg-type]
            _, yi3 = _xy(i, float(iip3_pts[i]))  # type: ignore[arg-type]
            lines.append(f'<polygon points="{x:.1f},{yi3 - 4.5:.1f} {x + 4.2:.1f},{yi3:.1f} {x:.1f},{yi3 + 4.5:.1f} {x - 4.2:.1f},{yi3:.1f}" fill="#7e22ce"/>')
        if rotated_x:
            lines.append(
                f'<text x="{x:.1f}" y="{pad_t + plot_h + 14:.1f}" font-size="9" text-anchor="end" '
                f'fill="#334155" transform="rotate(-32 {x:.1f} {pad_t + plot_h + 14:.1f})">{html.escape(lbl)}</text>'
            )
        else:
            lines.append(
                f'<text x="{x:.1f}" y="{pad_t + plot_h + 18:.1f}" font-size="9.5" text-anchor="middle" fill="#334155">{html.escape(lbl)}</text>'
            )
    lines.append("</svg>")
    return "\n".join(lines)


def resolve_report_spec_limits(
    spec: RequirementSpec | None,
    spec_limits: dict[str, float] | None = None,
) -> dict[str, float]:
    """Resolve and strictly validate effective report/MC compliance limits."""
    validate_spec_limits(spec_limits)
    return resolve_mc_spec_limits(spec, spec_limits)


def _check_identity_match(
    label: str,
    actual: EvaluationIdentity | None,
    expected: EvaluationIdentity,
    *,
    require_freqs: bool = True,
    require_temps: bool = True,
    require_conservatism: bool = True,
    require_blocker: bool = False,
    require_elint: bool = False,
) -> None:
    """Strictly validate that a precomputed result's EvaluationIdentity matches the report context."""
    if actual is None:
        raise ValueError(f"Precomputed {label} is missing an EvaluationIdentity; cannot verify consistency.")
    if actual.chain_digest != expected.chain_digest:
        raise ValueError(
            f"Precomputed {label} is stale: chain/tolerances/artifact digest mismatch "
            f"(actual={actual.chain_digest[:12]} vs expected={expected.chain_digest[:12]})."
        )
    if require_freqs and actual.freqs_digest != expected.freqs_digest:
        raise ValueError(
            f"Precomputed {label} is stale: frequency grid mismatch "
            f"(actual={actual.freqs_digest[:12]} vs expected={expected.freqs_digest[:12]})."
        )
    if require_temps and actual.temp_corners_c != expected.temp_corners_c:
        raise ValueError(
            f"Precomputed {label} is stale: temperature corner mismatch "
            f"(actual={actual.temp_corners_c} vs expected={expected.temp_corners_c})."
        )
    if require_conservatism and (
        actual.conservatism_digest != expected.conservatism_digest
        or actual.linearity_mode != expected.linearity_mode
    ):
        raise ValueError(
            f"Precomputed {label} is stale: conservatism/linearity mismatch "
            f"(actual={actual.conservatism_preset}/{actual.linearity_mode} vs "
            f"expected={expected.conservatism_preset}/{expected.linearity_mode})."
        )
    if require_blocker and expected.p_avail_s_dbm is not None:
        if actual.p_avail_s_dbm is None or not math.isclose(
            float(actual.p_avail_s_dbm), float(expected.p_avail_s_dbm), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"Precomputed {label} is stale: blocker power mismatch "
                f"(actual={actual.p_avail_s_dbm} dBm vs expected={expected.p_avail_s_dbm} dBm)."
            )
    if require_elint:
        exp_pw = expected.extra.get("pulse_width_s")
        act_pw = actual.extra.get("pulse_width_s")
        if exp_pw is not None:
            if (
                act_pw is None
                or not math.isclose(float(act_pw), float(exp_pw), rel_tol=1e-9, abs_tol=1e-15)
                or not math.isclose(float(actual.extra.get("pd", 0.9)), float(expected.extra.get("pd", 0.9)), rel_tol=1e-9)
                or not math.isclose(float(actual.extra.get("pfa", 1e-6)), float(expected.extra.get("pfa", 1e-6)), rel_tol=1e-9)
                or int(actual.extra.get("n_pulses", 1)) != int(expected.extra.get("n_pulses", 1))
            ):
                raise ValueError(
                    f"Precomputed {label} is stale: Pulsed-ELINT parameters mismatch "
                    f"(actual={actual.extra} vs expected={expected.extra})."
                )


def _status_badge_html(status: ComplianceStatus) -> str:
    if status == ComplianceStatus.PASS:
        return '<span class="badge badge-pass">PASS</span>'
    if status == ComplianceStatus.FAIL:
        return '<span class="badge badge-fail">FAIL</span>'
    if status == ComplianceStatus.PROVISIONAL_EXTRAPOLATED:
        return '<span class="badge badge-warning">PROVISIONAL (EXTRAPOLATED)</span>'
    if status == ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE:
        return '<span class="badge badge-warning">PROVISIONAL (PARTIAL COVERAGE)</span>'
    if status == ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH:
        return '<span class="badge badge-critical">UNEVALUATED (COND MISMATCH)</span>'
    if status == ComplianceStatus.UNEVALUATED:
        return '<span class="badge badge-neutral">UNEVALUATED</span>'
    if status == ComplianceStatus.NOT_APPLICABLE:
        return '<span class="badge badge-neutral">N/A</span>'
    return '<span class="badge badge-critical">INVALID</span>'


def _regime_badge_html(regime: str) -> str:
    if regime == "nominal_only":
        return '<span class="badge badge-warning">NOMINAL-ONLY (NO VARIATION)</span>'
    if regime == "assumed_fidelity_defaults":
        return '<span class="badge badge-info">ASSUMED FIDELITY DEFAULTS</span>'
    if regime == "mixed_explicit_and_assumed":
        return '<span class="badge badge-info">MIXED EXPLICIT + ASSUMED DEFAULTS</span>'
    return '<span class="badge badge-pass">EXPLICIT TOLERANCES ONLY</span>'


def report_scenario_id(
    evaluation_fingerprint: str,
    *,
    ref_freq_hz: float,
    corner_temp_c: float | None,
    spec: RequirementSpec | None,
    spec_limits: dict[str, float] | None = None,
    context: dict[str, Any] | None = None,
) -> str:
    """Identify the actual conditions and requirements represented in a proof."""
    return canonical_digest({
        "evaluation": evaluation_fingerprint,
        "reference_frequency": ref_freq_hz,
        "ladder_corner": corner_temp_c,
        "requirement": spec,
        "spec_limits": spec_limits or {},
        "context": context or {},
    })[:12]


def generate_pdr_cdr_report(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    title: str | None = None,
    spec: RequirementSpec | None = None,
    spec_limits: dict[str, float] | None = None,
    conservatism: ConservatismConfig | None = None,
    temp_c: float | None = None,
    temp_corners_c: Sequence[float] | None = None,
    linearity_mode: Literal["coherent", "incoherent"] | None = None,
    p_avail_s_dbm: float | None = None,
    cascade_result: CascadeResult | None = None,
    budget_result: SystemBudget | None = None,
    mc_result: MonteCarloResult | None = None,
    tornado_result: TornadoResult | None = None,
    rail_rollup: SupplyRailRollup | None = None,
    evb_diff: EVBDiffResult | None = None,
    spur_result: SpurPlanResult | None = None,
    lpi_result: LPIAuditResult | None = None,
    cosite_result: CoSiteResult | None = None,
    coherence_result: CoherenceResult | None = None,
    channel_array: ChannelArray | None = None,
    adc_interface: ADCInterfaceResult | None = None,
    ladder_corner_c: float | None = None,
    adc_unavailable_reason: str | None = None,
    scenario_context: dict[str, Any] | None = None,
    allow_alternate_phase3_scenarios: bool = False,
    enforce_spec_conditions: bool = False,
    max_blocker_dbm: float = -30.0,
    ref_freq_idx: int | None = None,
    output_path: Path | str | None = None,
    shared_record: SharedEvaluationRecord | None = None,
    enabled_targets: Sequence[str] | set[str] | None = None,
    compliance_result: ComplianceResult | None = None,
) -> str:
    """Generate a 100% self-contained, offline print-to-PDF HTML5 PDR/CDR proof package."""
    freqs = np.asarray(freqs_hz, dtype=float)
    validated_overrides = validate_spec_limits(spec_limits)
    eff_mc_limits = resolve_mc_spec_limits(spec, validated_overrides)

    # Resolve canonical report EvaluationContext (single owner for temp corners, blocker & ELINT)
    cfg_base = conservatism or ConservatismConfig.nominal()
    eff_lin = (
        linearity_mode
        or (
            shared_record.effective_conditions.get("linearity_mode")
            if shared_record is not None
            else None
        )
        or cfg_base.linearity_mode
    )
    cfg = cfg_base.model_copy(update={"linearity_mode": eff_lin})
    if temp_corners_c is not None and len(temp_corners_c) > 0:
        eff_temps = tuple(float(t) for t in temp_corners_c)
    elif shared_record is not None and shared_record.effective_conditions.get("temp_corners_cascade_c"):
        eff_temps = tuple(float(t) for t in shared_record.effective_conditions["temp_corners_cascade_c"])
    else:
        eff_temps = resolve_eval_temp_corners(temp_c=temp_c, conservatism=cfg)
    if p_avail_s_dbm is not None:
        eff_p_avail = float(p_avail_s_dbm)
    elif shared_record is not None and shared_record.effective_conditions.get("p_avail_s_dbm") is not None:
        eff_p_avail = float(shared_record.effective_conditions["p_avail_s_dbm"])
    else:
        eff_p_avail = float(max_blocker_dbm)
    elint_pw = spec.pulse_width_s if (spec is not None and spec.is_pulsed_elint) else None
    elint_pd = (spec.pd or 0.9) if spec is not None else 0.9
    elint_pfa = (spec.pfa or 1e-6) if spec is not None else 1e-6
    elint_np = (spec.n_pulses or 1) if spec is not None else 1
    expected_id = build_evaluation_identity(
        kind="cascade",
        chain=chain,
        freqs_hz=freqs,
        temp_c=temp_c,
        temp_corners=eff_temps,
        linearity_mode=cfg.linearity_mode,
        conservatism=cfg,
        p_avail_s_dbm=eff_p_avail,
        extra={
            "pulse_width_s": elint_pw,
            "pd": float(elint_pd),
            "pfa": float(elint_pfa),
            "n_pulses": int(elint_np),
        },
    )

    if shared_record is not None:
        if "cascade" in shared_record.sub_identities:
            _check_identity_match(
                "shared_record.cascade",
                shared_record.sub_identities["cascade"],
                expected_id,
                require_blocker=True,
                require_elint=(elint_pw is not None),
            )
        if cascade_result is not None and "cascade" in shared_record.sub_identities:
            if cascade_result.eval_identity is None or (
                cascade_result.eval_identity.full_fingerprint
                != shared_record.sub_identities["cascade"].full_fingerprint
            ):
                raise ValueError("Precomputed cascade_result does not match shared_record identity.")

    if cascade_result is not None:
        _check_identity_match(
            "cascade_result",
            cascade_result.eval_identity,
            expected_id,
            require_blocker=True,
            require_elint=(elint_pw is not None),
        )
        casc = cascade_result
    else:
        casc = evaluate_cascade(
            chain,
            freqs,
            p_avail_s_dbm=eff_p_avail,
            linearity_mode=cfg.linearity_mode,
            temp_c=temp_c,
            pulse_width_s=elint_pw,
            pd=elint_pd,
            pfa=elint_pfa,
            n_pulses=elint_np,
            conservatism=cfg,
        )

    if budget_result is None and spec is not None:
        has_active_mixer = any(getattr(st, "kind", None) == "mixer" and not getattr(st, "bypassed", False) for st in chain.stages)
        budget_result = compute_budget(
            spec,
            antenna=chain.antenna,
            adc=chain.adc,
            max_blocker_dbm=max_blocker_dbm,
            check_rf_nyquist=not has_active_mixer,
        )

    n_channels = (
        shared_record.array_summary.n_channels if shared_record is not None
        else channel_array.n_channels if channel_array is not None
        else None
    )
    if rail_rollup is not None:
        _check_identity_match(
            "rail_rollup",
            rail_rollup.eval_identity,
            expected_id,
            require_freqs=False,
            require_temps=False,
            require_conservatism=False,
        )
        if n_channels is not None and rail_rollup.channel_multiplier != n_channels:
            raise ValueError("Precomputed rail_rollup does not match the report's channel count.")
        rollup = rail_rollup
    else:
        rollup = compute_supply_rail_rollup(chain, channel_multiplier=n_channels or 1)

    if tornado_result is not None:
        _check_identity_match(
            "tornado_result",
            tornado_result.eval_identity,
            expected_id,
            require_temps=False,
            require_conservatism=False,
        )
        tornado = tornado_result
    else:
        tornado = run_oat_tornado(
            chain,
            freqs,
            target_metric="NF_IEEE",
            conservatism=cfg,
            temp_c=temp_c,
        )

    if mc_result is not None:
        _check_identity_match(
            "mc_result",
            mc_result.eval_identity,
            expected_id,
            require_conservatism=(conservatism is not None),
        )
        # Verify requested spec limits can be answered from mc_result (either matching spec_limit or samples present)
        for m_key, m_lim in eff_mc_limits.items():
            dist = mc_result.distributions.get(m_key)
            if dist is None:
                continue
            lim_match = dist.spec_limit is not None and math.isclose(dist.spec_limit, m_lim, rel_tol=1e-9, abs_tol=1e-9)
            if not lim_match and (dist.samples is None or dist.samples.size == 0):
                raise ValueError(
                    f"Precomputed mc_result is stale for spec limit '{m_key}': "
                    f"mc has limit={dist.spec_limit} with no samples, report requires {m_lim}."
                )
        mc = mc_result
    else:
        mc = run_monte_carlo(
            chain,
            freqs,
            n_trials=200,
            conservatism=cfg,
            temp_corners=eff_temps,
            spec_limits=eff_mc_limits or None,
            use_fidelity_defaults=False,
            max_blocker_dbm=max_blocker_dbm,
        )

    # Validate optional Phase 3 results (reject silent stale mismatches unless explicitly marked alternate scenario)
    phase3_scenario_notes: list[str] = []
    if cosite_result is not None:
        cs_id = cosite_result.eval_identity
        if cs_id is None:
            raise ValueError("Precomputed cosite_result is missing an EvaluationIdentity.")
        cs_chain_ok = cs_id.chain_digest == expected_id.chain_digest
        cs_freq_ok = cs_id.freqs_digest == expected_id.freqs_digest
        cs_temp_ok = cs_id.temp_corners_c == expected_id.temp_corners_c
        if not (cs_freq_ok and cs_temp_ok) and not allow_alternate_phase3_scenarios:
            raise ValueError(
                f"Precomputed cosite_result grid/temp identity ({cs_id.short_id}, T={cs_id.temp_corners_c}) "
                f"does not match primary report ({expected_id.short_id}, T={expected_id.temp_corners_c})."
            )
        if not cs_chain_ok and not allow_alternate_phase3_scenarios:
            raise ValueError(
                f"Precomputed cosite_result chain identity ({cs_id.chain_digest[:12]}) does not match "
                f"primary chain ({expected_id.chain_digest[:12]}). Pass allow_alternate_phase3_scenarios=True "
                "to include an explicitly labeled alternate scenario."
            )
        if cs_chain_ok and cs_freq_ok and cs_temp_ok:
            phase3_scenario_notes.append(
                f"Co-Site scenario '{cosite_result.profile_name}' matched primary chain, grid & T={cs_id.temp_corners_c}C "
                f"(id={cs_id.short_id})."
            )
        else:
            diffs = []
            if not cs_chain_ok:
                diffs.append(f"chain {cs_id.chain_digest[:8]}!=primary {expected_id.chain_digest[:8]}")
            if not cs_freq_ok:
                diffs.append("grid differs")
            if not cs_temp_ok:
                diffs.append(f"T={cs_id.temp_corners_c}C vs primary {expected_id.temp_corners_c}C")
            phase3_scenario_notes.append(
                f"Co-Site scenario '{cosite_result.profile_name}' evaluated under alternate conditions "
                f"({', '.join(diffs)}; id={cs_id.short_id})."
            )

    if coherence_result is not None:
        coh_id = coherence_result.eval_identity
        if coh_id is None:
            raise ValueError("Precomputed coherence_result is missing an EvaluationIdentity.")
        coh_chain_ok = coh_id.chain_digest == expected_id.chain_digest
        coh_freq_ok = coh_id.freqs_digest == expected_id.freqs_digest
        coh_temp_ok = coh_id.temp_corners_c == expected_id.temp_corners_c
        coh_cons_ok = coh_id.conservatism_digest == expected_id.conservatism_digest
        shared_coh_authorized = bool(
            shared_record is not None
            and "coherence" in shared_record.sub_identities
            and coh_id.full_fingerprint == shared_record.sub_identities["coherence"].full_fingerprint
            and coh_chain_ok
            and coh_freq_ok
        )
        if not (coh_freq_ok and coh_temp_ok and coh_cons_ok) and not (
            allow_alternate_phase3_scenarios or shared_coh_authorized
        ):
            raise ValueError(
                f"Precomputed coherence_result grid/temp/conservatism identity ({coh_id.full_short_id}, T={coh_id.temp_corners_c}) "
                f"does not match primary report ({expected_id.full_short_id}, T={expected_id.temp_corners_c})."
            )
        if not coh_chain_ok and not allow_alternate_phase3_scenarios:
            raise ValueError(
                f"Precomputed coherence_result base-chain identity ({coh_id.chain_digest[:12]}) does not match "
                f"primary chain ({expected_id.chain_digest[:12]}). Pass allow_alternate_phase3_scenarios=True "
                "to include an explicitly labeled alternate scenario."
            )
        if coh_chain_ok and coh_freq_ok and coh_temp_ok:
            phase3_scenario_notes.append(
                f"Coherence array '{coherence_result.array_id}' matched primary chain, grid & T={coh_id.temp_corners_c}C "
                f"(id={coh_id.short_id})."
            )
        else:
            diffs = []
            if not coh_chain_ok:
                diffs.append(f"base chain {coh_id.chain_digest[:8]}!=primary {expected_id.chain_digest[:8]}")
            if not coh_freq_ok:
                diffs.append("grid differs")
            if not coh_temp_ok:
                diffs.append(f"T={coh_id.temp_corners_c}C vs primary {expected_id.temp_corners_c}C")
            phase3_scenario_notes.append(
                f"Coherence array '{coherence_result.array_id}' evaluated under alternate conditions "
                f"({', '.join(diffs)}; id={coh_id.short_id})."
            )

    # Unified compliance evaluation shared with headless API and UI
    if compliance_result is not None:
        compliance = compliance_result
    elif shared_record is not None:
        gov_rows: list[ComplianceRow] = []
        for r in shared_record.target_rows:
            r_upd = r.model_copy(update={"role": "governing"})
            if r_upd.limit is not None and r_upd.metric in SUPPORTED_COMPLIANCE_METRICS:
                mspec = SUPPORTED_COMPLIANCE_METRICS[r_upd.metric]
                y_pct, w3 = _compute_mc_yield(mc, mspec.mc_metric, r_upd.limit, mspec.direction)
                if y_pct is not None or w3 is not None:
                    r_upd = r_upd.model_copy(
                        update={
                            "yield_pct": y_pct if y_pct is not None else r_upd.yield_pct,
                            "worst_3sigma": (w3 if (w3 is not None and math.isfinite(w3)) else r_upd.worst_3sigma),
                        }
                    )
            gov_rows.append(r_upd)

        gov_metrics = {r.metric for r in gov_rows}
        if spec is not None or validated_overrides:
            diag_comp = evaluate_compliance(
                chain,
                freqs,
                spec=spec,
                spec_limits=validated_overrides or None,
                cascade_result=casc,
                mc_result=mc,
                rail_rollup=rollup,
                spur_result=spur_result,
                lpi_result=lpi_result,
                conservatism=cfg,
                temp_c=temp_c,
                max_blocker_dbm=max_blocker_dbm,
                enforce_spec_conditions=enforce_spec_conditions,
                enabled_targets=gov_metrics,
                include_diagnostics=True,
                coherence_result=coherence_result,
            )
            diag_rows = list(diag_comp.diagnostic_rows)
            cond_mismatches = list(diag_comp.condition_mismatches)
            extrap_flag = diag_comp.extrapolated
            extrap_stages_map = dict(diag_comp.extrapolated_stages)
        else:
            diag_rows = [r.model_copy(update={"role": "diagnostic"}) for r in shared_record.diagnostic_rows]
            cond_mismatches = []
            extrap_flag = False
            extrap_stages_map = {}

        compliance = ComplianceResult(
            rows=[*gov_rows, *diag_rows],
            overall_status=shared_record.overall_status,
            extrapolated=extrap_flag,
            extrapolated_stages=extrap_stages_map,
            evaluated_freq_span_hz=(float(np.min(freqs)), float(np.max(freqs))),
            evaluated_temp_corners_c=tuple(float(t) for t in casc.evaluated_temp_corners_c),
            condition_mismatches=cond_mismatches,
            warnings=list(shared_record.warnings),
        )
    else:
        eff_enabled = set(enabled_targets) if enabled_targets is not None else None
        compliance = evaluate_compliance(
            chain,
            freqs,
            spec=spec,
            spec_limits=validated_overrides or None,
            cascade_result=casc,
            mc_result=mc,
            rail_rollup=rollup,
            spur_result=spur_result,
            lpi_result=lpi_result,
            conservatism=cfg,
            temp_c=temp_c,
            max_blocker_dbm=max_blocker_dbm,
            enforce_spec_conditions=enforce_spec_conditions,
            enabled_targets=eff_enabled,
            include_diagnostics=(eff_enabled is not None),
            coherence_result=coherence_result,
        )

    ref_idx = (
        max(0, min(int(ref_freq_idx), freqs.size - 1))
        if ref_freq_idx is not None
        else min(freqs.size // 2, freqs.size - 1)
    )
    rep_title = title or f"PDR / CDR RF Receiver Proof Package — {chain.name}"
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    scenario_id = report_scenario_id(
        expected_id.full_fingerprint,
        ref_freq_hz=float(freqs[ref_idx]),
        corner_temp_c=ladder_corner_c,
        spec=spec,
        spec_limits=validated_overrides,
        context=scenario_context,
    )
    eff_adc_if = adc_interface
    if eff_adc_if is not None and eff_adc_if.eval_identity is not None:
        adc_expected_id = expected_id
        if (
            shared_record is not None
            and shared_record.effective_conditions.get("blocker_eval_mode") == "agc_mitigated"
            and "adc_headroom" in shared_record.sub_identities
        ):
            adc_expected_id = shared_record.sub_identities["adc_headroom"]
        elif (
            len(eff_temps) > 1
            and len(eff_adc_if.eval_identity.temp_corners_c) == 1
            and eff_adc_if.eval_identity.temp_corners_c[0] in eff_temps
        ):
            adc_expected_id = build_evaluation_identity(
                kind="cascade",
                chain=chain,
                freqs_hz=freqs,
                temp_c=eff_adc_if.eval_identity.temp_corners_c[0],
                temp_corners=eff_adc_if.eval_identity.temp_corners_c,
                linearity_mode=cfg.linearity_mode,
                conservatism=cfg,
                p_avail_s_dbm=eff_p_avail,
                extra=expected_id.extra,
            )
        _check_identity_match(
            "adc_interface",
            eff_adc_if.eval_identity,
            adc_expected_id,
            require_temps=False,
            require_conservatism=(eff_adc_if.eval_identity.conservatism_preset != "default"),
        )
    adc_evidence = f"Unavailable ({adc_unavailable_reason or 'no ADC full-scale data'})"
    if eff_adc_if is None and adc_unavailable_reason is None:
        try:
            eff_adc_if = evaluate_reference_adc(
                chain, casc, freq_idx=ref_idx, max_blocker_dbm=max_blocker_dbm, corner_temp_c=ladder_corner_c,
            )
        except Exception as exc:
            adc_evidence = f"Unavailable ({exc})"
    if eff_adc_if is not None:
        if eff_adc_if.headroom_available and math.isfinite(eff_adc_if.clipping_margin_hard_db):
            adc_evidence = (
                f"Evaluated, die-pin margin {eff_adc_if.clipping_margin_hard_db:+.2f} dB "
                f"(stimulus={eff_adc_if.stimulus_evidence_status}, wideband={eff_adc_if.wideband_noise_evidence_status})"
            )
        else:
            adc_evidence = f"Unavailable ({eff_adc_if.headroom_unavailable_reason or 'non-finite clipping margin'})"

    # Fidelity summary counts + synthetic demo detection
    fid_counts = {f.value: 0 for f in Fidelity}
    synthetic_stages: list[str] = []
    for st in chain.stages:
        fid_counts[st.fidelity.value] = fid_counts.get(st.fidelity.value, 0) + 1
        if st.data_origin == "synthetic_demo" or any(p.is_synthetic for p in st.param_provenance.values()):
            synthetic_stages.append(st.id)

    # Retain the evidence source, including diagnostics evaluated under their own scenario.
    core_sources = ("Cascade", "ADC Interface", "Power Tree")
    uniq_warnings: dict[tuple[str, str | None, str], tuple[str, AuditWarning]] = {}
    for source, artifact in (
        ("Cascade", casc), ("ADC Interface", eff_adc_if), ("Power Tree", rollup),
        ("Compliance", compliance), ("Monte Carlo", mc), ("Spurs", spur_result), ("LPI", lpi_result),
        (f"Co-Site · {cosite_result.profile_name}" if cosite_result else "Co-Site", cosite_result),
        (f"Coherence · {coherence_result.array_id}" if coherence_result else "Coherence", coherence_result),
    ):
        if artifact is not None:
            for warning in artifact.warnings:
                sig = (warning.code, warning.stage_id, warning.message)
                uniq_warnings.setdefault(sig, (source, warning))

    priority = {"critical": 0, "warning": 1, "info": 2}
    tagged_warnings = sorted(uniq_warnings.values(), key=lambda entry: priority[entry[1].severity.value])
    temps_label = ", ".join(f"{t:+.0f} C" for t in eff_temps)
    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8"/>',
        f"<title>{html.escape(rep_title)}</title>",
        f"<style>{_REPORT_CSS}</style>",
        "</head>",
        "<body>",
        '<div class="container">',
        '<div class="header-banner">',
        f'<div><h1>{html.escape(rep_title)}</h1>'
        f'<div style="font-size:12px;color:#94a3b8;margin-top:4px;">Band: {freqs[0]/1e6:.1f}–{freqs[-1]/1e6:.1f} MHz '
        f'| RBW: {casc.rbw_hz/1e3:.1f} kHz | SNR: {casc.snr_min_db:.1f} dB | RTBW: {casc.rtbw_hz/1e6:.1f} MHz '
        f'| Temp: {html.escape(temps_label)} | Reference: {freqs[ref_idx]/1e6:.2f} MHz '
        f'| Blocker: {max_blocker_dbm:g} dBm</div></div>',
        f'<div class="header-meta">Generated: {html.escape(timestamp)}<br>'
        f'Conservatism: <b>{html.escape(cfg.preset_name)}</b> | Scenario ID: <code>{scenario_id}</code></div>',
        "</div>",
    ]

    # 1. Executive KPIs, Evaluation Identity & Conservatism Assumptions
    has_osc = bool(np.any(casc.oscillation_hazard_mask))

    def _fmt_kpi(arr: np.ndarray, fn: Any, unit: str) -> str:
        if has_osc:
            return "INVALID (OSC)"
        val = float(fn(arr))
        return f"{val:.2f} {unit}" if math.isfinite(val) else "INVALID (NaN)"

    parts.append('<div class="section">')
    parts.append("<h2>1. Executive KPIs, Evaluation Identity &amp; Active Conservatism Assumptions</h2>")
    critical_warnings = [
        (source, warning) for source, warning in tagged_warnings if warning.severity.value == "critical"
    ]
    if critical_warnings:
        parts.append('<div class="callout"><b>Critical diagnostic findings</b><ul>')
        for source, warning in critical_warnings:
            scope = source if source in core_sources else f"{source} analysis"
            parts.append(
                f"<li>{html.escape(scope)} · <b>{html.escape(warning.code)}</b> {html.escape(warning.message)}</li>"
            )
        parts.append("</ul></div>")
    evidence = f"ADC clipping at {freqs[ref_idx]/1e6:.2f} MHz: {adc_evidence}"
    if ladder_corner_c is not None:
        evidence += f" | Ladder temperature: {ladder_corner_c:+g} °C"
    if scenario_context and scenario_context.get("baseline_description"):
        evidence += f" | {scenario_context['baseline_description']}"
    parts.append(f'<div class="callout-info">{html.escape(evidence)}</div>')
    if spec is not None:
        source = scenario_context.get("requirement_source") if scenario_context else None
        label = f"Requirements: {spec.name}" + (f" · {source}" if source else "")
        parts.append(f"<p>{html.escape(label)}</p>")
    parts.append('<div class="kpi-grid">')
    kpis = [
        ("Worst NF (IEEE)", _fmt_kpi(casc.nf_ieee_db, np.max, "dB")),
        ("Min Transducer Gain", _fmt_kpi(casc.g_t_tot_db, np.min, "dB")),
        ("Worst MDS (RBW)", _fmt_kpi(casc.mds_rbw_dbm, np.max, "dBm")),
        ("Min IIP3", _fmt_kpi(casc.iip3_dbm, np.min, "dBm")),
        ("Min SFDR3", _fmt_kpi(casc.sfdr3_thermal_db, np.min, "dB")),
        ("Total DC Load", f"{rollup.total_load_power_w:.2f} W (In: {rollup.total_input_power_w:.2f} W)"),
    ]
    for lbl, val in kpis:
        parts.append(
            f'<div class="kpi-card"><div class="kpi-label">{html.escape(lbl)}</div>'
            f'<div class="kpi-val">{html.escape(val)}</div></div>'
        )
    parts.append("</div>")
    stamps_summary = (
        ", ".join(f"{Path(s.path).name}:{s.sha256[:8]}" for s in expected_id.file_stamps if s.exists)
        or "None (parametric / inline only)"
    )
    parts.append(
        f'<div class="callout-info"><b>Canonical Evaluation Identity:</b> '
        f'<code>{html.escape(expected_id.full_fingerprint[:16])}</code> | '
        f'Chain Digest: <code>{html.escape(expected_id.chain_digest[:12])}</code> | '
        f'Grid Digest: <code>{html.escape(expected_id.freqs_digest[:12])}</code> | '
        f'Evaluated Temps: <b>{html.escape(temps_label)}</b> | '
        f'Referenced Artifacts: <code>{html.escape(stamps_summary)}</code></div>'
    )
    if shared_record is not None:
        arr = shared_record.array_summary
        skew_m = shared_record.metrics.get("CLOCK_SKEW_PHASE")
        rfdel_m = shared_record.metrics.get("RF_DELAY_PHASE")
        skew_vals = [v for v in (skew_m.values if skew_m else []) if v is not None]
        rfdel_vals = [v for v in (rfdel_m.values if rfdel_m else []) if v is not None]
        parts.append(
            f'<div class="callout-info"><b>Shared Guided Record:</b> '
            f'Design <code>{html.escape(shared_record.design_id)}</code> '
            f'(rev <code>{html.escape(shared_record.content_revision[:12])}</code>) | '
            f'Full Eval ID: <code>{html.escape(shared_record.full_short_id)}</code> '
            f'(<code>{html.escape(shared_record.full_evaluation_id[:20])}...</code>) | '
            f'Solver: <code>{html.escape(shared_record.solver_version)}</code> | '
            f'Array: {arr.n_antennas} Ant / {arr.n_channels} Ch ({html.escape(arr.array_mode)}, '
            f'guided_scope={arr.in_guided_scope})'
            + (f' | Clock-Skew Phase max: {max(skew_vals):.2f} deg' if skew_vals else '')
            + (f' | RF-Delay Phase (RTBW/2) max: {max(rfdel_vals):.2f} deg' if rfdel_vals else '')
            + '</div>'
        )
        if shared_record.stage_evidence_summary:
            ev_rows = "".join(
                f"<tr><td>{html.escape(se.stage_id)}</td><td>{html.escape(se.kind)}</td>"
                f"<td>{html.escape(se.fidelity)}</td><td>{html.escape(se.s_params_source)}</td>"
                f"<td><b>{html.escape(se.nf_source_used)}</b></td><td>{html.escape(se.iip3_source)}</td></tr>"
                for se in shared_record.stage_evidence_summary
            )
            parts.append(
                "<table><thead><tr><th>Stage</th><th>Kind</th><th>Fidelity</th>"
                "<th>S-Params Source</th><th>NF Source Consumed</th><th>IIP3 Source</th></tr></thead>"
                f"<tbody>{ev_rows}</tbody></table>"
            )
    parts.append(
        "<table><thead><tr><th>Temp Corners</th><th>Linearity Mode</th><th>PCB Iso Floor</th>"
        "<th>Active Mismatch NF Penalty</th><th>Worst VSWR Phase</th><th>Filter Stopband Cap</th>"
        "<th>Sigma Multiplier</th></tr></thead><tbody><tr>"
        f"<td>{html.escape(cfg.temp_corner)} ({html.escape(temps_label)})</td>"
        f"<td>{html.escape(cfg.linearity_mode)}</td>"
        f"<td>{cfg.pcb_isolation_floor_db:.1f} dB</td>"
        f"<td>+{cfg.active_mismatch_nf_penalty_db:.2f} dB</td>"
        f"<td>{'YES' if cfg.worst_case_vswr_phase else 'NO'}</td>"
        f"<td>{f'{cfg.filter_stopband_floor_db:.1f} dB' if cfg.filter_stopband_floor_db is not None else 'None'}</td>"
        f"<td>{cfg.sigma_multiplier:.2f}x</td>"
        "</tr></tbody></table></div>"
    )
    if (
        shared_record is not None
        and shared_record.effective_conditions.get("blocker_eval_mode") == "agc_mitigated"
    ):
        s_state = html.escape(str(shared_record.effective_conditions.get("sensitivity_state_name") or "base"))
        b_state = html.escape(str(shared_record.effective_conditions.get("blocker_state_name") or "base"))
        parts.append(
            '<div class="callout-info"><b>Blocker Eval Mode:</b> <code>agc_mitigated</code> '
            f'| <b>Sensitivity State:</b> <code>{s_state}</code> '
            f'| <b>Blocker State:</b> <code>{b_state}</code></div>'
        )

    # 2. Unified Requirements Compliance & Monte Carlo Yield Matrix
    parts.append('<div class="section">')
    parts.append(
        f"<h2>2. Requirements Compliance &amp; Monte Carlo Yield Matrix "
        f"&nbsp;{_status_badge_html(compliance.overall_status)}</h2>"
    )
    if compliance.condition_mismatches:
        parts.append(
            '<div class="callout"><b>Condition Mismatch Detected:</b> '
            + "; ".join(html.escape(m) for m in compliance.condition_mismatches)
            + "</div>"
        )
    if compliance.extrapolated:
        st_txt = ", ".join(
            f"{sid} [{lo/1e6:.1f}-{hi/1e6:.1f} MHz]" for sid, (lo, hi) in sorted(compliance.extrapolated_stages.items())
        )
        parts.append(
            f'<div class="callout"><b>Out-of-Coverage Model Extrapolation:</b> '
            f'Evaluated grid extends beyond measured/S-parameter/table span for {html.escape(st_txt or "stage data")}. '
            f'Affected rows cannot receive unconditional PASS.</div>'
        )
    def _render_compliance_table(comp_rows: Sequence[ComplianceRow]) -> str:
        rows_c = []
        for row in comp_rows:
            lim_txt = f"{row.operator} {row.limit:.2f} {html.escape(row.unit)}" if row.limit is not None else "-"
            nom_txt = (
                f"{row.nominal_value:.2f} {html.escape(row.unit)}"
                if (row.nominal_value is not None and math.isfinite(row.nominal_value))
                else ("INVALID" if row.status == ComplianceStatus.INVALID else "-")
            )
            w3_txt = (
                f"{row.worst_3sigma:.2f} {html.escape(row.unit)}"
                if (row.worst_3sigma is not None and math.isfinite(row.worst_3sigma))
                else "-"
            )
            mgn_txt = (
                f"{row.nominal_margin:+.2f} {html.escape(row.margin_unit)}"
                if (row.nominal_margin is not None and math.isfinite(row.nominal_margin))
                else "-"
            )
            y_txt = f"{row.yield_pct:.1f}%" if row.yield_pct is not None else "-"
            ev_txt = html.escape(row.evidence_status) + (f"<br><small>{html.escape(row.note)}</small>" if row.note else "")
            rows_c.append(
                f"<tr><td>{html.escape(row.metric)}</td>"
                f"<td>{lim_txt}</td>"
                f"<td><small>{html.escape(row.evaluated_conditions)}<br><i>Req: {html.escape(row.required_conditions)}</i></small></td>"
                f"<td>{nom_txt}</td>"
                f"<td>{w3_txt}</td>"
                f"<td>{mgn_txt}</td>"
                f"<td>{y_txt}</td>"
                f"<td><small>{ev_txt}</small></td>"
                f"<td>{_status_badge_html(row.status)}</td></tr>"
            )
        return (
            "<table><thead><tr><th>Metric</th><th>Spec Limit</th><th>Conditions (Eval / Req)</th>"
            "<th>Nominal</th><th>Worst 3-Sigma</th><th>Nominal Margin</th><th>MC Yield</th>"
            "<th>Coverage &amp; Evidence</th><th>Status</th></tr></thead>"
            f"<tbody>{''.join(rows_c)}</tbody></table>"
        )

    gov_comp_rows = compliance.governing_rows
    diag_comp_rows = compliance.diagnostic_rows
    if gov_comp_rows:
        if diag_comp_rows:
            parts.append("<h3>Governing Targets</h3>")
        parts.append(_render_compliance_table(gov_comp_rows))
    elif diag_comp_rows:
        parts.append("<p><em>No governing targets enabled (overall status is UNEVALUATED). See advisory diagnostic audits below.</em></p>")
    else:
        parts.append("<p><em>No explicit spec or spec_limits provided; showing Monte Carlo statistical envelope below.</em></p>")

    if diag_comp_rows:
        parts.append('<h3 style="margin-top:12px;">Diagnostic Audits (Advisory — Not Governing Overall Verdict)</h3>')
        parts.append(_render_compliance_table(diag_comp_rows))
    parts.append("</div>")

    # 3. Band-Indexed Budget Summary
    if budget_result is not None and budget_result.bands:
        parts.append('<div class="section">')
        parts.append("<h2>3. Band-Indexed Top-Down System Budget Summary</h2>")
        b_rows = []
        for bid, b in budget_result.bands.items():
            nf_txt = (
                "INFEASIBLE (NaN)"
                if np.any(~np.isfinite(b.max_nf_db))
                else f"{float(np.min(b.max_nf_db)):.2f} dB"
            )
            iip3_txt = (
                "INFEASIBLE (NaN)"
                if np.any(~np.isfinite(b.min_iip3_dbm))
                else f"{float(np.max(b.min_iip3_dbm)):.2f} dBm"
            )
            b_rows.append(
                f"<tr><td>{html.escape(bid)}</td><td>{b.freqs_hz[0]/1e6:.1f}–{b.freqs_hz[-1]/1e6:.1f} MHz</td>"
                f"<td>{nf_txt}</td>"
                f"<td>{iip3_txt}</td>"
                f"<td>{'YES' if b.external_noise_limited else 'NO'}</td>"
                f"<td>{f'{b.required_agc_dr_db:.1f} dB' if b.required_agc_dr_db is not None else '-'}</td></tr>"
            )
        parts.append(
            "<table><thead><tr><th>Band ID</th><th>Span</th><th>Max NF Budget</th>"
            "<th>Min IIP3 Budget</th><th>Ext Noise Limited</th><th>Required AGC DR</th></tr></thead>"
            f"<tbody>{''.join(b_rows)}</tbody></table></div>"
        )

    # 4. Parameter-Level Provenance, Fidelity & AuditWarning Rollup
    parts.append('<div class="section">')
    parts.append("<h2>4. Parameter-Level Provenance, Stage Fidelity &amp; Solver AuditWarning Rollup</h2>")
    parts.append(
        "<p>Stage fidelity summary (display only — see parameter provenance below): "
        + " | ".join(f"<b>{html.escape(k)}</b>: {v}" for k, v in fid_counts.items())
        + "</p>"
    )
    if synthetic_stages:
        parts.append(
            f'<div class="callout"><b>Bundled Synthetic / Demo Data Notice:</b> Stages '
            f'<code>{html.escape(", ".join(synthetic_stages))}</code> use bundled synthetic demonstration '
            f'files (not lab-measured vendor hardware).</div>'
        )
    prov_rows = []
    for st in chain.stages:
        p_s = st.get_param_provenance("s_params").source
        p_nf = st.get_param_provenance("nf").source
        p_i3 = st.get_param_provenance("iip3").source
        p_p1 = st.get_param_provenance("p1db").source
        p_cw = st.get_param_provenance("p_max_cw").source
        p_dc = st.get_param_provenance("dc_power").source
        prov_rows.append(
            f"<tr><td>{html.escape(st.id)}</td><td>{html.escape(st.kind)}</td>"
            f"<td><b>{html.escape(st.fidelity.value)}</b></td>"
            f"<td>{html.escape(p_s)}</td><td>{html.escape(p_nf)}</td><td>{html.escape(p_i3)}</td>"
            f"<td>{html.escape(p_p1)}</td><td>{html.escape(p_cw)}</td><td>{html.escape(p_dc)}</td></tr>"
        )
    parts.append(
        "<table><thead><tr><th>Stage</th><th>Kind</th><th>Stage Fidelity</th>"
        "<th>S-Params</th><th>NF</th><th>IIP3</th><th>P1dB</th><th>P_max,CW</th><th>DC Power</th></tr></thead>"
        f"<tbody>{''.join(prov_rows)}</tbody></table>"
    )
    if tagged_warnings:
        w_rows = []
        for source, w in tagged_warnings:
            sev = w.severity.value.lower()
            badge_cls = "badge-critical" if sev == "critical" else ("badge-warning" if sev == "warning" else "badge-info")
            w_rows.append(
                f'<tr><td><span class="badge {badge_cls}">{html.escape(w.severity.value.upper())}</span></td>'
                f"<td><code>{html.escape(w.code)}</code></td>"
                f"<td>{html.escape(source)}</td>"
                f"<td>{html.escape(w.stage_id or '-')}</td>"
                f"<td>{html.escape(w.message)}</td></tr>"
            )
        parts.append(
            "<table style='margin-top:10px;'><thead><tr><th>Severity</th><th>Code</th><th>Source</th><th>Stage</th>"
            "<th>Diagnostic Message</th></tr></thead>"
            f"<tbody>{''.join(w_rows)}</tbody></table>"
        )
    else:
        parts.append("<p>No active AuditWarnings triggered.</p>")
    parts.append("</div>")

    # 5. OAT Tornado Rev A Risk Register & EVB Characterization Priority
    parts.append('<div class="section">')
    parts.append("<h2>5. OAT Tornado Sensitivity &amp; Rev A EVB Risk Register</h2>")
    parts.append(f'<div class="svg-wrap">{_inline_tornado_svg(tornado)}</div>')
    if tornado.risk_register:
        rr_rows = []
        for e in tornado.risk_register[:12]:
            rr_rows.append(
                f"<tr><td>#{e.rank}</td><td>{html.escape(e.stage_id)}</td><td>{html.escape(e.parameter)}</td>"
                f"<td>{html.escape(e.delta_label)}</td><td>{html.escape(e.fidelity.value)}</td>"
                f"<td>{e.swing_abs:.2f} {html.escape(tornado.unit)}</td>"
                f"<td><b>{e.evb_priority_score:.2f}</b></td>"
                f"<td>{html.escape(', '.join(e.active_warnings) or '-')}</td></tr>"
            )
        parts.append(
            "<table><thead><tr><th>EVB Rank</th><th>Stage</th><th>Parameter</th><th>Perturbation</th>"
            "<th>Fidelity</th><th>Swing</th><th>Priority Score</th><th>Warnings</th></tr></thead>"
            f"<tbody>{''.join(rr_rows)}</tbody></table>"
        )
    parts.append("</div>")

    # 6. Monte Carlo Statistical 3-Sigma & Yield Table (with explicit uncertainty provenance)
    parts.append('<div class="section">')
    parts.append(
        f"<h2>6. Vectorized Monte Carlo Statistical Verification (N={mc.n_trials}, seed={mc.seed}, Linear-Domain Aggregation) "
        f"&nbsp;{_regime_badge_html(mc.uncertainty_regime)}</h2>"
    )
    criteria_str = (
        ", ".join(f"{k} {v['operator']} {v['limit']:.2f} {v['unit']}" for k, v in mc.checked_criteria.items())
        or "None (distribution envelope only)"
    )
    overall_y_str = (
        f" | Joint Yield (over checked criteria): <b>{mc.overall_yield_pct:.1f}%</b>"
        if mc.overall_yield_pct is not None
        else ""
    )
    bound_str = (
        f" | 95% Empirical Failure Upper Bound (conditional on model): <b>&le;{mc.empirical_failure_upper_95_pct:.2f}%</b>"
        if mc.empirical_failure_upper_95_pct is not None
        else ""
    )
    parts.append(
        f"<p>Valid trials: <b>{mc.n_valid_trials}/{mc.n_trials}</b> | "
        f"Invalid trials: <b>{mc.n_invalid_trials}</b> "
        f"(Oscillation hazard trials: <b>{mc.n_oscillation_hazard_trials}</b>){overall_y_str}{bound_str}<br>"
        f"<small><b>Nominal definition:</b> {html.escape(mc.nominal_definition)} | "
        f"<b>Corners:</b> {', '.join(f'{t:+.0f}C' for t in mc.temp_corners_c)} | "
        f"<b>Dependence:</b> {html.escape(mc.dependence_assumption)} | "
        f"<b>Checked criteria:</b> {html.escape(criteria_str)}</small></p>"
    )
    if mc.uncertainty_regime == "nominal_only":
        parts.append(
            '<div class="callout"><b>Nominal-Only Run:</b> Zero active parameter tolerances were populated. '
            'Empirical yield reflects repeated evaluation of the unperturbed corner envelope, not production variation.</div>'
        )
    elif mc.uncertainty_regime in ("assumed_fidelity_defaults", "mixed_explicit_and_assumed"):
        parts.append(
            '<div class="callout-info"><b>Assumed Variation Model:</b> Generic fidelity-default tolerances were '
            'substituted where explicit component tolerances were absent. Treat yield as exploratory.</div>'
        )

    def _fmt_stat(val: float) -> str:
        return f"{val:.2f}" if math.isfinite(val) else "NaN"

    mc_rows = []
    for mname, d in mc.distributions.items():
        b95_txt = (
            f"&le;{d.empirical_failure_upper_95_pct:.2f}%"
            if d.empirical_failure_upper_95_pct is not None
            else "-"
        )
        mc_rows.append(
            f"<tr><td>{html.escape(mname)}</td><td>{html.escape(d.unit)}</td><td>{_fmt_stat(d.nominal)}</td>"
            f"<td>{_fmt_stat(d.mean)}</td><td>{_fmt_stat(d.std)}</td><td>{_fmt_stat(d.p05)}</td><td>{_fmt_stat(d.p50)}</td>"
            f"<td>{_fmt_stat(d.p95)}</td><td>{_fmt_stat(d.minus_3sigma)}</td><td>{_fmt_stat(d.plus_3sigma)}</td>"
            f"<td>{d.n_invalid_trials}</td>"
            f"<td>{f'{d.yield_pct:.1f}%' if d.yield_pct is not None else '-'}</td>"
            f"<td>{b95_txt}</td></tr>"
        )
    parts.append(
        "<table><thead><tr><th>Metric</th><th>Unit</th><th>Nominal</th><th>Mean (Lin)</th><th>Std</th>"
        "<th>P05</th><th>P50</th><th>P95</th><th>-3 Sigma</th><th>+3 Sigma</th><th>Invalid</th>"
        "<th>Yield</th><th>95% Fail UB</th></tr></thead>"
        f"<tbody>{''.join(mc_rows)}</tbody></table>"
    )
    if mc.tolerance_sources:
        ts_rows = [
            f"<tr><td>{html.escape(r.stage_id)}</td><td>{html.escape(r.parameter)}</td>"
            f"<td>&plusmn;{r.sigma_3_value:.3g} (3&sigma;)</td><td>{html.escape(r.source)}</td>"
            f"<td>{html.escape(r.param_provenance_source)}</td></tr>"
            for r in mc.tolerance_sources[:20]
        ]
        parts.append(
            "<p style='margin-top:8px;font-size:12px;'><b>Active Monte Carlo Input Tolerance Sources:</b></p>"
            "<table><thead><tr><th>Stage</th><th>Tolerance</th><th>3&sigma; Width</th><th>Source</th>"
            "<th>Param Provenance</th></tr></thead>"
            f"<tbody>{''.join(ts_rows)}</tbody></table>"
        )
    parts.append("</div>")

    # 7. Supply-Rail Power-Tree Table
    parts.append('<div class="section">')
    parts.append("<h2>7. DC Supply-Rail Power-Tree &amp; Regulator Loss Rollup</h2>")
    parts.append(format_supply_rail_table_html(rollup))
    parts.append("</div>")

    # 8. Architecture Diagrams & Stage Power/Bottleneck Table (docs/SPEC.md §10: both system & active-path SVGs)
    parts.append('<div class="section">')
    parts.append(
        f"<h2>8. Receiver Architecture &amp; Stage-by-Stage Level / Bottleneck Audit "
        f"(@ {freqs[ref_idx] / 1e6:.2f} MHz, Blocker={max_blocker_dbm:.0f} dBm)</h2>"
    )
    print_max_cols = 7 if len(chain.stages) >= 8 else None
    sys_svg = render_system_svg(chain, result=casc, freq_idx=ref_idx, max_cols=print_max_cols)
    active_svg = render_chain_svg(
        chain, casc, freq_idx=ref_idx, max_blocker_dbm=max_blocker_dbm, max_cols=print_max_cols
    )
    parts.append(
        '<figure class="report-figure">'
        '<figcaption class="figure-caption">System-Level Multi-Branch Architecture (SVG)</figcaption>'
        f'<div class="svg-wrap">{sys_svg}</div></figure>'
    )
    parts.append(
        '<figure class="report-figure">'
        '<figcaption class="figure-caption">Active Signal Path Strip (SVG)</figcaption>'
        f'<div class="svg-wrap">{active_svg}</div></figure>'
    )
    if channel_array is not None:
        mc_svg = render_multichannel_system_svg(channel_array, result=casc, freq_idx=ref_idx)
        parts.append(
            '<figure class="report-figure">'
            '<figcaption class="figure-caption">Multi-Channel Coherent Array, LOTree &amp; CalTree (SVG)</figcaption>'
            f'<div class="svg-wrap">{mc_svg}</div></figure>'
        )

    parts.append(
        '<figure class="report-figure">'
        '<figcaption class="figure-caption">Stage-by-Stage RF Level Ladder &amp; ADC Die-Pin Limit (SVG)</figcaption>'
        f'<div class="svg-wrap">{_inline_level_ladder_svg(chain, casc, freq_idx=ref_idx, max_blocker_dbm=max_blocker_dbm, adc_interface=eff_adc_if, corner_temp_c=ladder_corner_c)}</div>'
        '</figure>'
    )
    tbl = build_stage_table(chain, casc, freq_idx=ref_idx, max_blocker_dbm=max_blocker_dbm)
    parts.append(f'<div style="overflow-x:auto;">{format_stage_table_html(tbl)}</div>')
    parts.append("</div>")

    # 9. Optional Before vs. After EVB Diff
    if evb_diff is not None:
        parts.append('<div class="section">')
        parts.append(
            f"<h2>9. Hardware Readiness Delta: {html.escape(evb_diff.before_label)} vs. {html.escape(evb_diff.after_label)}</h2>"
        )
        evb_id_str = evb_diff.eval_identity.short_id if evb_diff.eval_identity is not None else "untagged"
        parts.append(
            f'<div class="callout-info"><b>Comparison Variant Scope:</b> Executive KPIs (Section 1) and '
            f'Compliance (Section 2) reflect the primary chain (<code>{html.escape(chain.name)}</code>); '
            f'this section compares <b>{html.escape(evb_diff.before_label)}</b> against '
            f'<b>{html.escape(evb_diff.after_label)}</b> (diff id=<code>{html.escape(evb_id_str)}</code>).</div>'
        )
        evb_rows = []
        for rec in evb_diff.metric_deltas.values():
            st_txt = "IMPROVED" if rec.improved is True else ("DEGRADED" if rec.improved is False else "UNCHANGED")
            evb_rows.append(
                f"<tr><td>{html.escape(rec.metric)}</td><td>{html.escape(rec.unit)}</td>"
                f"<td>{rec.before_value:.2f}</td><td>{rec.after_value:.2f}</td><td>{rec.delta:+.2f}</td>"
                f"<td>{st_txt}</td></tr>"
            )
        parts.append(
            "<table><thead><tr><th>Metric</th><th>Unit</th><th>Before</th><th>After</th><th>Delta</th><th>Status</th></tr></thead>"
            f"<tbody>{''.join(evb_rows)}</tbody></table>"
        )
        parts.append("</div>")

    # 10. Optional Diagnostic Summaries (Spurs, LPI, Co-Site & Multi-Channel Coherence)
    if any(x is not None for x in (spur_result, lpi_result, cosite_result, coherence_result)):
        parts.append('<div class="section">')
        parts.append("<h2>10. Spur, LPI/EMSEC, Co-Site EW &amp; Multi-Channel Coherence Diagnostics</h2>")
        if phase3_scenario_notes:
            parts.append(
                '<div class="callout-info"><b>Scenario Identity:</b> '
                + " | ".join(html.escape(n) for n in phase3_scenario_notes)
                + "</div>"
            )
        if spur_result is not None:
            min_fix = float(np.nanmin(spur_result.fixed_spur_sfdr_db)) if spur_result.fixed_spur_sfdr_db.size else float("nan")
            min_eff = float(np.nanmin(spur_result.effective_sfdr_db)) if spur_result.effective_sfdr_db.size else float("nan")
            parts.append(
                f"<p><b>Spur Plan (P_RF={spur_result.p_rf_dbm:.1f} dBm):</b> "
                f"In-RTBW Spurs={len(spur_result.in_band_spurs)} (Total={len(spur_result.spurs)}) | "
                f"Worst Fixed-Spur SFDR={min_fix:.1f} dB | Thermal / fixed-spur SFDR={min_eff:.1f} dB</p>"
            )
            if spur_result.blocker_tone is not None:
                hz, dbm = spur_result.blocker_tone
                parts.append(f"<p>Spur stimulus blocker {hz / 1e6:g} MHz at {dbm:g} dBm available input.</p>")
            mixer_products = [spur for spur in spur_result.in_band_spurs if spur.product_sign is not None]
            if mixer_products:
                worst = min(mixer_products, key=lambda spur: spur.rejection_dbc)
                evidence = html.escape(" · ".join(filter(None, (
                    worst.evidence_source, worst.evidence_basis, worst.evidence_reason,
                ))))
                parts.append(
                    f"<p>Limiting mixer product {html.escape(worst.source_id)}, "
                    f"{worst.m_order}RF {'−' if worst.product_sign == 'difference' else '+'} {worst.n_order}LO, "
                    f"{worst.rejection_dbc:.2f} dB suppression, analog {worst.spur_if_freq_hz/1e6:.6g} MHz, "
                    f"folded {worst.spur_folded_hz/1e6:.6g} MHz. {evidence}</p>"
                )
        if lpi_result is not None:
            if lpi_result.audit_status == "unevaluated_missing_inputs":
                missing_str = html.escape("; ".join(lpi_result.unevaluated_emitters) or "ADC clock_kickback_dbm unset")
                parts.append(
                    f"<p><b>LPI / EMSEC Reverse-Isolation Audit:</b> "
                    f"Status=<b>Unevaluated (Missing Input)</b> — {missing_str} "
                    f"(Limit={lpi_result.max_lpi_dbm:+.1f} dBm; Emitters Evaluated=0)</p>"
                )
            elif lpi_result.audit_status == "no_emitters":
                parts.append(
                    f"<p><b>LPI / EMSEC Reverse-Isolation Audit:</b> "
                    f"Status=No LO or ADC Clock Emitters in Topology (N/A; Limit={lpi_result.max_lpi_dbm:+.1f} dBm)</p>"
                )
            else:
                worst_lpi = f"{lpi_result.worst_case_emission_dbm:+.1f} dBm"
                clamped_any = any(e.oob_s12_clamped for e in lpi_result.emissions)
                uneval_note = (
                    f" | Unevaluated={html.escape('; '.join(lpi_result.unevaluated_emitters))}"
                    if lpi_result.unevaluated_emitters
                    else ""
                )
                parts.append(
                    f"<p><b>LPI / EMSEC Reverse-Isolation Audit:</b> "
                    f"Worst Emission={worst_lpi} (Limit={lpi_result.max_lpi_dbm:+.1f} dBm) | "
                    f"Emitters Checked={len(lpi_result.emissions)} | "
                    f"OOB S12 Clamped={'YES' if clamped_any else 'NO'}{uneval_note}</p>"
                )
        if cosite_result is not None:
            parts.append(
                f"<p><b>Co-Site Profile ({html.escape(cosite_result.profile_name)}):</b> "
                f"Survivable={'YES' if cosite_result.survivable else 'NO'} | "
                f"POI Loss={cosite_result.poi_loss_frac * 100:.2f}% | "
                f"Blind Duty Cycle={cosite_result.blind_duty_cycle * 100:.2f}% | "
                f"TX Spurs={len(cosite_result.tx_harmonic_spurs)} | "
                f"RX Harmonics={len(cosite_result.rx_harmonic_spurs)} | "
                f"OOB IMD={len(cosite_result.oob_imd_products)}</p>"
            )
        if coherence_result is not None:
            finite_amb = (
                coherence_result.ambiguity_margin_deg[np.isfinite(coherence_result.ambiguity_margin_deg)]
                if coherence_result.ambiguity_margin_deg.size > 0
                else np.array([], dtype=float)
            )
            amb_margin_min = float(np.min(finite_amb)) if finite_amb.size > 0 else float("nan")
            two_el_ambig = any(w.code == "DF_TWO_ELEMENT_SPATIAL_AMBIGUITY" for w in coherence_result.warnings)
            amb_hazard = bool(np.isfinite(amb_margin_min) and amb_margin_min < 0.0) or any(
                w.code in ("DF_AMBIGUITY_JUMP_HAZARD", "DF_AMBIGUITY_JUMP_RISK") for w in coherence_result.warnings
            )
            amb_txt = (
                "Unresolvable (2-el, d > λ/2)"
                if two_el_ambig and not np.isfinite(amb_margin_min)
                else (f"{amb_margin_min:+.2f} deg" if np.isfinite(amb_margin_min) else "n/a")
            )
            parts.append(
                f"<p><b>Coherence Array ({html.escape(coherence_result.array_id)}):</b> "
                f"Max Total RMS AOA Error={float(np.nanmax(coherence_result.aoa_total_rms_deg)):.3f} deg | "
                f"Calibrated RX Floor={float(np.nanmax(coherence_result.aoa_rx_calibrated_deg)):.3f} deg | "
                f"Min Ambiguity Margin={html.escape(amb_txt)} | "
                f"Correlative Ambiguity Hazard={'YES' if (amb_hazard or two_el_ambig) else 'NO'}</p>"
            )
        parts.append("</div>")

    parts.extend(["</div>", "</body>", "</html>"])
    html_text = "\n".join(parts)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_text, encoding="utf-8")
    return html_text
