"""Zero-dependency, print-to-PDF-ready HTML/CSS PDR/CDR proof package generator (Phase 4).

Implements SPEC_v10 Section 3.8:
- 100% self-contained single HTML5 file with embedded CSS (`@media print`, `@page`)
  and zero external CDN `<script>` or `<link>` dependencies.
- Embeds Requirements Compliance Matrix, Conservatism Assumptions, Band-Indexed
  Budget Summary, Fidelity & AuditWarning Rollup, OAT Tornado Risk Register with
  inline SVG bars, Monte Carlo 3-sigma & Yield Table, Supply-Rail Power-Tree Table,
  pure-Python System/Active-Path SVG diagrams, Stage Power & Bottleneck Table with
  inline SVG RF Level Ladder summary, Before vs. After EVB Characterization Diff,
  and optional Co-Site EW & Multi-Channel Coherence sections.
- Zero NiceGUI imports.
"""

from __future__ import annotations

import datetime
import html
import math
from pathlib import Path
from typing import Any

import numpy as np

from engine.budget import SupplyRailRollup, SystemBudget, compute_budget, compute_supply_rail_rollup
from engine.cascade import CascadeResult, evaluate_cascade
from engine.coherence import CoherenceResult
from engine.compare import EVBDiffResult
from engine.cosite import CoSiteResult
from engine.models import AuditWarning, Chain, ConservatismConfig, Fidelity, RequirementSpec
from engine.montecarlo import MonteCarloResult, TornadoResult, run_monte_carlo, run_oat_tornado
from render.diagram import render_chain_svg
from render.system_diagram import render_system_svg
from render.tables import (
    build_stage_table,
    format_stage_table_html,
    format_supply_rail_table_html,
)

_REPORT_CSS = """
@page { size: letter landscape; margin: 12mm; }
@media print {
  body { background: #fff !important; color: #0f172a !important; font-size: 9pt; }
  .section { break-inside: avoid; box-shadow: none !important; border: 1px solid #cbd5e1 !important; }
  .no-print { display: none !important; }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: #f8fafc; color: #0f172a; margin: 0; padding: 20px; line-height: 1.45;
}
.container { max-width: 1380px; margin: 0 auto; }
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
th, td { border: 1px solid #cbd5e1; padding: 5px 8px; text-align: left; }
th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
tr.row-total td { font-weight: 700; background: #f1f5f9; }
tr.row-overcurrent td { background: #fef2f2; color: #991b1b; font-weight: 600; }
.badge {
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700;
}
.badge-pass { background: #dcfce7; color: #166534; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.badge-info { background: #dbeafe; color: #1e40af; }
.badge-warning { background: #fef3c7; color: #92400e; }
.badge-critical { background: #fee2e2; color: #991b1b; }
.svg-wrap { overflow-x: auto; padding: 6px 0; }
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


def _inline_level_ladder_svg(chain: Chain, casc: CascadeResult, *, freq_idx: int, max_blocker_dbm: float) -> str:
    """Render a compact pure-Python inline SVG RF Level Ladder summary across stages."""
    n = len(chain.stages)
    if n == 0:
        return ""
    width = 860
    height = 220
    pad_l, pad_r, pad_t, pad_b = 55, 25, 22, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    labels = [st.id for st in chain.stages] + ["Load"]
    gt_nodes = list(casc.g_t_cum_to_stage[:, freq_idx]) + [casc.g_t_tot[freq_idx]]
    mds_ant = float(casc.mds_rbw_dbm[freq_idx])
    if (
        bool(casc.oscillation_hazard_mask[freq_idx])
        or not math.isfinite(mds_ant)
        or any((not math.isfinite(float(g))) or float(g) <= 0.0 for g in gt_nodes)
    ):
        return "<p><em>Level ladder suppressed: oscillation hazard or non-finite cascade result at reference frequency.</em></p>"
    gt_db = [10.0 * math.log10(max(float(g), 1e-30)) for g in gt_nodes]
    sig_pts = [mds_ant + g for g in gt_db]
    blk_pts = [max_blocker_dbm + g for g in gt_db]
    y_min = min(min(sig_pts), -125.0) - 5.0
    y_max = max(max(blk_pts), 15.0) + 5.0

    def _xy(idx: int, dbm: float) -> tuple[float, float]:
        x = pad_l + (idx / max(len(labels) - 1, 1)) * plot_w
        y = pad_t + (y_max - dbm) / max(y_max - y_min, 1.0) * plot_h
        return x, y

    sig_poly = " ".join(f"{_xy(i, v)[0]:.1f},{_xy(i, v)[1]:.1f}" for i, v in enumerate(sig_pts))
    blk_poly = " ".join(f"{_xy(i, v)[0]:.1f},{_xy(i, v)[1]:.1f}" for i, v in enumerate(blk_pts))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="max-width:100%;height:auto;">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1"/>',
        f'<polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{sig_poly}"/>',
        f'<polyline fill="none" stroke="#ea580c" stroke-width="2.5" points="{blk_poly}"/>',
        f'<text x="{pad_l + 6}" y="{pad_t + 14}" font-size="10" fill="#ea580c" font-weight="700">Max Blocker Envelope (dBm)</text>',
        f'<text x="{pad_l + 190}" y="{pad_t + 14}" font-size="10" fill="#16a34a" font-weight="700">Signal MDS Envelope (dBm)</text>',
    ]
    for i, lbl in enumerate(labels):
        x, ys = _xy(i, sig_pts[i])
        _, yb = _xy(i, blk_pts[i])
        lines.append(f'<circle cx="{x:.1f}" cy="{ys:.1f}" r="3.5" fill="#16a34a"/>')
        lines.append(f'<circle cx="{x:.1f}" cy="{yb:.1f}" r="3.5" fill="#ea580c"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{height - 16}" font-size="10" text-anchor="middle" fill="#334155">{html.escape(lbl)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def resolve_report_spec_limits(
    spec: RequirementSpec | None,
    spec_limits: dict[str, float] | None = None,
) -> dict[str, float]:
    """Resolve effective report/MC compliance limits from ``RequirementSpec`` plus overrides."""
    eff: dict[str, float] = {}
    if spec is not None:
        if spec.target_mds_dbm is not None:
            eff["MDS"] = float(spec.target_mds_dbm)
        eff["SFDR3"] = float(spec.sfdr3_db)
    if spec_limits:
        for k, v in spec_limits.items():
            eff[str(k)] = float(v)
    return eff


def _validate_precomputed_mc_result(
    chain: Chain,
    freqs: np.ndarray,
    casc: CascadeResult,
    mc: MonteCarloResult,
    *,
    strict_linearity: bool,
) -> None:
    """Validate that a caller-supplied ``mc_result`` matches ``(chain, freqs, casc)``."""
    if mc.chain_name != chain.name:
        raise ValueError(
            f"Precomputed mc_result chain_name='{mc.chain_name}' does not match chain.name='{chain.name}'."
        )
    mc_freqs = np.asarray(mc.freqs_hz, dtype=float)
    if mc_freqs.shape != freqs.shape or not np.allclose(mc_freqs, freqs, rtol=1e-9, atol=1e-3):
        raise ValueError("Precomputed mc_result frequency grid does not match report freqs_hz.")

    has_osc = bool(np.any(casc.oscillation_hazard_mask))
    check_map: list[tuple[str, float]] = [
        ("NF_IEEE", float("nan") if has_osc else float(np.max(casc.nf_ieee_db))),
        ("G_T", float("nan") if has_osc else float(np.min(casc.g_t_tot_db))),
        ("MDS", float("nan") if has_osc else float(np.max(casc.mds_rbw_dbm))),
    ]
    if strict_linearity:
        check_map.extend(
            [
                ("IIP3", float("nan") if has_osc else float(np.min(casc.iip3_dbm))),
                ("SFDR3", float("nan") if has_osc else float(np.min(casc.sfdr3_thermal_db))),
            ]
        )

    for metric, casc_val in check_map:
        dist = mc.distributions.get(metric)
        if dist is None:
            continue
        mc_val = float(dist.nominal)
        if math.isfinite(casc_val) != math.isfinite(mc_val):
            raise ValueError(
                f"Precomputed mc_result is stale for {metric}: nominal={mc_val} vs cascade={casc_val}."
            )
        if math.isfinite(casc_val) and abs(mc_val - casc_val) > 1e-2:
            raise ValueError(
                f"Precomputed mc_result is stale for {metric}: nominal={mc_val:.4f} vs cascade={casc_val:.4f}."
            )


def generate_pdr_cdr_report(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    title: str | None = None,
    spec: RequirementSpec | None = None,
    spec_limits: dict[str, float] | None = None,
    conservatism: ConservatismConfig | None = None,
    cascade_result: CascadeResult | None = None,
    budget_result: SystemBudget | None = None,
    mc_result: MonteCarloResult | None = None,
    tornado_result: TornadoResult | None = None,
    rail_rollup: SupplyRailRollup | None = None,
    evb_diff: EVBDiffResult | None = None,
    cosite_result: CoSiteResult | None = None,
    coherence_result: CoherenceResult | None = None,
    max_blocker_dbm: float = -30.0,
    output_path: Path | str | None = None,
) -> str:
    """Generate a 100% self-contained, offline print-to-PDF HTML5 PDR/CDR proof package."""
    freqs = np.asarray(freqs_hz, dtype=float)
    cfg = conservatism or ConservatismConfig.nominal()
    casc = cascade_result or evaluate_cascade(
        chain, freqs, p_avail_s_dbm=max_blocker_dbm, linearity_mode=cfg.linearity_mode, conservatism=cfg
    )
    if budget_result is None and spec is not None:
        budget_result = compute_budget(spec, antenna=chain.antenna, adc=chain.adc, max_blocker_dbm=max_blocker_dbm)
    rollup = rail_rollup or compute_supply_rail_rollup(chain)
    tornado = tornado_result or run_oat_tornado(chain, freqs, target_metric="NF_IEEE", conservatism=cfg)
    eff_limits = resolve_report_spec_limits(spec, spec_limits)
    if mc_result is not None:
        _validate_precomputed_mc_result(
            chain,
            freqs,
            casc,
            mc_result,
            strict_linearity=(conservatism is not None),
        )
        mc = mc_result
    else:
        mc = run_monte_carlo(
            chain,
            freqs,
            n_trials=200,
            conservatism=cfg,
            spec_limits=eff_limits or None,
            use_fidelity_defaults=False,
        )

    ref_idx = min(freqs.size // 2, freqs.size - 1)
    rep_title = title or f"PDR / CDR RF Receiver Proof Package — {chain.name}"
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 1. Fidelity summary counts
    fid_counts = {f.value: 0 for f in Fidelity}
    for st in chain.stages:
        fid_counts[st.fidelity.value] = fid_counts.get(st.fidelity.value, 0) + 1

    # Collect unique AuditWarnings
    all_warnings: list[AuditWarning] = [*casc.warnings, *rollup.warnings, *mc.warnings]
    if cosite_result is not None:
        all_warnings.extend(cosite_result.warnings)
    if coherence_result is not None:
        all_warnings.extend(coherence_result.warnings)
    seen_w: set[tuple[str, str | None, str]] = set()
    uniq_warnings: list[AuditWarning] = []
    for w in all_warnings:
        sig = (w.code, w.stage_id, w.message)
        if sig not in seen_w:
            seen_w.add(sig)
            uniq_warnings.append(w)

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
        f'| RBW: {chain.rbw_hz/1e3:.1f} kHz | RTBW: {chain.rtbw_hz/1e6:.1f} MHz</div></div>',
        f'<div class="header-meta">Generated: {html.escape(timestamp)}<br>'
        f'Conservatism Preset: <b>{html.escape(cfg.preset_name)}</b></div>',
        "</div>",
    ]

    # Conservatism & KPI Overview Section
    has_osc = bool(np.any(casc.oscillation_hazard_mask))

    def _fmt_kpi(arr: np.ndarray, fn: Any, unit: str) -> str:
        if has_osc:
            return "INVALID (OSC)"
        val = float(fn(arr))
        return f"{val:.2f} {unit}" if math.isfinite(val) else "INVALID (NaN)"

    parts.append('<div class="section">')
    parts.append("<h2>1. Executive KPIs &amp; Active Conservatism Assumptions</h2>")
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
    parts.append(
        "<table><thead><tr><th>Temp Corner</th><th>Linearity Mode</th><th>PCB Iso Floor</th>"
        "<th>Active Mismatch NF Penalty</th><th>Worst VSWR Phase</th><th>Filter Stopband Cap</th>"
        "<th>Sigma Multiplier</th></tr></thead><tbody><tr>"
        f"<td>{html.escape(cfg.temp_corner)} ({cfg.temp_min_c:.0f}/{cfg.temp_nom_c:.0f}/{cfg.temp_max_c:.0f} C)</td>"
        f"<td>{html.escape(cfg.linearity_mode)}</td>"
        f"<td>{cfg.pcb_isolation_floor_db:.1f} dB</td>"
        f"<td>+{cfg.active_mismatch_nf_penalty_db:.2f} dB</td>"
        f"<td>{'YES' if cfg.worst_case_vswr_phase else 'NO'}</td>"
        f"<td>{f'{cfg.filter_stopband_floor_db:.1f} dB' if cfg.filter_stopband_floor_db is not None else 'None'}</td>"
        f"<td>{cfg.sigma_multiplier:.2f}x</td>"
        "</tr></tbody></table></div>"
    )

    # 2. Requirements Compliance Matrix
    parts.append('<div class="section">')
    parts.append("<h2>2. Requirements Compliance &amp; Monte Carlo Yield Matrix</h2>")
    if eff_limits:
        rows_c = []
        for metric, limit in eff_limits.items():
            dist = mc.distributions.get(metric)
            if dist is None:
                continue
            upper = metric in ("NF_IEEE", "T_sys", "MDS")
            margin_unit = "dB" if dist.unit in ("dB", "dBm") else dist.unit
            worst_3sig = dist.plus_3sigma if upper else dist.minus_3sigma
            nom_valid = (not has_osc) and math.isfinite(dist.nominal)
            if not nom_valid:
                badge = '<span class="badge badge-critical">INVALID</span>'
                nom_txt = "INVALID"
                w3_txt = f"{worst_3sig:.2f} {html.escape(dist.unit)}" if math.isfinite(worst_3sig) else "INVALID"
                mgn_txt = "INVALID"
            else:
                passed = (dist.nominal <= limit) if upper else (dist.nominal >= limit)
                margin = (limit - dist.nominal) if upper else (dist.nominal - limit)
                badge = (
                    '<span class="badge badge-pass">PASS</span>'
                    if passed
                    else '<span class="badge badge-fail">FAIL</span>'
                )
                nom_txt = f"{dist.nominal:.2f} {html.escape(dist.unit)}"
                w3_txt = f"{worst_3sig:.2f} {html.escape(dist.unit)}" if math.isfinite(worst_3sig) else "INVALID"
                mgn_txt = f"{margin:+.2f} {html.escape(margin_unit)}"

            eff_yield: float | None
            if (
                dist.yield_pct is not None
                and dist.spec_limit is not None
                and math.isclose(dist.spec_limit, limit, rel_tol=1e-9, abs_tol=1e-9)
            ):
                eff_yield = float(dist.yield_pct)
            elif dist.samples is not None and dist.samples.size > 0:
                s = np.asarray(dist.samples, dtype=float)
                finite = np.isfinite(s)
                ok = finite & ((s <= limit) if upper else (s >= limit))
                eff_yield = float(np.mean(ok) * 100.0)
            else:
                eff_yield = None
            y_txt = f"{eff_yield:.1f}%" if eff_yield is not None else "N/A (no samples)"

            rows_c.append(
                f"<tr><td>{html.escape(metric)}</td><td>{'<=' if upper else '>='} {limit:.2f} {html.escape(dist.unit)}</td>"
                f"<td>{nom_txt}</td>"
                f"<td>{w3_txt}</td>"
                f"<td>{mgn_txt}</td><td>{y_txt}</td><td>{badge}</td></tr>"
            )
        parts.append(
            "<table><thead><tr><th>Metric</th><th>Spec Limit</th><th>Nominal</th>"
            "<th>Worst 3-Sigma</th><th>Nominal Margin</th><th>MC Yield</th><th>Nominal Status</th></tr></thead>"
            f"<tbody>{''.join(rows_c)}</tbody></table>"
        )
    else:
        parts.append("<p><em>No explicit spec_limits provided; showing Monte Carlo statistical envelope below.</em></p>")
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

    # 4. Fidelity & AuditWarning Rollup
    parts.append('<div class="section">')
    parts.append("<h2>4. Model Fidelity &amp; Solver AuditWarning Rollup</h2>")
    parts.append(
        "<p>Stage fidelity distribution: "
        + " | ".join(f"<b>{html.escape(k)}</b>: {v}" for k, v in fid_counts.items())
        + "</p>"
    )
    if uniq_warnings:
        w_rows = []
        for w in uniq_warnings:
            sev = w.severity.value.lower()
            badge_cls = "badge-critical" if sev == "critical" else ("badge-warning" if sev == "warning" else "badge-info")
            w_rows.append(
                f'<tr><td><span class="badge {badge_cls}">{html.escape(w.severity.value.upper())}</span></td>'
                f"<td><code>{html.escape(w.code)}</code></td>"
                f"<td>{html.escape(w.stage_id or '-')}</td>"
                f"<td>{html.escape(w.message)}</td></tr>"
            )
        parts.append(
            "<table><thead><tr><th>Severity</th><th>Code</th><th>Stage</th><th>Diagnostic Message</th></tr></thead>"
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

    # 6. Monte Carlo Statistical 3-Sigma & Yield Table
    parts.append('<div class="section">')
    parts.append(
        f"<h2>6. Vectorized Monte Carlo Statistical Verification (N={mc.n_trials}, seed={mc.seed}, Linear-Domain Aggregation)</h2>"
    )
    overall_y_str = f" | Overall Yield: <b>{mc.overall_yield_pct:.1f}%</b>" if mc.overall_yield_pct is not None else ""
    parts.append(
        f"<p>Valid trials: <b>{mc.n_valid_trials}/{mc.n_trials}</b> | "
        f"Invalid trials: <b>{mc.n_invalid_trials}</b> "
        f"(Oscillation hazard trials: <b>{mc.n_oscillation_hazard_trials}</b>){overall_y_str}</p>"
    )

    def _fmt_stat(val: float) -> str:
        return f"{val:.2f}" if math.isfinite(val) else "NaN"

    mc_rows = []
    for mname, d in mc.distributions.items():
        mc_rows.append(
            f"<tr><td>{html.escape(mname)}</td><td>{html.escape(d.unit)}</td><td>{_fmt_stat(d.nominal)}</td>"
            f"<td>{_fmt_stat(d.mean)}</td><td>{_fmt_stat(d.std)}</td><td>{_fmt_stat(d.p05)}</td><td>{_fmt_stat(d.p50)}</td>"
            f"<td>{_fmt_stat(d.p95)}</td><td>{_fmt_stat(d.minus_3sigma)}</td><td>{_fmt_stat(d.plus_3sigma)}</td>"
            f"<td>{d.n_invalid_trials}</td>"
            f"<td>{f'{d.yield_pct:.1f}%' if d.yield_pct is not None else '-'}</td></tr>"
        )
    parts.append(
        "<table><thead><tr><th>Metric</th><th>Unit</th><th>Nominal</th><th>Mean (Lin)</th><th>Std</th>"
        "<th>P05</th><th>P50</th><th>P95</th><th>-3 Sigma</th><th>+3 Sigma</th><th>Invalid</th><th>Yield</th></tr></thead>"
        f"<tbody>{''.join(mc_rows)}</tbody></table>"
    )
    parts.append("</div>")

    # 7. Supply-Rail Power-Tree Table
    parts.append('<div class="section">')
    parts.append("<h2>7. DC Supply-Rail Power-Tree &amp; Regulator Loss Rollup</h2>")
    parts.append(format_supply_rail_table_html(rollup))
    parts.append("</div>")

    # 8. Architecture Diagram & Stage Power/Bottleneck Table
    parts.append('<div class="section">')
    parts.append("<h2>8. Receiver Architecture &amp; Stage-by-Stage Level / Bottleneck Audit</h2>")
    try:
        sys_svg = render_system_svg(chain, result=casc, freq_idx=ref_idx)
    except Exception:
        sys_svg = render_chain_svg(chain, result=casc, freq_idx=ref_idx)
    parts.append(f'<div class="svg-wrap">{sys_svg}</div>')
    parts.append(f'<div class="svg-wrap">{_inline_level_ladder_svg(chain, casc, freq_idx=ref_idx, max_blocker_dbm=max_blocker_dbm)}</div>')
    tbl = build_stage_table(chain, casc, freq_idx=ref_idx, max_blocker_dbm=max_blocker_dbm)
    parts.append(f'<div style="overflow-x:auto;">{format_stage_table_html(tbl)}</div>')
    parts.append("</div>")

    # 9. Optional Before vs. After EVB Diff
    if evb_diff is not None:
        parts.append('<div class="section">')
        parts.append(
            f"<h2>9. Hardware Readiness Delta: {html.escape(evb_diff.before_label)} vs. {html.escape(evb_diff.after_label)}</h2>"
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

    # 10. Optional Co-Site & Multi-Channel Coherence Summary
    if cosite_result is not None or coherence_result is not None:
        parts.append('<div class="section">')
        parts.append("<h2>10. Co-Site EW Survivability &amp; Multi-Channel Coherence Summary</h2>")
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
            parts.append(
                f"<p><b>Coherence Array ({html.escape(coherence_result.array_id)}):</b> "
                f"Max Total RMS AOA Error={float(np.nanmax(coherence_result.aoa_total_rms_deg)):.3f} deg | "
                f"Calibrated RX Floor={float(np.nanmax(coherence_result.aoa_rx_calibrated_deg)):.3f} deg | "
                f"Correlative Ambiguity Hazard={'YES' if coherence_result.ambiguity_jump_hazard else 'NO'}</p>"
            )
        parts.append("</div>")

    parts.extend(["</div>", "</body>", "</html>"])
    html_text = "\n".join(parts)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_text, encoding="utf-8")
    return html_text
