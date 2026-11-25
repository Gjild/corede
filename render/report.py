"""Zero-dependency, print-to-PDF-ready HTML/CSS PDR/CDR proof package generator (Phase 4).

Implements SPEC_v10 Section 3.8 with strict Review-2 decision-boundary integrity:
- 100% self-contained single HTML5 file with embedded CSS (`@media print`, `@page`)
  and zero external CDN `<script>` or `<link>` dependencies.
- Validates EVERY caller-supplied precomputed result (`cascade_result`, `mc_result`,
  `tornado_result`, `rail_rollup`, `cosite_result`, `coherence_result`) against a
  canonical `EvaluationIdentity` (covering chain parameters, tolerances, RBW/SNR,
  grid, temperature corners, conservatism, and referenced `.s2p`/CSV file digests).
- Uses the unified `engine.compliance.evaluate_compliance` evaluator so condition
  mismatches, out-of-coverage extrapolation, partial coverage, and unevaluated
  requirements are surfaced consistently across engine, UI, and report.
- Reports parameter-level provenance (separating measured S-params from unmeasured
  ratings and flagging bundled synthetic demo data) and explicit Monte Carlo yield
  provenance (uncertainty regime, sample count, corners, dependence assumption,
  checked criteria, and 95% empirical failure-rate upper bound).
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
from engine.cascade import CascadeResult, LPIAuditResult, evaluate_cascade
from engine.coherence import CoherenceResult
from engine.compare import EVBDiffResult
from engine.compliance import (
    ComplianceStatus,
    evaluate_compliance,
    resolve_mc_spec_limits,
    validate_spec_limits,
)
from engine.cosite import CoSiteResult
from engine.identity import (
    EvaluationIdentity,
    build_evaluation_identity,
    resolve_eval_temp_corners,
)
from engine.models import AuditWarning, Chain, ConservatismConfig, Fidelity, RequirementSpec
from engine.montecarlo import MonteCarloResult, TornadoResult, run_monte_carlo, run_oat_tornado
from engine.spurs import SpurPlanResult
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


def generate_pdr_cdr_report(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    title: str | None = None,
    spec: RequirementSpec | None = None,
    spec_limits: dict[str, float] | None = None,
    conservatism: ConservatismConfig | None = None,
    temp_c: float | None = None,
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
    allow_alternate_phase3_scenarios: bool = False,
    enforce_spec_conditions: bool = False,
    max_blocker_dbm: float = -30.0,
    output_path: Path | str | None = None,
) -> str:
    """Generate a 100% self-contained, offline print-to-PDF HTML5 PDR/CDR proof package."""
    freqs = np.asarray(freqs_hz, dtype=float)
    validated_overrides = validate_spec_limits(spec_limits)
    eff_mc_limits = resolve_mc_spec_limits(spec, validated_overrides)

    # Resolve canonical report EvaluationContext (single owner for temp corners & linearity)
    cfg = conservatism or ConservatismConfig.nominal()
    eff_temps = resolve_eval_temp_corners(temp_c=temp_c, conservatism=cfg)
    expected_id = build_evaluation_identity(
        kind="cascade",
        chain=chain,
        freqs_hz=freqs,
        temp_c=temp_c,
        temp_corners=eff_temps,
        linearity_mode=cfg.linearity_mode,
        conservatism=cfg,
        p_avail_s_dbm=max_blocker_dbm,
    )

    if cascade_result is not None:
        _check_identity_match("cascade_result", cascade_result.eval_identity, expected_id)
        casc = cascade_result
    else:
        casc = evaluate_cascade(
            chain,
            freqs,
            p_avail_s_dbm=max_blocker_dbm,
            linearity_mode=cfg.linearity_mode,
            temp_c=temp_c,
            pulse_width_s=spec.pulse_width_s if (spec is not None and spec.is_pulsed_elint) else None,
            pd=(spec.pd or 0.9) if spec is not None else 0.9,
            pfa=(spec.pfa or 1e-6) if spec is not None else 1e-6,
            n_pulses=(spec.n_pulses or 1) if spec is not None else 1,
            conservatism=cfg,
        )

    if budget_result is None and spec is not None:
        budget_result = compute_budget(spec, antenna=chain.antenna, adc=chain.adc, max_blocker_dbm=max_blocker_dbm)

    if rail_rollup is not None:
        _check_identity_match(
            "rail_rollup",
            rail_rollup.eval_identity,
            expected_id,
            require_freqs=False,
            require_temps=False,
            require_conservatism=False,
        )
        rollup = rail_rollup
    else:
        rollup = compute_supply_rail_rollup(chain)

    if tornado_result is not None:
        _check_identity_match(
            "tornado_result",
            tornado_result.eval_identity,
            expected_id,
            require_conservatism=(conservatism is not None),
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
        if cs_id.freqs_digest != expected_id.freqs_digest or cs_id.temp_corners_c != expected_id.temp_corners_c:
            if not allow_alternate_phase3_scenarios:
                raise ValueError(
                    f"Precomputed cosite_result grid/temp identity ({cs_id.short_id}, T={cs_id.temp_corners_c}) "
                    f"does not match primary report ({expected_id.short_id}, T={expected_id.temp_corners_c})."
                )
        if cs_id.chain_digest != expected_id.chain_digest:
            if not allow_alternate_phase3_scenarios:
                raise ValueError(
                    f"Precomputed cosite_result chain identity ({cs_id.chain_digest[:12]}) does not match "
                    f"primary chain ({expected_id.chain_digest[:12]}). Pass allow_alternate_phase3_scenarios=True "
                    "to include an explicitly labeled alternate scenario."
                )
            phase3_scenario_notes.append(
                f"Co-Site scenario '{cosite_result.profile_name}' evaluated on alternate chain variant "
                f"(id={cs_id.short_id}, T={cs_id.temp_corners_c}C vs primary id={expected_id.short_id})."
            )
        else:
            phase3_scenario_notes.append(
                f"Co-Site scenario '{cosite_result.profile_name}' matched primary chain (id={cs_id.short_id})."
            )

    if coherence_result is not None:
        coh_id = coherence_result.eval_identity
        if coh_id is None:
            raise ValueError("Precomputed coherence_result is missing an EvaluationIdentity.")
        if coh_id.freqs_digest != expected_id.freqs_digest or coh_id.temp_corners_c != expected_id.temp_corners_c:
            if not allow_alternate_phase3_scenarios:
                raise ValueError(
                    f"Precomputed coherence_result grid/temp identity ({coh_id.short_id}, T={coh_id.temp_corners_c}) "
                    f"does not match primary report ({expected_id.short_id}, T={expected_id.temp_corners_c})."
                )
        if coh_id.chain_digest != expected_id.chain_digest:
            if not allow_alternate_phase3_scenarios:
                raise ValueError(
                    f"Precomputed coherence_result base-chain identity ({coh_id.chain_digest[:12]}) does not match "
                    f"primary chain ({expected_id.chain_digest[:12]}). Pass allow_alternate_phase3_scenarios=True "
                    "to include an explicitly labeled alternate scenario."
                )
            phase3_scenario_notes.append(
                f"Coherence array '{coherence_result.array_id}' evaluated on alternate channel-array chain "
                f"(id={coh_id.short_id}, T={coh_id.temp_corners_c}C vs primary id={expected_id.short_id})."
            )
        else:
            phase3_scenario_notes.append(
                f"Coherence array '{coherence_result.array_id}' matched primary chain (id={coh_id.short_id})."
            )

    # Unified compliance evaluation shared with headless API and UI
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
    )

    ref_idx = min(freqs.size // 2, freqs.size - 1)
    rep_title = title or f"PDR / CDR RF Receiver Proof Package — {chain.name}"
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Fidelity summary counts + synthetic demo detection
    fid_counts = {f.value: 0 for f in Fidelity}
    synthetic_stages: list[str] = []
    for st in chain.stages:
        fid_counts[st.fidelity.value] = fid_counts.get(st.fidelity.value, 0) + 1
        if st.data_origin == "synthetic_demo" or any(p.is_synthetic for p in st.param_provenance.values()):
            synthetic_stages.append(st.id)

    # Collect unique AuditWarnings across all evaluated artifacts
    all_warnings: list[AuditWarning] = [*casc.warnings, *compliance.warnings, *rollup.warnings, *mc.warnings]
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
        f'| Temp: {html.escape(temps_label)}</div></div>',
        f'<div class="header-meta">Generated: {html.escape(timestamp)}<br>'
        f'Conservatism: <b>{html.escape(cfg.preset_name)}</b> | Eval ID: <code>{html.escape(expected_id.short_id)}</code></div>',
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
        f'<code>{html.escape(expected_id.core_fingerprint[:16])}</code> | '
        f'Chain Digest: <code>{html.escape(expected_id.chain_digest[:12])}</code> | '
        f'Grid Digest: <code>{html.escape(expected_id.freqs_digest[:12])}</code> | '
        f'Evaluated Temps: <b>{html.escape(temps_label)}</b> | '
        f'Referenced Artifacts: <code>{html.escape(stamps_summary)}</code></div>'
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
    if compliance.rows:
        rows_c = []
        for row in compliance.rows:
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
        parts.append(
            "<table><thead><tr><th>Metric</th><th>Spec Limit</th><th>Conditions (Eval / Req)</th>"
            "<th>Nominal</th><th>Worst 3-Sigma</th><th>Nominal Margin</th><th>MC Yield</th>"
            "<th>Coverage &amp; Evidence</th><th>Status</th></tr></thead>"
            f"<tbody>{''.join(rows_c)}</tbody></table>"
        )
    else:
        parts.append("<p><em>No explicit spec or spec_limits provided; showing Monte Carlo statistical envelope below.</em></p>")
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
            "<table style='margin-top:10px;'><thead><tr><th>Severity</th><th>Code</th><th>Stage</th><th>Diagnostic Message</th></tr></thead>"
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

    # 10. Optional Co-Site & Multi-Channel Coherence Summary
    if cosite_result is not None or coherence_result is not None:
        parts.append('<div class="section">')
        parts.append("<h2>10. Co-Site EW Survivability &amp; Multi-Channel Coherence Summary</h2>")
        if phase3_scenario_notes:
            parts.append(
                '<div class="callout-info"><b>Scenario Identity:</b> '
                + " | ".join(html.escape(n) for n in phase3_scenario_notes)
                + "</div>"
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
            amb_margin_min = (
                float(np.nanmin(coherence_result.ambiguity_margin_deg))
                if coherence_result.ambiguity_margin_deg.size > 0
                else float("nan")
            )
            amb_hazard = bool(np.isfinite(amb_margin_min) and amb_margin_min < 0.0) or any(
                w.code == "DF_AMBIGUITY_JUMP_HAZARD" for w in coherence_result.warnings
            )
            parts.append(
                f"<p><b>Coherence Array ({html.escape(coherence_result.array_id)}):</b> "
                f"Max Total RMS AOA Error={float(np.nanmax(coherence_result.aoa_total_rms_deg)):.3f} deg | "
                f"Calibrated RX Floor={float(np.nanmax(coherence_result.aoa_rx_calibrated_deg)):.3f} deg | "
                f"Min Ambiguity Margin={amb_margin_min:+.2f} deg | "
                f"Correlative Ambiguity Hazard={'YES' if amb_hazard else 'NO'}</p>"
            )
        parts.append("</div>")

    parts.extend(["</div>", "</body>", "</html>"])
    html_text = "\n".join(parts)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html_text, encoding="utf-8")
    return html_text
