"""Deterministic pure-Python Jinja2 SVG active-path diagram generator (Phase 1).

Implements SPEC_v10 Section 3.8:
- Renders the currently selected active RF signal path as a crisp, Git-diffable,
  deterministic SVG horizontal stage strip.
- Shows stage ID, kind, fidelity pill, G_A, NF %, T_sys %, IIP3 %, P1dB margin,
  DC power, Rollett K/mu warning badge, bypassed dashed styling, PASS/MARGIN/FAIL
  border colors, and ID-aligned A/B diff annotations.
- 100% UI-independent (zero nicegui imports, zero external Go/D2 binaries).
"""

from __future__ import annotations

import math
from typing import Any

from jinja2 import Environment, select_autoescape

from corede.engine.cascade import CascadeResult
from corede.engine.compare import ChainDiffResult
from corede.engine.models import Chain, SwitchedBank
from corede.render.tables import build_stage_table

_SVG_TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" width="{{ width }}" height="{{ height }}" viewBox="0 0 {{ width }} {{ height }}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">
  <defs>
    <marker id="active-arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#475569" />
    </marker>
  </defs>
  <rect x="0" y="0" width="{{ width }}" height="{{ height }}" fill="#f8fafc" rx="8" />
  <rect x="12" y="10" width="{{ width - 24 }}" height="{{ header_h }}" fill="#0f172a" rx="6" />
  <text x="24" y="30" fill="#f8fafc" font-size="13" font-weight="bold">{{ title }}</text>
  {% if stacked_header %}
  <text x="24" y="48" fill="#cbd5e1" font-size="11">{{ kpi_summary }}</text>
  {% else %}
  <text x="{{ width - 24 }}" y="34" fill="#cbd5e1" font-size="11" text-anchor="end">{{ kpi_summary }}</text>
  {% endif %}

  {% for edge in edges %}
  <line x1="{{ edge.x1 }}" y1="{{ edge.y }}" x2="{{ edge.x2 }}" y2="{{ edge.y }}" stroke="#475569" stroke-width="2"
        {% if edge.dashed %}stroke-dasharray="4,3"{% endif %} marker-end="url(#active-arrow)" />
  <text x="{{ edge.mid_x }}" y="{{ edge.y - 7 }}" fill="#334155" font-size="10" text-anchor="middle">{{ edge.label }}</text>
  {% endfor %}

  {% for box in boxes %}
  <g>
    <rect x="{{ box.x }}" y="{{ box.y }}" width="{{ box.w }}" height="{{ box.h }}" rx="8"
          fill="{{ box.fill }}" stroke="{{ box.stroke }}" stroke-width="{{ box.stroke_w }}"
          {% if box.dashed %}stroke-dasharray="6,4" opacity="0.72"{% endif %} />
    <rect x="{{ box.x + 8 }}" y="{{ box.y + 8 }}" width="{{ box.w - 16 }}" height="18" rx="4" fill="{{ box.header_fill }}" />
    <text x="{{ box.x + 14 }}" y="{{ box.y + 21 }}" fill="#ffffff" font-size="11" font-weight="bold">{{ box.id }}</text>
    <text x="{{ box.x + box.w - 12 }}" y="{{ box.y + 21 }}" fill="#e2e8f0" font-size="9" text-anchor="end">{{ box.fidelity }}</text>
    <text x="{{ box.x + 12 }}" y="{{ box.y + 42 }}" fill="#334155" font-size="10">{{ box.kind_line }}</text>
    <text x="{{ box.x + 12 }}" y="{{ box.y + 58 }}" fill="#0f172a" font-size="10" font-weight="bold">{{ box.line1 }}</text>
    <text x="{{ box.x + 12 }}" y="{{ box.y + 74 }}" fill="#334155" font-size="10">{{ box.line2 }}</text>
    <text x="{{ box.x + 12 }}" y="{{ box.y + 90 }}" fill="#334155" font-size="10">{{ box.line3 }}</text>
    <text x="{{ box.x + 12 }}" y="{{ box.y + 106 }}" fill="{{ box.status_color }}" font-size="10" font-weight="bold">{{ box.line4 }}</text>
    {% if box.badge %}
    <rect x="{{ box.x + 8 }}" y="{{ box.y + box.h - 24 }}" width="{{ box.w - 16 }}" height="16" rx="4" fill="{{ box.badge_fill }}" />
    <text x="{{ box.x + box.w / 2 }}" y="{{ box.y + box.h - 12 }}" fill="#ffffff" font-size="9" font-weight="bold" text-anchor="middle">{{ box.badge }}</text>
    {% endif %}
  </g>
  {% endfor %}
</svg>
"""

_JINJA_ENV = Environment(autoescape=select_autoescape(enabled_extensions=("svg", "xml", "html"), default=True))


def render_chain_svg(
    chain: Chain,
    result: CascadeResult,
    *,
    freq_idx: int = 0,
    max_blocker_dbm: float = -30.0,
    diff_result: ChainDiffResult | None = None,
    title: str | None = None,
    max_cols: int | None = None,
) -> str:
    """Render deterministic pure-Python SVG diagram of the active RF chain path.

    When ``max_cols`` is provided and the total box count exceeds ``max_cols``,
    the strip wraps cleanly into multiple horizontal rows connected by
    continuation stubs so printed reports stay legible.
    """
    n_freq = result.freqs_rf_hz.size
    if not (0 <= freq_idx < n_freq):
        raise IndexError(f"freq_idx={freq_idx} out of range for {n_freq} frequencies.")

    table = build_stage_table(
        chain,
        result,
        freq_idx=freq_idx,
        max_blocker_dbm=max_blocker_dbm,
        diff_result=diff_result,
    )
    row_by_id = {r.stage_id: r for r in table.rows if r.row_kind == "stage"}

    box_w = 166
    box_h = 142
    gap = 46
    pad_x = 24
    row_gap = 34

    # Build ordered list of (box_spec, incoming_edge_label)
    items: list[tuple[dict[str, Any], str | None]] = []

    # Optional Antenna endcap
    if chain.antenna is not None:
        ant = chain.antenna
        ant_tsys = float(result.t_ant_sig_k[freq_idx])
        items.append(
            (
                {
                    "w": box_w,
                    "h": box_h,
                    "fill": "#ecfeff",
                    "stroke": "#0891b2",
                    "stroke_w": 2,
                    "dashed": False,
                    "header_fill": "#0e7490",
                    "id": ant.id,
                    "fidelity": ant.fidelity.value,
                    "kind_line": f"antenna ({ant.gain_type})",
                    "line1": f"G={ant.gain_db:+.1f} dBi | VSWR={ant.vswr:.2f}",
                    "line2": f"T_ant={ant_tsys:.0f} K",
                    "line3": f"T_sys%={float(result.antenna_t_sys_contrib_pct[freq_idx]):.1f}%",
                    "line4": f"Blk={max_blocker_dbm:.1f} dBm",
                    "status_color": "#0e7490",
                    "badge": "",
                    "badge_fill": "#0e7490",
                },
                None,
            )
        )

    # Stage cards
    eval_f_hz = float(result.freqs_rf_hz[freq_idx])
    for k, st in enumerate(chain.stages):
        r = row_by_id.get(st.id)
        p_in_label = f"{r.p_in_blocker_dbm:+.1f} dBm" if (r and r.p_in_blocker_dbm is not None) else ""

        ga_db = r.g_a_db if (r and r.g_a_db is not None) else float("nan")
        osc_flag = bool(r.oscillation_hazard) if r is not None else bool(result.oscillation_hazard_mask[freq_idx])
        nf_pct_s = f"{r.nf_contrib_pct:.1f}%" if (r and r.nf_contrib_pct is not None) else "-"
        tsys_pct_s = f"{r.t_sys_contrib_pct:.1f}%" if (r and r.t_sys_contrib_pct is not None) else "-"
        iip3_pct_s = f"{r.iip3_contrib_pct:.1f}%" if (r and r.iip3_contrib_pct is not None) else "-"

        p1db_m = r.p1db_margin_db if r else None
        pmax_m = r.p_max_cw_margin_db if r else None
        p1db_tc = r.p1db_corner_c if (r and table.multi_corner) else None
        k_min = None
        for seg_res in result.segment_results:
            if st.id in seg_res.rollett_k_min:
                k_min = seg_res.rollett_k_min[st.id]
                break
        if k_min is None:
            k_min = result.rf_segment_result.rollett_k_min.get(st.id)
            if k_min is None and result.if_segment_result is not None:
                k_min = result.if_segment_result.rollett_k_min.get(st.id)

        # Explicit OSC / FAIL / MARGIN / PASS / LINEAR border status
        if osc_flag or not math.isfinite(ga_db):
            stroke = "#dc2626"
            status_color = "#b91c1c"
        elif (p1db_m is not None and p1db_m < 0.0) or (pmax_m is not None and pmax_m < 0.0):
            stroke = "#dc2626"
            status_color = "#b91c1c"
        elif (p1db_m is not None and p1db_m < 3.0) or (k_min is not None and k_min < 1.0):
            stroke = "#d97706"
            status_color = "#b45309"
        elif p1db_m is None and pmax_m is None:
            stroke = "#475569"
            status_color = "#475569"
        else:
            stroke = "#16a34a"
            status_color = "#15803d"

        badge_parts: list[str] = []
        badge_fill = "#334155"
        if osc_flag or not math.isfinite(ga_db):
            badge_parts.append("OSC/INVALID")
            badge_fill = "#dc2626"
        if r and r.diff_status:
            badge_parts.append(r.diff_status)
            if badge_fill == "#334155":
                badge_fill = "#2563eb"
        if k_min is not None and k_min < 1.0:
            badge_parts.append(f"K={k_min:.2f}<1")
            if badge_fill != "#dc2626":
                badge_fill = "#d97706"

        if osc_flag:
            p1_str = "OSC / INVALID"
        elif p1db_m is not None:
            tc_sfx = f" @{p1db_tc:+.0f}C" if p1db_tc is not None else ""
            p1_str = f"P1dB {p1db_m:+.1f} dB{tc_sfx}"
        else:
            p1_str = "Linear/Passive"
        dc_val = 0.0 if st.bypassed else float(st.effective_dc_power_w())

        kind_desc = st.kind
        if isinstance(st, SwitchedBank) and not st.bypassed:
            act_br = st.select_branch_for_freq(eval_f_hz)
            kind_desc = f"bank:{act_br.branch_id}"
        if st.bypassed:
            kind_desc = f"{kind_desc} [BYP]"

        items.append(
            (
                {
                    "w": box_w,
                    "h": box_h,
                    "fill": "#ffffff" if not st.bypassed else "#f1f5f9",
                    "stroke": stroke,
                    "stroke_w": 2.2,
                    "dashed": st.bypassed,
                    "header_fill": "#1e293b" if not st.is_passive else "#334155",
                    "id": st.id,
                    "fidelity": st.fidelity.value,
                    "kind_line": kind_desc,
                    "line1": f"G_A={ga_db:+.2f} dB" if math.isfinite(ga_db) else "G_A=NaN (OSC)",
                    "line2": f"NF:{nf_pct_s} Tsys:{tsys_pct_s}",
                    "line3": f"IIP3:{iip3_pct_s} | {dc_val:.2f}W",
                    "line4": p1_str,
                    "status_color": status_color,
                    "badge": " | ".join(badge_parts),
                    "badge_fill": badge_fill,
                },
                p_in_label,
            )
        )

    # Optional ADC endcap
    if chain.adc is not None:
        adc = chain.adc
        tot_blk_out = max_blocker_dbm + float(result.g_t_tot_db[freq_idx])
        items.append(
            (
                {
                    "w": box_w,
                    "h": box_h,
                    "fill": "#f5f3ff",
                    "stroke": "#7c3aed",
                    "stroke_w": 2,
                    "dashed": False,
                    "header_fill": "#5b21b6",
                    "id": adc.id,
                    "fidelity": adc.fidelity.value,
                    "kind_line": f"adc (fs={adc.fs_hz / 1e9:.2f} GHz)",
                    "line1": f"NSD={adc.nsd_dbfs_hz:.1f} dBFS/Hz",
                    "line2": f"SFDR={adc.sfdr_db:.1f} dB",
                    "line3": f"Z_in={adc.z_in_diff_ohm:.0f} Ohm | {adc.effective_dc_power_w():.2f}W",
                    "line4": f"Out Blk={tot_blk_out:+.1f} dBm",
                    "status_color": "#5b21b6",
                    "badge": "",
                    "badge_fill": "#5b21b6",
                },
                f"{tot_blk_out:+.1f} dBm",
            )
        )

    freq_mhz = float(result.freqs_rf_hz[freq_idx]) / 1e6
    diag_title = title or f"{chain.name} — Active Signal Path @ {freq_mhz:.2f} MHz"

    tot_row = next(r for r in table.rows if r.row_kind == "total")
    kpi = (
        f"G_T={float(result.g_t_tot_db[freq_idx]):+.2f} dB | "
        f"NF={float(result.nf_ieee_db[freq_idx]):.2f} dB | "
        f"MDS={float(result.mds_rbw_dbm[freq_idx]):.1f} dBm | "
        f"IIP3={float(result.iip3_dbm[freq_idx]):+.1f} dBm | "
        f"SFDR3={float(result.sfdr3_thermal_db[freq_idx]):.1f} dB | "
        f"DC={tot_row.dc_power_w or 0.0:.2f} W"
    )
    if diff_result is not None and diff_result.can_compare_rf_at(float(result.freqs_rf_hz[freq_idx])):
        nf_d = diff_result.summary_deltas["nf_ieee_db"].delta
        iip3_d = diff_result.summary_deltas["iip3_dbm"].delta
        kpi += f"  [dNF={nf_d:+.2f}, dIIP3={iip3_d:+.2f}]"

    eff_cols = max_cols if (max_cols is not None and max_cols >= 2 and len(items) > max_cols) else max(len(items), 1)
    n_rows = math.ceil(len(items) / eff_cols) if items else 1
    wrapped = n_rows > 1
    stub_pad = 38 if wrapped else 0
    row_w = (pad_x + stub_pad) + eff_cols * box_w + max(eff_cols - 1, 0) * gap + (pad_x + stub_pad)
    total_w = max(row_w, 760)
    est_banner_px = int(len(diag_title) * 8.0 + len(kpi) * 6.8 + 80)
    stacked_header = est_banner_px > total_w
    header_h = 54 if stacked_header else 38
    y_top = header_h + 28

    boxes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for idx, (box_spec, edge_lbl) in enumerate(items):
        r_idx = idx // eff_cols
        c_idx = idx % eff_cols
        bx = pad_x + (stub_pad if (wrapped and r_idx > 0) else 0) + c_idx * (box_w + gap)
        by = y_top + r_idx * (box_h + row_gap)
        box_spec["x"] = bx
        box_spec["y"] = by
        boxes.append(box_spec)

        if idx > 0 and edge_lbl is not None:
            if c_idx > 0:
                prev_right = bx - gap
                edges.append(
                    {
                        "x1": prev_right,
                        "x2": bx - 3,
                        "y": by + box_h // 2,
                        "mid_x": (prev_right + bx) / 2.0,
                        "label": edge_lbl,
                        "dashed": False,
                    }
                )
            else:
                # Continuation stubs across wrapped row boundary
                prev_box = boxes[idx - 1]
                prev_y = prev_box["y"] + box_h // 2
                edges.append(
                    {
                        "x1": prev_box["x"] + box_w,
                        "x2": prev_box["x"] + box_w + stub_pad - 4,
                        "y": prev_y,
                        "mid_x": prev_box["x"] + box_w + stub_pad / 2.0,
                        "label": "cont.",
                        "dashed": True,
                    }
                )
                edges.append(
                    {
                        "x1": bx - stub_pad + 4,
                        "x2": bx - 3,
                        "y": by + box_h // 2,
                        "mid_x": bx - stub_pad / 2.0,
                        "label": edge_lbl or "cont.",
                        "dashed": True,
                    }
                )

    total_h = y_top + n_rows * box_h + max(n_rows - 1, 0) * row_gap + 26

    tpl = _JINJA_ENV.from_string(_SVG_TEMPLATE)
    return tpl.render(
        width=total_w,
        height=total_h,
        header_h=header_h,
        stacked_header=stacked_header,
        title=diag_title,
        kpi_summary=kpi,
        boxes=boxes,
        edges=edges,
    )
