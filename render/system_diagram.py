"""Deterministic pure-Python Jinja2 SVG multi-branch system diagram (Phase 2).

Implements SPEC_v10 Section 3.8:
- Compiles directly from SwitchedBank, mast-head/shelter boundary, Mixers,
  Multiplier/Divider LO blocks, Balun, and ADC schemas into a crisp,
  Git-diffable, deterministic system-level SVG block diagram.
- 100% UI-independent (zero nicegui imports, zero external Go/D2 binaries).
"""

from __future__ import annotations

import math
from typing import Any

from jinja2 import Environment, select_autoescape

from engine.cascade import CascadeResult, lin_to_db
from engine.models import (
    Balun,
    BiasTee,
    Chain,
    ChannelArray,
    Divider,
    LOBuffer,
    LOTree,
    Mixer,
    Multiplier,
    SwitchedBank,
    TransmissionLine,
)

_SYS_SVG_TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" width="{{ width }}" height="{{ height }}" viewBox="0 0 {{ width }} {{ height }}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">
  <defs>
    <marker id="{{ rf_marker_id }}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#475569" />
    </marker>
    <marker id="{{ lo_marker_id }}" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#7c3aed" />
    </marker>
  </defs>
  <rect x="0" y="0" width="{{ width }}" height="{{ height }}" fill="#f8fafc" rx="8" />
  <rect x="12" y="10" width="{{ width - 24 }}" height="{{ header_h }}" fill="#0f172a" rx="6" />
  <text x="24" y="30" fill="#f8fafc" font-size="13" font-weight="bold">{{ title }}</text>
  {% if stacked_header %}
  <text x="24" y="48" fill="#cbd5e1" font-size="11">{{ subtitle }}</text>
  {% else %}
  <text x="{{ width - 24 }}" y="34" fill="#cbd5e1" font-size="11" text-anchor="end">{{ subtitle }}</text>
  {% endif %}

  {% for z in zones %}
  <rect x="{{ z.x }}" y="{{ z.y }}" width="{{ z.w }}" height="{{ z.h }}" rx="8"
        fill="{{ z.fill }}" stroke="{{ z.stroke }}" stroke-width="1.5" stroke-dasharray="6,4" />
  <text x="{{ z.x + 10 }}" y="{{ z.y + 18 }}" fill="{{ z.text_fill }}" font-size="11" font-weight="bold">{{ z.label }}</text>
  {% endfor %}

  {% for edge in edges %}
  <line x1="{{ edge.x1 }}" y1="{{ edge.y1 }}" x2="{{ edge.x2 }}" y2="{{ edge.y2 }}"
        stroke="{{ edge.color }}" stroke-width="{{ edge.w }}"
        {% if edge.arrow == 'lo' %}marker-end="url(#{{ lo_marker_id }})"{% elif edge.arrow == 'rf' %}marker-end="url(#{{ rf_marker_id }})"{% endif %} />
  {% if edge.label %}
  <text x="{{ edge.lx }}" y="{{ edge.ly }}" fill="{{ edge.color }}" font-size="9" text-anchor="middle">{{ edge.label }}</text>
  {% endif %}
  {% endfor %}

  {% for note in notes %}
  <text x="{{ note.x }}" y="{{ note.y }}" fill="#64748b" font-size="10" font-weight="bold" text-anchor="middle">{{ note.text }}</text>
  {% endfor %}

  {% for box in boxes %}
  <g>
    <rect x="{{ box.x }}" y="{{ box.y }}" width="{{ box.w }}" height="{{ box.h }}" rx="6"
          fill="{{ box.fill }}" stroke="{{ box.stroke }}" stroke-width="{{ box.stroke_w }}"
          {% if box.dashed %}stroke-dasharray="5,3" opacity="0.75"{% endif %} />
    <rect x="{{ box.x + 5 }}" y="{{ box.y + 5 }}" width="{{ box.w - 10 }}" height="16" rx="3" fill="{{ box.header_fill }}" />
    <text x="{{ box.x + 10 }}" y="{{ box.y + 16 }}" fill="#ffffff" font-size="10" font-weight="bold">{{ box.title }}</text>
    <text x="{{ box.x + 10 }}" y="{{ box.y + 34 }}" fill="#334155" font-size="9">{{ box.line1 }}</text>
    <text x="{{ box.x + 10 }}" y="{{ box.y + 48 }}" fill="#0f172a" font-size="9" font-weight="bold">{{ box.line2 }}</text>
    <text x="{{ box.x + 10 }}" y="{{ box.y + 62 }}" fill="#475569" font-size="9">{{ box.line3 }}</text>
  </g>
  {% endfor %}
</svg>
"""

_SYS_ENV = Environment(autoescape=select_autoescape(enabled_extensions=("svg", "xml", "html"), default=True))


def render_system_svg(
    chain: Chain,
    result: CascadeResult | None = None,
    *,
    freq_idx: int = 0,
    masthead_end_id: str | None = None,
    title: str | None = None,
    channel_array: ChannelArray | None = None,
) -> str:
    """Render deterministic pure-Python SVG multi-branch or multi-channel system diagram."""
    if channel_array is not None:
        return render_multichannel_system_svg(
            channel_array,
            result=result,
            freq_idx=freq_idx,
            title=title,
        )
    f_clamped = min(freq_idx, result.freqs_rf_hz.size - 1) if result is not None else 0
    eval_freq_hz = float(result.freqs_rf_hz[f_clamped]) if result is not None else 1.0e9

    # Detect Mast-Head vs Shelter boundary around long TransmissionLine / BiasTee
    split_idx: int | None = None
    split_inferred = False
    if masthead_end_id is not None:
        split_idx = next((i for i, s in enumerate(chain.stages) if s.id == masthead_end_id), None)
    else:
        for i, st in enumerate(chain.stages):
            if isinstance(st, TransmissionLine) and st.length_m >= 2.0:
                split_idx = i - 1
                split_inferred = True
                break
            if isinstance(st, BiasTee):
                split_idx = i - 1
                split_inferred = True
                break

    boxes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    zones: list[dict[str, Any]] = []

    pad_x = 24
    gap = 34
    box_w = 136
    box_h = 74
    main_y = 140

    max_branches = max(
        (len(st.branches) for st in chain.stages if isinstance(st, SwitchedBank)),
        default=1,
    )
    branch_h = 68
    branch_gap = 12
    bank_span_h = max(box_h, max_branches * (branch_h + branch_gap) - branch_gap)
    main_y = 95 + max(0, (bank_span_h - box_h) // 2)

    curr_x = pad_x
    prev_right: int | None = None
    mast_x_start: int | None = None
    mast_x_end: int | None = None
    shelter_x_start: int | None = None

    def _connect(x1: int, y1: int, x2: int, y2: int, *, color: str = "#475569", label: str = "", arrow: str = "rf") -> None:
        edges.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "color": color,
                "w": 1.8,
                "arrow": arrow,
                "label": label,
                "lx": (x1 + x2) // 2,
                "ly": min(y1, y2) - 5,
            }
        )

    if chain.antenna is not None:
        ant = chain.antenna
        mast_x_start = curr_x - 8
        boxes.append(
            {
                "x": curr_x,
                "y": main_y,
                "w": box_w,
                "h": box_h,
                "fill": "#ecfeff",
                "stroke": "#0891b2",
                "stroke_w": 2.0,
                "dashed": False,
                "header_fill": "#0e7490",
                "title": ant.id,
                "line1": f"ant ({ant.gain_type})",
                "line2": f"G={ant.gain_db:+.1f} dBi",
                "line3": f"VSWR={ant.vswr:.2f}",
            }
        )
        prev_right = curr_x + box_w
        curr_x += box_w + gap

    for idx, st in enumerate(chain.stages):
        if split_idx is not None and idx == split_idx + 1:
            mast_x_end = curr_x - gap // 2
            shelter_x_start = curr_x - 8

        if isinstance(st, SwitchedBank):
            # Render SPnT fan-out parallel branches with width sized to prevent label overflow
            max_br_title = max((len(f"{st.id}:{br.branch_id}") for br in st.branches), default=12)
            inner_br_w = max(box_w + 16, max_br_title * 7 + 20)
            bank_w = inner_br_w + 52
            n_br = len(st.branches)
            br_h = 68
            tot_bh = n_br * br_h + (n_br - 1) * branch_gap
            top_by = main_y + box_h // 2 - tot_bh // 2
            active_br = st.select_branch_for_freq(eval_freq_hz)

            if prev_right is not None:
                _connect(prev_right, main_y + box_h // 2, curr_x - 2, main_y + box_h // 2)

            # Input/Output SPnT vertical buses
            bus_in_x = curr_x + 14
            bus_out_x = curr_x + bank_w - 14
            _connect(curr_x, main_y + box_h // 2, bus_in_x, main_y + box_h // 2, arrow="none")

            for b_i, br in enumerate(sorted(st.branches, key=lambda b: b.f_low_hz)):
                by = top_by + b_i * (br_h + branch_gap)
                mid_y = by + br_h // 2
                is_act = br.branch_id == active_br.branch_id
                _connect(bus_in_x, main_y + box_h // 2, curr_x + 26, mid_y, color="#2563eb" if is_act else "#94a3b8", arrow="none")
                _connect(curr_x + bank_w - 26, mid_y, bus_out_x, main_y + box_h // 2, color="#2563eb" if is_act else "#94a3b8", arrow="none")
                chain_preview = "->".join(sub.id for sub in br.stages[:2])
                if len(br.stages) > 2:
                    chain_preview += f"+{len(br.stages) - 2}"
                line3_txt = chain_preview if chain_preview else (f"Cj={st.c_junc_f*1e15:.0f} fF" if st.c_junc_f else "")
                boxes.append(
                    {
                        "x": curr_x + 26,
                        "y": by,
                        "w": inner_br_w,
                        "h": br_h,
                        "fill": "#eff6ff" if is_act else "#f8fafc",
                        "stroke": "#2563eb" if is_act else "#94a3b8",
                        "stroke_w": 2.2 if is_act else 1.2,
                        "dashed": not is_act,
                        "header_fill": "#1d4ed8" if is_act else "#64748b",
                        "title": f"{st.id}:{br.branch_id}",
                        "line1": f"{br.f_low_hz / 1e9:.2f}-{br.f_high_hz / 1e9:.2f} GHz",
                        "line2": "ACTIVE PATH" if is_act else f"Iso {st.switch_isolation_db:.0f} dB",
                        "line3": line3_txt,
                    }
                )
            prev_right = bus_out_x
            curr_x += bank_w + gap
            continue

        if prev_right is not None:
            _connect(prev_right, main_y + box_h // 2, curr_x - 3, main_y + box_h // 2)

        if mast_x_start is None and split_idx is not None and idx <= split_idx:
            mast_x_start = curr_x - 8
        if shelter_x_start is None and (split_idx is None or idx > split_idx):
            shelter_x_start = curr_x - 8

        # Resolve solved stage gain when result is provided (respects .s2p, gain_delta_db, tempco, bypass)
        ga_solved_db: float | None = None
        if result is not None and idx < result.g_a_stage.shape[0]:
            raw_ga = (
                float(result.g_a_stage_db[idx, f_clamped])
                if result.g_a_stage_db is not None
                else float(lin_to_db(result.g_a_stage[idx, f_clamped]))
            )
            ga_solved_db = raw_ga if math.isfinite(raw_ga) else float("nan")

        byp_tag = " [BYP]" if st.bypassed else ""
        line1 = f"{st.kind}{byp_tag}"
        line2 = (
            f"G_A={ga_solved_db:+.1f} dB"
            if (ga_solved_db is not None and math.isfinite(ga_solved_db))
            else (
                "G_A=NaN (OSC)"
                if ga_solved_db is not None
                else f"Loss={getattr(st, 'insertion_loss_db', 0.0):.1f} dB (nom)"
            )
        )
        line3 = f"VSWR={getattr(st, 'vswr', 1.0):.2f}"
        fill = "#ffffff" if not st.bypassed else "#f1f5f9"
        stroke = "#334155"
        header = "#334155"

        if st.kind == "lna":
            fill, stroke, header = ("#f0fdf4" if not st.bypassed else "#f1f5f9"), "#15803d", "#166534"
            if st.bypassed:
                line2 = f"G_A={ga_solved_db:+.1f} dB" if (ga_solved_db is not None and math.isfinite(ga_solved_db)) else "BYPASSED"
            elif ga_solved_db is not None:
                delta_s = f" (Δ{st.gain_delta_db:+.1f})" if st.gain_delta_db else ""
                line2 = f"G_A={ga_solved_db:+.1f} dB{delta_s}" if math.isfinite(ga_solved_db) else "G_A=NaN (OSC)"
            else:
                eff_nom = float(st.gain_db) + float(st.gain_delta_db or 0.0)
                line2 = f"G={eff_nom:+.1f} dB (nom)"
            line3 = f"NF={st.nf_db:.1f} | IIP3={st.iip3_dbm:.0f}"
        elif isinstance(st, Mixer):
            fill, stroke, header = ("#fff7ed" if not st.bypassed else "#f1f5f9"), "#c2410c", "#9a3412"
            line1 = f"mixer ({st.lo_side}-LO){byp_tag}"
            if ga_solved_db is not None and math.isfinite(ga_solved_db):
                line2 = f"G_A={ga_solved_db:+.1f} dB"
            else:
                line2 = f"Gc={st.conversion_gain_db:+.1f} dB (nom)"
            line3 = f"LO={st.lo_freq_hz / 1e9:.2f} GHz"
            # Draw LO + optional Multiplier injection block below Mixer
            lo_y = main_y + box_h + 44
            _connect(curr_x + box_w // 2, lo_y, curr_x + box_w // 2, main_y + box_h + 3, color="#7c3aed", arrow="lo")
            lo_title = f"{st.id}_LO"
            lo_l1 = f"f_LO={st.lo_freq_hz / 1e9:.2f} GHz"
            lo_l2 = f"x{st.lo_multiplier.factor} Mult" if st.lo_multiplier else "Direct LO"
            lo_l3 = f"{st.lo_drive_nom_dbm:+.0f} dBm"
            boxes.append(
                {
                    "x": curr_x + 4,
                    "y": lo_y,
                    "w": box_w - 8,
                    "h": 68,
                    "fill": "#f5f3ff",
                    "stroke": "#7c3aed",
                    "stroke_w": 1.6,
                    "dashed": False,
                    "header_fill": "#6d28d9",
                    "title": lo_title,
                    "line1": lo_l1,
                    "line2": lo_l2,
                    "line3": lo_l3,
                }
            )
        elif isinstance(st, Balun):
            line2 = f"Nz=1:{st.impedance_ratio_nz:.1f}"
            line3 = f"IL={st.insertion_loss_db:.1f} dB"
        elif st.kind == "dsa":
            line2 = f"Attn={st.attenuation_db:.1f} dB"
        elif isinstance(st, TransmissionLine):
            line2 = f"L={st.length_m:.1f} m"
            line3 = f"Z0={st.z0_line_ohm:.0f} Ohm"

        boxes.append(
            {
                "x": curr_x,
                "y": main_y,
                "w": box_w,
                "h": box_h,
                "fill": fill,
                "stroke": stroke,
                "stroke_w": 1.8,
                "dashed": st.bypassed,
                "header_fill": header,
                "title": st.id,
                "line1": line1,
                "line2": line2,
                "line3": line3,
            }
        )
        prev_right = curr_x + box_w
        curr_x += box_w + gap

    if chain.adc is not None:
        adc = chain.adc
        if prev_right is not None:
            _connect(prev_right, main_y + box_h // 2, curr_x - 3, main_y + box_h // 2)
        boxes.append(
            {
                "x": curr_x,
                "y": main_y,
                "w": box_w + 10,
                "h": box_h,
                "fill": "#f5f3ff",
                "stroke": "#7c3aed",
                "stroke_w": 2.0,
                "dashed": False,
                "header_fill": "#5b21b6",
                "title": adc.id,
                "line1": f"fs={adc.fs_hz / 1e9:.2f} GHz",
                "line2": f"NSD={adc.nsd_dbfs_hz:.0f} dBFS/Hz",
                "line3": f"Z={adc.z_in_diff_ohm:.0f} Ohm | {adc.n_interleave}x",
            }
        )
        curr_x += box_w + 10 + pad_x
    else:
        curr_x = max(curr_x - gap + pad_x, 600)

    total_w = max(curr_x, 820)
    has_mixer = any(isinstance(s, Mixer) and not s.bypassed for s in chain.stages)
    total_h = max(main_y + box_h + (135 if has_mixer else 40), top_by + tot_bh + 35 if any(isinstance(s, SwitchedBank) for s in chain.stages) else 260)

    if split_idx is not None and mast_x_start is not None and mast_x_end is not None and shelter_x_start is not None:
        mast_lbl = "MAST-HEAD ZONE (INFERRED)" if split_inferred else "MAST-HEAD / ANTENNA ZONE"
        zones.append(
            {
                "x": mast_x_start,
                "y": 60,
                "w": max(mast_x_end - mast_x_start, 80),
                "h": total_h - 75,
                "fill": "rgba(14, 165, 233, 0.05)",
                "stroke": "#0284c7",
                "text_fill": "#0369a1",
                "label": mast_lbl,
            }
        )
        zones.append(
            {
                "x": shelter_x_start,
                "y": 60,
                "w": max(total_w - shelter_x_start - 14, 120),
                "h": total_h - 75,
                "fill": "rgba(100, 116, 139, 0.05)",
                "stroke": "#475569",
                "text_fill": "#334155",
                "label": "SHELTER / RECEIVER CHASSIS",
            }
        )
    elif shelter_x_start is not None:
        zones.append(
            {
                "x": max(pad_x - 8, 12),
                "y": 60,
                "w": total_w - 24,
                "h": total_h - 75,
                "fill": "rgba(100, 116, 139, 0.04)",
                "stroke": "#94a3b8",
                "text_fill": "#475569",
                "label": "SYSTEM ARCHITECTURE TOPOLOGY",
            }
        )

    diag_title = title or f"{chain.name} — System Block Diagram"
    mode_tag = "Solved G_A" if result is not None else "Nominal Specs"
    subtitle = f"f_RF={eval_freq_hz / 1e9:.3f} GHz ({mode_tag}) | RTBW={chain.rtbw_hz / 1e6:.1f} MHz | RBW={chain.rbw_hz / 1e3:.1f} kHz"
    est_banner_px = int(len(diag_title) * 8.0 + len(subtitle) * 6.8 + 80)
    stacked_header = est_banner_px > total_w
    header_h = 52 if stacked_header else 38

    return _SYS_ENV.from_string(_SYS_SVG_TEMPLATE).render(
        width=total_w,
        height=total_h + (14 if stacked_header else 0),
        header_h=header_h,
        stacked_header=stacked_header,
        rf_marker_id="sys-rf-arrow",
        lo_marker_id="sys-lo-arrow",
        title=diag_title,
        subtitle=subtitle,
        zones=zones,
        edges=edges,
        notes=[],
        boxes=boxes,
    )


def render_multichannel_system_svg(
    channel_array: ChannelArray,
    *,
    result: CascadeResult | None = None,
    freq_idx: int = 0,
    title: str | None = None,
) -> str:
    """Render deterministic pure-Python SVG showing ChannelArray, LOTree, and CalTree (Phase 3)."""
    chain = channel_array.base_chain
    eval_freq_hz = (
        float(result.freqs_rf_hz[min(freq_idx, result.freqs_rf_hz.size - 1)])
        if result is not None
        else 1.0e9
    )

    boxes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    zones: list[dict[str, Any]] = []

    def _connect(
        x1: int, y1: int, x2: int, y2: int, *, color: str = "#475569", label: str = "", arrow: str = "rf"
    ) -> None:
        edges.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "color": color,
                "w": 1.7,
                "arrow": arrow,
                "label": label,
                "lx": (x1 + x2) // 2,
                "ly": min(y1, y2) - 4,
            }
        )

    n_total_ch = channel_array.n_channels
    has_ellipsis = n_total_ch > 5
    displayed_indices = [0, 1, 2, 3, n_total_ch - 1] if has_ellipsis else list(range(n_total_ch))
    lane_h = 66
    lane_gap = 12
    ellipsis_gap = 22 if has_ellipsis else 0
    top_y = 98
    ch_span_h = len(displayed_indices) * lane_h + (len(displayed_indices) - 1) * lane_gap + ellipsis_gap
    notes: list[dict[str, Any]] = []

    # Column X coordinates
    ant_x = 24
    cal_x = 180
    rf_x = 346
    adc_x = 532
    box_w = 132
    rf_w = 152

    # 1. Antenna array / M->N Switch Matrix box
    ant_mid_y = top_y + ch_span_h // 2 - 36
    is_mux = channel_array.is_time_multiplexed
    boxes.append(
        {
            "x": ant_x,
            "y": ant_mid_y,
            "w": box_w,
            "h": 72,
            "fill": "#ecfeff",
            "stroke": "#0891b2",
            "stroke_w": 2.0,
            "dashed": False,
            "header_fill": "#0e7490",
            "title": f"{channel_array.n_antennas}-Ant {channel_array.array_geometry.upper()}",
            "line1": f"d={channel_array.baseline_m:.2f} m",
            "line2": f"MUX {channel_array.n_antennas}->{channel_array.n_channels}" if is_mux else f"Simul {channel_array.n_channels}x",
            "line3": f"Iso={channel_array.rf_switch_matrix_iso_db:.0f} dB",
        }
    )

    # 2. CalTree Injection Coupler & Isolation Switch box
    if channel_array.cal_tree is not None:
        ct = channel_array.cal_tree
        cal_iso_ok = ct.antenna_isolated_during_cal
        boxes.append(
            {
                "x": cal_x,
                "y": ant_mid_y,
                "w": box_w,
                "h": 72,
                "fill": "#f0fdf4" if cal_iso_ok else "#fef2f2",
                "stroke": "#16a34a" if cal_iso_ok else "#dc2626",
                "stroke_w": 1.8,
                "dashed": False,
                "header_fill": "#15803d" if cal_iso_ok else "#b91c1c",
                "title": f"CalTree: {ct.id}",
                "line1": f"Cpl={ct.coupler.coupling_db:.0f} | D={ct.coupler.directivity_db:.0f} dB",
                "line2": "ANT ISO SW: ON" if cal_iso_ok else "UNISOLATED ANT",
                "line3": f"Hdg=+/-{ct.platform_heading_error_deg:.2f} deg",
            }
        )
        _connect(ant_x + box_w, ant_mid_y + 36, cal_x - 3, ant_mid_y + 36)
        fan_src_x = cal_x + box_w
    else:
        fan_src_x = ant_x + box_w
        rf_x = 196
        adc_x = 382

    # 3. Parallel Receiver Channels CH1 .. CHN (using true channel index even when truncated)
    ch_centers_y: list[int] = []
    agc_tag = "GANGED" if channel_array.agc_mode == "ganged" else "INDEP-AGC"
    for slot_i, actual_ch_idx in enumerate(displayed_indices):
        extra_y = ellipsis_gap if (has_ellipsis and slot_i == len(displayed_indices) - 1) else 0
        cy = top_y + slot_i * (lane_h + lane_gap) + extra_y
        if has_ellipsis and slot_i == len(displayed_indices) - 1:
            omitted_n = n_total_ch - 5
            notes.append(
                {
                    "x": (rf_x + adc_x + box_w) // 2,
                    "y": cy - 8,
                    "text": f"... ({omitted_n} channel{'s' if omitted_n != 1 else ''} omitted: CH5..CH{n_total_ch - 1}) ...",
                }
            )
        mid_cy = cy + lane_h // 2
        ch_centers_y.append(mid_cy)
        _connect(fan_src_x, ant_mid_y + 36, rf_x - 3, mid_cy, arrow="rf")
        _connect(rf_x + rf_w, mid_cy, adc_x - 3, mid_cy, arrow="rf")

        ch_label = f"CH{actual_ch_idx + 1}"
        rf_del_ps = (
            channel_array.per_channel_rf_delay_s[actual_ch_idx] * 1e12
            if (channel_array.per_channel_rf_delay_s and actual_ch_idx < len(channel_array.per_channel_rf_delay_s))
            else 0.0
        )
        clk_skew_ps = (
            channel_array.per_channel_clock_skew_ps[actual_ch_idx]
            if (channel_array.per_channel_clock_skew_ps and actual_ch_idx < len(channel_array.per_channel_clock_skew_ps))
            else 0.0
        )
        boxes.append(
            {
                "x": rf_x,
                "y": cy,
                "w": rf_w,
                "h": lane_h,
                "fill": "#ffffff",
                "stroke": "#1e40af" if channel_array.agc_mode == "ganged" else "#d97706",
                "stroke_w": 1.6,
                "dashed": False,
                "header_fill": "#1d4ed8" if channel_array.agc_mode == "ganged" else "#b45309",
                "title": f"{ch_label}: {chain.name[:14]}",
                "line1": f"{len(chain.stages)} stages | {agc_tag}",
                "line2": f"RTBW={chain.rtbw_hz / 1e6:.0f} MHz",
                "line3": f"dT_RF={rf_del_ps:.1f} ps",
            }
        )
        adc_info = chain.adc
        boxes.append(
            {
                "x": adc_x,
                "y": cy,
                "w": box_w,
                "h": lane_h,
                "fill": "#f5f3ff",
                "stroke": "#7c3aed",
                "stroke_w": 1.5,
                "dashed": False,
                "header_fill": "#5b21b6",
                "title": f"{ch_label} ADC",
                "line1": f"fs={adc_info.fs_hz / 1e9:.2f} GHz" if adc_info else "Digital Out",
                "line2": f"Skew={clk_skew_ps:.1f} ps",
                "line3": f"Sync={channel_array.tdoa_clock_sync_ns:.0f} ns",
            }
        )

    # 4. Shared LO Trees (LO1, LO2, ADC_CLK) below channel stack
    lo_trees: list[LOTree] = [
        t for t in (channel_array.lo1_tree, channel_array.lo2_tree, channel_array.adc_clk_tree) if t is not None
    ]
    lo_y_curr = top_y + ch_span_h + 36
    for tree in lo_trees:
        f_loop_str = (
            f"f_loop={tree.source.parametric_pll.f_loop_hz / 1e3:.0f}k"
            if tree.source.parametric_pll
            else "Tabulated PN"
        )
        pp_str = " | PING-PONG" if tree.source.ping_pong_lo else ""
        boxes.append(
            {
                "x": ant_x,
                "y": lo_y_curr,
                "w": 172,
                "h": 68,
                "fill": "#f5f3ff",
                "stroke": "#7c3aed",
                "stroke_w": 1.8,
                "dashed": False,
                "header_fill": "#6d28d9",
                "title": f"{tree.lo_id.upper()}: {tree.source.id}",
                "line1": f"f={tree.source.freq_hz / 1e9:.2f} GHz | {tree.source.power_dbm:+.0f} dBm",
                "line2": f"{f_loop_str}{pp_str}",
                "line3": f"t_lock={tree.source.lock_time_s() * 1e6:.1f} us",
            }
        )
        split_x = ant_x + 200
        split_iso = tree.splitter.port_isolation_db if tree.splitter else 25.0
        n_ways = tree.splitter.n_ways if tree.splitter else channel_array.n_channels
        boxes.append(
            {
                "x": split_x,
                "y": lo_y_curr,
                "w": 146,
                "h": 68,
                "fill": "#faf5ff",
                "stroke": "#7c3aed",
                "stroke_w": 1.5,
                "dashed": False,
                "header_fill": "#7e22ce",
                "title": f"{n_ways}-Way Splitter",
                "line1": f"Port Iso={split_iso:.0f} dB",
                "line2": f"Branches={len(tree.branches) or n_ways}",
                "line3": "Shared LO Fan-Out",
            }
        )
        _connect(ant_x + 172, lo_y_curr + 34, split_x - 3, lo_y_curr + 34, color="#7c3aed", arrow="lo")

        # Fan-out summary box + vertical injection arrow up to RF / ADC lanes
        br_summary_x = split_x + 176
        has_div = any(isinstance(st, Divider) for br in tree.branches for st in br.stages)
        has_mult = any(isinstance(st, Multiplier) for br in tree.branches for st in br.stages)
        has_buf = any(isinstance(st, LOBuffer) for br in tree.branches for st in br.stages)
        tags = []
        if has_mult:
            tags.append("xN Mult")
        if has_div:
            tags.append("/N Div (360/N)")
        if has_buf:
            tags.append("LO Buffers")
        boxes.append(
            {
                "x": br_summary_x,
                "y": lo_y_curr,
                "w": 180,
                "h": 68,
                "fill": "#fff7ed" if has_div else "#f5f3ff",
                "stroke": "#ea580c" if has_div else "#7c3aed",
                "stroke_w": 1.5,
                "dashed": False,
                "header_fill": "#c2410c" if has_div else "#6d28d9",
                "title": f"{tree.id} Branches",
                "line1": ", ".join(tags) if tags else "Matched Traces",
                "line2": f"Drive nom={tree.mixer_lo_drive_nom_dbm or tree.source.power_dbm:+.0f} dBm",
                "line3": "Ambiguity Risk" if has_div else "Coherent Fan-Out",
            }
        )
        _connect(split_x + 146, lo_y_curr + 34, br_summary_x - 3, lo_y_curr + 34, color="#7c3aed", arrow="lo")
        target_x = adc_x + box_w // 2 if tree.lo_id == "adc_clk" else rf_x + rf_w // 2
        _connect(
            br_summary_x + 90,
            lo_y_curr,
            target_x,
            ch_centers_y[-1] + lane_h // 2 + 3,
            color="#7c3aed",
            label=tree.lo_id.upper(),
            arrow="lo",
        )
        lo_y_curr += 84

    diag_title = title or f"{channel_array.name or channel_array.id} — Multi-Channel Coherent Topology"
    subtitle = (
        f"f_RF={eval_freq_hz / 1e9:.3f} GHz | N={channel_array.n_channels} ch / M={channel_array.n_antennas} ant | "
        f"Sync={channel_array.tdoa_clock_sync_ns:.0f} ns"
    )
    est_title_w = int(max(len(diag_title) * 8.2, len(subtitle) * 7.0) + 60)
    total_w = max(adc_x + box_w + 30, est_title_w, 760)
    total_h = max(lo_y_curr + 20, top_y + ch_span_h + 40)

    zones.append(
        {
            "x": 14,
            "y": 70,
            "w": total_w - 28,
            "h": max(ch_span_h + 40, 140),
            "fill": "rgba(14, 165, 233, 0.04)",
            "stroke": "#0284c7",
            "text_fill": "#0369a1",
            "label": f"MULTI-CHANNEL RF / IF / ADC ARRAY ({channel_array.n_channels} CHANNELS, {channel_array.agc_mode.upper()} AGC)",
        }
    )
    if lo_trees:
        lo_zone_y = top_y + ch_span_h + 18
        zones.append(
            {
                "x": 14,
                "y": lo_zone_y,
                "w": total_w - 28,
                "h": total_h - lo_zone_y - 10,
                "fill": "rgba(124, 58, 237, 0.04)",
                "stroke": "#7c3aed",
                "text_fill": "#6d28d9",
                "label": "COHERENT LO & CLOCK DISTRIBUTION TREES",
            }
        )

    return _SYS_ENV.from_string(_SYS_SVG_TEMPLATE).render(
        width=total_w,
        height=total_h,
        header_h=52,
        stacked_header=True,
        rf_marker_id="mc-rf-arrow",
        lo_marker_id="mc-lo-arrow",
        title=diag_title,
        subtitle=subtitle,
        zones=zones,
        edges=edges,
        notes=notes,
        boxes=boxes,
    )
