"""Workspace 1 — Design & Ladder (KPI cards, wrapping stage strip, drawer, ladder, table, budget, warnings).

Zero RF physics math: delegates all physics & table/plot generation to ``corede.engine`` and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from nicegui import ui

from corede.engine import ComplianceStatus, Mixer, RFNode, SwitchedBank, build_evaluation_identity
from corede.render import (
    StageTableRow,
    build_stage_table,
    plot_empty_state,
    plot_frequency_response,
    plot_level_ladder,
    plot_sfdr_waterfall,
)
from corede.ui.stage_editor import (
    open_add_stage_dialog,
    render_adc_drawer_actions,
    render_stage_evidence_panel,
    render_stage_structural_actions,
)
from corede.ui.toolbar import WorkbenchUIContext

# Fields surfaced in the live stage edit drawer (core COTS parameters)
EDITABLE_STAGE_FIELDS: list[tuple[str, str, float, float, float]] = [
    ("gain_db", "Gain (dB)", -20.0, 50.0, 0.5),
    ("gain_delta_db", "S2P Gain Delta (dB)", -30.0, 30.0, 0.5),
    ("nf_db", "Noise Figure (dB)", 0.0, 30.0, 0.1),
    ("insertion_loss_db", "Insertion Loss (dB)", 0.0, 30.0, 0.1),
    ("attenuation_db", "DSA Attenuation (dB)", 0.0, 31.5, 0.5),
    ("conversion_gain_db", "Conversion Gain (dB)", -25.0, 25.0, 0.5),
    ("iip3_dbm", "IIP3 (dBm)", -30.0, 65.0, 0.5),
    ("iip2_dbm", "IIP2 (dBm)", -10.0, 100.0, 1.0),
    ("p1db_dbm", "IP1dB (dBm)", -30.0, 50.0, 0.5),
    ("p_max_cw_dbm", "P_max,CW (dBm)", -10.0, 60.0, 1.0),
    ("vswr", "VSWR", 1.0, 5.0, 0.05),
    ("vswr_in", "VSWR In", 1.0, 5.0, 0.05),
    ("vswr_out", "VSWR Out", 1.0, 5.0, 0.05),
    ("length_m", "Cable Length (m)", 0.0, 100.0, 0.5),
    ("lo_freq_hz", "LO Frequency (Hz)", 1e6, 40e9, 1e6),
    ("if_freq_hz", "Nominal IF Freq (Hz)", 1e5, 40e9, 1e6),
    ("lo_drive_nom_dbm", "Nominal LO Drive (dBm)", -10.0, 30.0, 1.0),
    ("r_irm_db", "Mixer IRM (dB)", 0.0, 60.0, 1.0),
    ("impedance_ratio_nz", "Balun Ratio N_z", 0.25, 16.0, 0.25),
    ("amp_imbalance_db", "Balun Amp Imbalance (dB)", 0.0, 6.0, 0.1),
    ("phase_imbalance_deg", "Balun Phase Imbalance (deg)", 0.0, 45.0, 0.5),
    ("c_junc_f", "Switch Junction Cap (F)", 0.0, 1e-10, 1e-15),
    ("gain_tempco_db_per_c", "Gain Tempco (dB/°C)", -1.0, 1.0, 0.005),
    ("nf_tempco_db_per_c", "NF Tempco (dB/°C)", -1.0, 1.0, 0.005),
    ("f_low_hz", "Passband f_low (Hz)", 1e5, 40e9, 1e6),
    ("f_high_hz", "Passband f_high (Hz)", 1e5, 40e9, 1e6),
    ("order", "Filter Order", 1.0, 15.0, 1.0),
    ("stopband_floor_db", "Stopband Floor (dB)", -120.0, -10.0, 2.0),
    ("switch_loss_db", "Switch Loss (dB)", 0.0, 10.0, 0.1),
    ("switch_isolation_db", "Switch Isolation (dB)", 10.0, 120.0, 1.0),
    ("dc_power_w", "DC Power (W)", 0.0, 20.0, 0.05),
]

STAGE_TABLE_GROUPS: dict[str, list[str]] = {
    "RF Levels": ["p_in_mds", "p_in_blocker", "p_out_blocker"],
    "Stress & Margins": ["p1db_margin", "p_max_cw_margin", "vi_stress"],
    "Bottleneck %": ["nf_contrib", "t_sys_contrib", "iip3_contrib"],
    "Cumulative & DC": ["cum_gt", "cum_nf", "cum_iip3", "dc_power"],
}


def _stage_border_classes(stage: RFNode, row: StageTableRow | None, k_min: float | None = None) -> str:
    """Return Tailwind border/background classes reflecting explicit OSC/FAIL/MARGIN/PASS/LINEAR state."""
    if stage.bypassed:
        return "border-2 border-dashed border-slate-400 bg-slate-100 opacity-75"
    if row is None:
        return "border border-slate-300 bg-white"
    if row.oscillation_hazard or row.g_a_db is None:
        return "border-2 border-red-700 bg-red-100"
    if (row.p1db_margin_db is not None and row.p1db_margin_db < 0.0) or (
        row.p_max_cw_margin_db is not None and row.p_max_cw_margin_db < 0.0
    ):
        return "border-2 border-red-600 bg-red-50"
    if (row.p1db_margin_db is not None and row.p1db_margin_db < 3.0) or (k_min is not None and k_min < 1.0):
        return "border-2 border-amber-500 bg-amber-50"
    if row.p1db_margin_db is None and row.p_max_cw_margin_db is None:
        return "border-2 border-slate-400 bg-white"
    return "border-2 border-emerald-600 bg-white"


def _stage_rollett_k(result: Any, stage_id: str) -> float | None:
    for seg_res in result.segment_results:
        if stage_id in seg_res.rollett_k_min:
            return float(seg_res.rollett_k_min[stage_id])
    val = result.rf_segment_result.rollett_k_min.get(stage_id)
    if val is None and result.if_segment_result is not None:
        val = result.if_segment_result.rollett_k_min.get(stage_id)
    return float(val) if val is not None else None


def build_design_workspace(
    ctx: WorkbenchUIContext,
    *,
    drawer: Any,
    drawer_content_ref: dict[str, Any],
) -> tuple[Callable[[], None], Callable[[], None], Callable[[], None]]:
    """Build Workspace 1 (Design & Ladder) and return ``(refresh_full, refresh_display, refresh_drawer)``."""
    session = ctx.session
    active_table_groups: dict[str, bool] = {k: True for k in STAGE_TABLE_GROUPS}
    stage_cards_row: Any = None
    stage_count_label: Any = None
    ladder_plot: ui.plotly | None = None
    stage_table_el: ui.table | None = None
    freq_plot: ui.plotly | None = None
    sfdr_plot: ui.plotly | None = None
    design_subtab: dict[str, str] = {"value": "ladder"}

    def _editable_stage_id(stage_id: str | None) -> str | None:
        sl = session.active_slot
        if sl is None or not stage_id:
            return None
        if stage_id == "__ant__":
            return "__ant__" if sl.doc.chain.antenna is not None else None
        if stage_id == "__adc__":
            return "__adc__" if sl.doc.chain.adc is not None else None
        if any(s.id == stage_id for s in sl.doc.chain.stages):
            return stage_id
        return None

    # ------------------------------------------------------------------
    # Diagnosis Strip & Spot + Band-Worst KPI Cards
    # ------------------------------------------------------------------
    @ui.refreshable
    def diagnosis_strip() -> None:
        sl = session.active_slot
        if sl is None:
            return
        with ui.row().classes(
            "w-full items-center justify-between gap-2 px-2.5 py-1 bg-slate-100 border border-slate-200 rounded flex-wrap"
        ):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                if sl.last_record is not None:
                    st_val = sl.last_record.overall_status
                    col = (
                        "positive"
                        if st_val == ComplianceStatus.PASS
                        else ("negative" if st_val in (ComplianceStatus.FAIL, ComplianceStatus.INVALID) else "warning")
                    )
                    ui.badge(f"Governing: {st_val.value}", color=col).props("dense")
                    ui.badge(f"Eval {sl.last_record.full_short_id}", color="blue-grey").props("outline dense")
                ui.badge(f"Rev {sl.doc.content_revision[:8]}", color="slate").props("outline dense")
                if sl.is_dirty:
                    ui.badge("Unsaved", color="amber-8").props("outline dense")
                if sl.last_error:
                    ui.badge(sl.last_error, color="negative").props("dense")
            with ui.row().classes("items-center gap-1.5"):
                ui.button("Sign-Off & Report", icon="verified", on_click=lambda: ctx.on_switch_workspace("signoff")).props(
                    "flat dense size=sm no-caps color=deep-purple"
                )

    @ui.refreshable
    def kpi_strip() -> None:
        sl = session.active_slot
        if sl is None:
            return
        kpi = session.compute_slot_kpi_summary(sl)
        if not kpi.get("available"):
            ui.label("Evaluating design...").classes("text-xs text-slate-500 py-1")
            return
        f_ref_mhz = float(kpi["f_ref_mhz"])
        cards = [
            ("Gain (G_T)", kpi["G_T"]),
            ("NF (IEEE)", kpi["NF_IEEE"]),
            ("MDS (RBW)", kpi["MDS"]),
            ("SFDR3", kpi["SFDR3"]),
            ("ADC Headroom", kpi["ADC_HR"]),
            ("DC Power", kpi["DC_W"]),
        ]
        if "ELINT_MDS" in kpi:
            cards.append(("Pulsed ELINT MDS", kpi["ELINT_MDS"]))
        with ui.row().classes("w-full gap-1.5 flex-wrap"):
            for title, data in cards:
                f_lim = data.get("f_lim_mhz")
                t_lim = data.get("t_lim_c")
                lim_parts: list[str] = []
                if f_lim is not None:
                    lim_parts.append(f"{f_lim:.1f} MHz")
                if t_lim is not None:
                    lim_parts.append(f"{t_lim:+.0f}°C")
                lim_s = f" @ {', '.join(lim_parts)}" if lim_parts else ""
                with ui.card().classes("flex-1 min-w-[155px] px-2.5 py-1.5 bg-white border border-slate-200 shadow-none gap-0"):
                    ui.label(title).classes("text-[10px] font-bold uppercase tracking-wider text-slate-500")
                    ui.label(f"{data['spot']}").classes("text-sm font-bold text-slate-900 leading-tight")
                    ui.label(f"@ {f_ref_mhz:.1f} MHz | Worst: {data['worst']}{lim_s}").classes(
                        "text-[10px] text-slate-600 leading-tight"
                    )

    # ------------------------------------------------------------------
    # Wrapping Clickable Native Quasar Stage Strip
    # ------------------------------------------------------------------
    def _build_or_update_stage_strip() -> None:
        if stage_cards_row is None:
            return
        sl = session.active_slot
        stage_cards_row.clear()
        if sl is None or sl.last_cascade is None:
            if stage_count_label is not None:
                stage_count_label.set_text("No active design")
            return
        chain = sl.last_resolved_chain or sl.doc.chain
        casc = sl.last_cascade
        tbl = sl.table_data or build_stage_table(
            chain,
            casc,
            freq_idx=sl.freq_idx,
            max_blocker_dbm=float(sl.doc.scenario.max_blocker_dbm),
        )
        sl.table_data = tbl
        row_map = {r.stage_id: r for r in tbl.rows}
        if stage_count_label is not None:
            stage_count_label.set_text(
                f"{len(chain.stages)} stage(s)" + (" + ADC" if chain.adc is not None else " (no ADC)")
            )

        with stage_cards_row:
            if chain.antenna is not None:
                ant = chain.antenna
                sel_ant = "ring-2 ring-blue-600" if sl.selected_stage_id == "__ant__" else ""
                with (
                    ui.card()
                    .classes(
                        f"min-w-[112px] max-w-[140px] p-1.5 cursor-pointer border border-slate-300 bg-slate-50 gap-0 shadow-none {sel_ant}"
                    )
                    .props('data-stage-id="__ant__" tabindex="0"')
                    .on("click", lambda: ctx.on_select_stage("__ant__", True))
                ):
                    ui.label("ANTENNA").classes("text-[9px] font-bold text-slate-500")
                    ui.label(ant.name or ant.id).classes("text-xs font-bold text-slate-900 truncate")
                    ui.label(f"VSWR {ant.vswr:.2f} | {ant.t_ant_mode}").classes("text-[10px] text-slate-600")

            for st in chain.stages:
                r = row_map.get(st.id)
                k_min = _stage_rollett_k(casc, st.id)
                border_cls = _stage_border_classes(st, r, k_min)
                sel_ring = "ring-2 ring-blue-600" if sl.selected_stage_id == st.id else ""
                g_txt = f"G_A {r.g_a_db:+.1f} dB" if (r and r.g_a_db is not None) else ("BYP" if st.bypassed else "OSC")
                nf_txt = f"NF% {r.nf_contrib_pct:.0f}%" if (r and r.nf_contrib_pct is not None) else ""
                with (
                    ui.card()
                    .classes(f"min-w-[126px] max-w-[162px] p-1.5 cursor-pointer gap-0 shadow-none {border_cls} {sel_ring}")
                    .props(f'data-stage-id="{st.id}" tabindex="0"')
                    .on("click", lambda sid=st.id: ctx.on_select_stage(sid, True))
                ):
                    with ui.row().classes("w-full items-center justify-between gap-1"):
                        ui.label(st.id).classes("text-[10px] font-bold text-slate-600 truncate")
                        ui.badge(st.kind, color="blue-grey").props("outline dense")
                    ui.label(st.name or st.id).classes("text-xs font-bold text-slate-900 truncate")
                    ui.label(f"{g_txt} {nf_txt}".strip()).classes("text-[10px] text-slate-700")
                    if r and r.p1db_margin_db is not None:
                        m_cls = "text-red-700 font-bold" if r.p1db_margin_db < 0 else "text-slate-600"
                        ui.label(f"P1dB mgn {r.p1db_margin_db:+.1f} dB").classes(f"text-[10px] {m_cls}")

            if chain.adc is not None:
                adc = chain.adc
                sel_ring = "ring-2 ring-purple-600" if sl.selected_stage_id == "__adc__" else ""
                with (
                    ui.card()
                    .classes(
                        f"min-w-[128px] max-w-[165px] p-1.5 cursor-pointer gap-0 shadow-none border-2 border-purple-500 bg-purple-50/40 {sel_ring}"
                    )
                    .props('data-stage-id="__adc__" tabindex="0"')
                    .on("click", lambda: ctx.on_select_stage("__adc__", True))
                ):
                    ui.label("ADC ENDPOINT").classes("text-[9px] font-bold text-purple-800")
                    ui.label(adc.name or adc.id).classes("text-xs font-bold text-slate-900 truncate")
                    ui.label(f"fs={adc.fs_hz/1e9:.2g}G | NSD={adc.nsd_dbfs_hz:.0f}").classes("text-[10px] text-slate-700")

        ui.run_javascript("window.__coredeInitStageThreads?.()")

    # ------------------------------------------------------------------
    # Stage Edit Drawer Content
    # ------------------------------------------------------------------
    @ui.refreshable
    def drawer_content() -> None:
        sl = session.active_slot
        if sl is None:
            return
        sid = _editable_stage_id(sl.selected_stage_id)
        if sid is None:
            ui.label("Click any stage card or table link to inspect & edit.").classes("text-xs text-slate-500")
            return

        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label(f"Edit Stage: {sid}").classes("text-sm font-bold text-slate-900")
            ui.button(icon="close", on_click=lambda: ctx.on_select_stage(None, False)).props("flat dense round size=sm")

        if sid == "__ant__" and sl.doc.chain.antenna is not None:
            ant = sl.doc.chain.antenna
            ui.label(f"{ant.name} ({ant.id})").classes("text-xs font-semibold text-slate-800 mb-2")
            ui.select(
                options=[
                    "ieee_290k",
                    "quiet_rural",
                    "residential",
                    "urban",
                    "custom",
                ],
                value=ant.t_ant_mode,
                label="T_ant Mode",
                on_change=lambda e: (
                    None
                    if ctx.syncing_controls
                    else (
                        session.update_antenna(
                            sl.slot_id,
                            {"t_ant_mode": "custom", "t_ant_k": float(ant.t_ant_k or 290.0)}
                            if str(e.value) == "custom"
                            else {"t_ant_mode": str(e.value)},
                        ),
                        ctx.on_slot_mutated(sl.slot_id),
                    )
                ),
            ).props("outlined dense").classes("w-full mb-1.5")
            if ant.t_ant_mode == "custom":
                t_c_inp = ui.number(
                    "Custom T_ant (K)",
                    value=float(ant.t_ant_k or 290.0),
                    min=1.0,
                    step=10.0,
                ).props("outlined dense").classes("w-full mb-1.5")
                t_c_inp.on(
                    "blur",
                    lambda _, w=t_c_inp: (
                        session.update_antenna(sl.slot_id, {"t_ant_k": float(w.value or 290.0)}),
                        ctx.on_slot_mutated(sl.slot_id),
                    ),
                )
            for fname, lbl, lo, hi, step in (
                ("vswr", "VSWR", 1.0, 10.0, 0.05),
                ("gain_db", "Antenna Gain (dBi)", -20.0, 40.0, 0.5),
            ):
                num_a = ui.number(lbl, value=float(getattr(ant, fname)), min=lo, max=hi, step=step).props("outlined dense").classes("w-full mb-1.5")
                num_a.on(
                    "blur",
                    lambda _, w=num_a, f=fname: (
                        session.update_antenna(sl.slot_id, {f: float(w.value)}) if w.value is not None else None,
                        ctx.on_slot_mutated(sl.slot_id),
                    ),
                )
            return

        if sid == "__adc__" and sl.doc.chain.adc is not None:
            adc = sl.doc.chain.adc
            ui.label(f"{adc.name} ({adc.id})").classes("text-xs font-semibold text-purple-900 mb-2")
            render_adc_drawer_actions(
                session,
                sl.slot_id,
                on_changed=lambda: ctx.on_slot_mutated(sl.slot_id),
            )
            for fname, lbl, lo, hi, step in (
                ("fs_hz", "Sample Rate fs (Hz)", 1e6, 20e9, 1e8),
                ("p_fs_dbm", "Full-Scale P_FS (dBm)", -10.0, 25.0, 0.5),
                ("nsd_dbfs_hz", "NSD (dBFS/Hz)", -175.0, -110.0, 1.0),
                ("clock_skew_ps", "ADC Clock Skew (ps)", 0.0, 500.0, 1.0),
            ):
                cur_v = getattr(adc, fname, None)
                if cur_v is not None:
                    num = ui.number(lbl, value=float(cur_v), min=lo, max=hi, step=step).props("outlined dense").classes("w-full mb-1.5")

                    def _apply_adc(val: Any, f: str = fname) -> None:
                        if val is None:
                            return
                        session.update_doc(
                            sl.slot_id,
                            lambda doc: doc.model_copy(
                                update={
                                    "chain": doc.chain.model_copy(
                                        update={"adc": doc.chain.adc.model_copy(update={f: float(val)})}  # type: ignore[union-attr]
                                    )
                                }
                            ),
                        )
                        ctx.on_slot_mutated(sl.slot_id)

                    num.on("blur", lambda _, w=num, f=fname: _apply_adc(w.value, f))
            return

        stage = next((s for s in sl.doc.chain.stages if s.id == sid), None)
        if stage is None:
            return
        render_stage_structural_actions(
            session,
            sl.slot_id,
            stage,
            on_changed=lambda: ctx.on_slot_mutated(sl.slot_id),
        )
        render_stage_evidence_panel(
            session,
            sl.slot_id,
            stage,
            on_changed=lambda: ctx.on_slot_mutated(sl.slot_id),
            on_compare_open=lambda: ctx.on_switch_workspace("optimize"),
        )
        if isinstance(stage, Mixer):
            ui.select(
                options={"fixed_lo": "fixed_lo (Spot/Instantaneous Dwell)", "tuned_if": "tuned_if (Swept-LO Constant IF)"},
                value=stage.lo_mode,
                label="Mixer LO Mode",
                on_change=lambda e: (
                    session.update_stage_fields(
                        sl.slot_id,
                        stage.id,
                        {
                            "lo_mode": str(e.value),
                            "if_freq_hz": (stage.if_freq_hz or 1.5e9) if str(e.value) == "tuned_if" else None,
                        },
                    ),
                    ctx.on_slot_mutated(sl.slot_id),
                ),
            ).props("outlined dense").classes("w-full mb-1.5")
            ui.select(
                options={"low": "Low-Side LO", "high": "High-Side LO"},
                value=stage.lo_side,
                label="LO Side",
                on_change=lambda e: (
                    session.update_stage_fields(sl.slot_id, stage.id, {"lo_side": str(e.value)}),
                    ctx.on_slot_mutated(sl.slot_id),
                ),
            ).props("outlined dense").classes("w-full mb-1.5")
            ui.select(
                options={"diff": "Difference (|f_RF - f_LO|)", "sum": "Sum (f_RF + f_LO)"},
                value=stage.mixing_mode,
                label="Mixing Mode",
                on_change=lambda e: (
                    session.update_stage_fields(sl.slot_id, stage.id, {"mixing_mode": str(e.value)}),
                    ctx.on_slot_mutated(sl.slot_id),
                ),
            ).props("outlined dense").classes("w-full mb-1.5")
        if isinstance(stage, SwitchedBank):
            with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2 mb-1.5 gap-1"):
                ui.label(f"SwitchedBank Branches ({len(stage.branches)})").classes("text-xs font-bold text-slate-800")
                cj_ff = float(stage.c_junc_f) * 1e15 if stage.c_junc_f is not None else None
                cj_in = ui.number(
                    "Switch Junction Cap c_junc (fF)",
                    value=cj_ff,
                    min=0.0,
                    max=10000.0,
                    step=5.0,
                ).props("outlined dense clearable").classes("w-full mb-1")
                cj_in.on(
                    "blur",
                    lambda _, w=cj_in: (
                        session.update_stage_fields(
                            sl.slot_id,
                            stage.id,
                            {"c_junc_f": float(w.value) * 1e-15 if w.value is not None else None},
                        ),
                        ctx.on_slot_mutated(sl.slot_id),
                    ),
                )
                for b_idx, br in enumerate(stage.branches):
                    with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                        ui.label(getattr(br, "name", None) or br.branch_id).classes("text-[11px] font-semibold w-24 truncate")
                        f_lo_in = ui.number(
                            "f_low (MHz)",
                            value=float(br.f_low_hz) / 1e6,
                            min=0.001,
                            step=10.0,
                        ).props("outlined dense").classes("w-28")
                        f_hi_in = ui.number(
                            "f_high (MHz)",
                            value=float(br.f_high_hz) / 1e6,
                            min=0.001,
                            step=10.0,
                        ).props("outlined dense").classes("w-28")

                        def _upd_branch(idx: int = b_idx, w_lo: Any = f_lo_in, w_hi: Any = f_hi_in) -> None:
                            if w_lo.value is None or w_hi.value is None:
                                return
                            new_brs = [b.model_dump(mode="python") for b in stage.branches]
                            new_brs[idx]["f_low_hz"] = float(w_lo.value) * 1e6
                            new_brs[idx]["f_high_hz"] = float(w_hi.value) * 1e6
                            session.update_stage_fields(sl.slot_id, stage.id, {"branches": new_brs})
                            ctx.on_slot_mutated(sl.slot_id)

                        f_lo_in.on("blur", lambda _, fn=_upd_branch: fn())
                        f_hi_in.on("blur", lambda _, fn=_upd_branch: fn())
        for fname, lbl, lo, hi, step in EDITABLE_STAGE_FIELDS:
            if fname == "c_junc_f":
                continue
            if stage.is_sparam_backed and fname in ("gain_db", "insertion_loss_db", "conversion_gain_db"):
                continue
            if fname == "gain_delta_db" and not stage.is_sparam_backed:
                continue
            if isinstance(stage, Mixer) and stage.lo_mode == "tuned_if" and fname == "lo_freq_hz":
                continue
            if not hasattr(stage, fname):
                continue
            cur_v = getattr(stage, fname, None)
            if cur_v is None:
                if fname == "gain_delta_db" and stage.is_sparam_backed:
                    cur_v = 0.0
                else:
                    continue
            num = ui.number(lbl, value=float(cur_v), min=lo, max=hi, step=step).props("outlined dense").classes("w-full mb-1.5")

            def _apply_stage(val: Any, f: str = fname) -> None:
                if val is None:
                    return
                try:
                    v_typed: Any = int(round(float(val))) if f == "order" else float(val)
                    session.update_stage_scalar_datasheet(sl.slot_id, stage.id, {f: v_typed})
                    ctx.on_slot_mutated(sl.slot_id)
                except Exception as exc:
                    ui.notify(f"Edit rejected: {exc}", type="negative")

            num.on("blur", lambda _, w=num, f=fname: _apply_stage(w.value, f))

    with drawer:
        drawer_content()
    drawer_content_ref["refresh"] = drawer_content.refresh

    # ------------------------------------------------------------------
    # Stage Table Helpers
    # ------------------------------------------------------------------
    def _visible_stage_columns() -> list[dict[str, Any]]:
        cols: list[dict[str, Any]] = [
            {"name": "stage", "label": "Stage", "field": "stage", "align": "left"},
            {"name": "kind", "label": "Kind", "field": "kind", "align": "left"},
            {"name": "g_a", "label": "G_A (dB)", "field": "g_a", "align": "right"},
            {"name": "nf", "label": "NF (dB)", "field": "nf", "align": "right"},
        ]
        labels = {
            "p_in_mds": "P_in MDS",
            "p_in_blocker": "P_in Blk",
            "p_out_blocker": "P_out Blk",
            "p1db_margin": "P1dB Mgn",
            "p_max_cw_margin": "CW Mgn",
            "vi_stress": "V/I Stress",
            "nf_contrib": "NF %",
            "t_sys_contrib": "T_sys %",
            "iip3_contrib": "IIP3 %",
            "cum_gt": "Cum G_T",
            "cum_nf": "Cum NF",
            "cum_iip3": "Cum IIP3",
            "dc_power": "DC (W)",
        }
        for grp, keys in STAGE_TABLE_GROUPS.items():
            if not active_table_groups.get(grp, True):
                continue
            for k in keys:
                cols.append({"name": k, "label": labels[k], "field": k, "align": "right"})
        return cols

    def _stage_table_rows() -> list[dict[str, Any]]:
        sl = session.active_slot
        if sl is None or sl.table_data is None:
            return []
        rows = sl.table_data.to_dict_rows()
        for r in rows:
            sid = r.get("stage_id")
            r["editable_stage"] = _editable_stage_id(sid)
            r["is_selected"] = sid is not None and sid == sl.selected_stage_id
        return rows

    # ------------------------------------------------------------------
    # Budget & Warnings Panels
    # ------------------------------------------------------------------
    @ui.refreshable
    def budget_summary_panel() -> None:
        sl = session.active_slot
        if sl is None:
            return
        caches = session.ensure_domain(sl.slot_id, "budget")
        b_res = caches.budget
        if b_res is None:
            ui.label(caches.errors.get("budget") or "Budget unavailable.").classes("text-xs text-red-700")
            return
        rows = []
        for bid, b in b_res.bands.items():
            rows.append(
                {
                    "band": bid,
                    "span": f"{b.freqs_hz[0]/1e6:.1f}–{b.freqs_hz[-1]/1e6:.1f} MHz",
                    "max_nf": f"{float(np.min(b.max_nf_db)):.2f} dB" if np.all(np.isfinite(b.max_nf_db)) else "INFEASIBLE",
                    "min_iip3": f"{float(np.max(b.min_iip3_dbm)):.2f} dBm" if np.all(np.isfinite(b.min_iip3_dbm)) else "INFEASIBLE",
                    "ext_noise": "YES" if b.external_noise_limited else "NO",
                    "agc_dr": f"{b.required_agc_dr_db:.1f} dB" if b.required_agc_dr_db is not None else "-",
                }
            )
        cols = [
            {"name": "band", "label": "Band", "field": "band", "align": "left"},
            {"name": "span", "label": "Span", "field": "span", "align": "left"},
            {"name": "max_nf", "label": "Max NF Budget", "field": "max_nf", "align": "right"},
            {"name": "min_iip3", "label": "Min IIP3 Budget", "field": "min_iip3", "align": "right"},
            {"name": "ext_noise", "label": "Ext Noise Limited", "field": "ext_noise", "align": "center"},
            {"name": "agc_dr", "label": "Req AGC DR", "field": "agc_dr", "align": "right"},
        ]
        ui.table(columns=cols, rows=rows, row_key="band", pagination={"rowsPerPage": 0}).props(
            "flat bordered dense hide-bottom"
        ).classes("w-full")

    @ui.refreshable
    def warnings_panel() -> None:
        sl = session.active_slot
        if sl is None:
            return
        tagged = session.aggregated_warnings(sl.slot_id)
        if not tagged:
            ui.label("No active solver AuditWarnings.").classes("text-xs text-slate-500")
            return
        rows = [
            {
                "sev": w.severity.value.upper(),
                "code": w.code,
                "source": src,
                "stage": w.stage_id or "-",
                "msg": w.message,
            }
            for src, w in tagged
        ]
        cols = [
            {"name": "sev", "label": "Severity", "field": "sev", "align": "center"},
            {"name": "code", "label": "Code", "field": "code", "align": "left"},
            {"name": "source", "label": "Source", "field": "source", "align": "left"},
            {"name": "stage", "label": "Stage", "field": "stage", "align": "left"},
            {"name": "msg", "label": "Message", "field": "msg", "align": "left"},
        ]
        ui.table(columns=cols, rows=rows, row_key="code", pagination={"rowsPerPage": 0}).props(
            "flat bordered dense hide-bottom wrap-cells"
        ).classes("w-full")

    # ------------------------------------------------------------------
    # Workspace 1 Layout
    # ------------------------------------------------------------------
    diagnosis_strip()
    kpi_strip()

    with ui.column().classes("w-full gap-0.5 mt-1"):
        with ui.row().classes("w-full items-center justify-between px-0.5"):
            with ui.row().classes("items-center gap-2"):
                stage_count_label = ui.label("").classes("text-[11px] font-semibold text-slate-600")
                ui.button(
                    "+ Add Stage",
                    icon="add",
                    on_click=lambda: (
                        open_add_stage_dialog(
                            session,
                            session.active_slot.slot_id,
                            on_changed=lambda: ctx.on_slot_mutated(session.active_slot.slot_id) if session.active_slot else None,
                        )
                        if session.active_slot is not None
                        else None
                    ),
                ).props("flat dense size=sm no-caps color=primary")
                ui.button(
                    "+ Restore / Add ADC",
                    icon="memory",
                    on_click=lambda: (
                        (
                            session.restore_adc(session.active_slot.slot_id),
                            ctx.on_slot_mutated(session.active_slot.slot_id),
                        )
                        if (session.active_slot is not None and session.active_slot.doc.chain.adc is None)
                        else ui.notify("ADC endpoint is already present.", type="info")
                    ),
                ).props("flat dense size=sm no-caps color=deep-purple")
            ui.label("Click any stage card to edit").classes("text-[10px] text-slate-400 hidden sm:inline")

        with (
            ui.element("div")
            .props('id="corede-stage-wrap"')
            .classes("relative w-full bg-slate-50/70 border border-slate-200/80 rounded")
        ):
            ui.html(
                '<svg id="corede-stage-threads" class="corede-stage-threads" aria-hidden="true"></svg>',
                sanitize=False,
            ).classes("corede-stage-threads-host")
            stage_cards_row = ui.row().props('id="corede-stage-cards"').classes("w-full items-stretch")

    def _on_subtab_change(val: str) -> None:
        design_subtab["value"] = val
        refresh_display()

    with ui.tabs(value="ladder").props(
        "dense inline-label align=left"
    ).classes("w-full bg-slate-50 border border-slate-200 rounded mt-1") as sub_tabs:
        st_ladder = ui.tab("ladder", label="RF Level Ladder & Stage Table", icon="stacked_line_chart")
        st_budget = ui.tab("budget", label="Frequency Response & Budget", icon="analytics")

    with ui.tab_panels(sub_tabs, value=st_ladder).classes("w-full p-1"):
        with ui.tab_panel(st_ladder).classes("p-0"):
            with ui.element("div").classes("corede-plot-scroll w-full").props('id="corede-ladder"'):
                ladder_plot = ui.plotly(
                    plot_empty_state("RF Level Ladder", "Select or create a design to view the RF Level Ladder.")
                ).classes("w-full")
            with ui.row().classes("w-full items-center justify-between mt-2 flex-wrap gap-2"):
                ui.label("Stage-by-Stage Power & Closed-Sum Bottleneck Table").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    for grp_name in STAGE_TABLE_GROUPS:
                        ui.checkbox(
                            grp_name,
                            value=True,
                            on_change=lambda e, g=grp_name: (
                                active_table_groups.__setitem__(g, bool(e.value)),
                                setattr(stage_table_el, "columns", _visible_stage_columns()) if stage_table_el else None,
                                stage_table_el.update() if stage_table_el else None,
                            ),
                        ).props("dense")
            with ui.element("div").classes("w-full overflow-x-auto"):
                stage_table_el = (
                    ui.table(
                        columns=_visible_stage_columns(),
                        rows=[],
                        row_key="stage_id",
                        pagination={"rowsPerPage": 0},
                    )
                    .props("flat bordered dense hide-bottom")
                    .classes("corede-stage-table w-full")
                )
                stage_table_el.add_slot(
                    "body-cell-stage",
                    """
                    <q-td :props="props" :class="{'corede-row-selected': props.row.is_selected}">
                      <button v-if="props.row.editable_stage" type="button" :data-editable-stage="props.row.editable_stage"
                        class="text-blue-800 underline text-left"
                        :aria-pressed="props.row.is_selected">{{ props.value }}</button>
                      <span v-else>{{ props.value }}</span>
                    </q-td>
                    """,
                )
                stage_table_el.on(
                    "click",
                    lambda event: ctx.on_select_stage(event.args, True),
                    js_handler="""(event) => {
                        const button = event.target.closest('button[data-editable-stage]');
                        if (button) emit(button.dataset.editableStage);
                    }""",
                )
            with ui.expansion("Solver AuditWarnings", icon="warning").props('id="corede-warnings-section"').classes("w-full mt-2"):
                warnings_panel()

        with ui.tab_panel(st_budget).classes("p-0"):
            budget_summary_panel()
            freq_plot = ui.plotly(
                plot_empty_state("Frequency Response", "Evaluating frequency response...")
            ).classes("w-full mt-2")
            sfdr_plot = ui.plotly(
                plot_empty_state("Dynamic Range / SFDR Waterfall", "Evaluating SFDR waterfall...")
            ).classes("w-full mt-2")

    def refresh_display() -> None:
        sl = session.active_slot
        diagnosis_strip.refresh()
        kpi_strip.refresh()
        _build_or_update_stage_strip()
        if sl is None or sl.last_cascade is None:
            return
        chain = sl.last_resolved_chain or sl.doc.chain
        if ctx.active_workspace != "design":
            return
        if design_subtab["value"] == "ladder":
            if ladder_plot is not None:
                ladder_plot.update_figure(
                    plot_level_ladder(
                        chain,
                        sl.last_cascade,
                        freq_idx=sl.freq_idx,
                        max_blocker_dbm=float(sl.doc.scenario.max_blocker_dbm),
                        corner_temp_c=sl.doc.reference_view.ladder_corner_c,
                        adc_interface=sl.last_adc_res,
                    )
                )
            if stage_table_el is not None:
                stage_table_el.rows = _stage_table_rows()
                stage_table_el.columns = _visible_stage_columns()
                stage_table_el.update()
            warnings_panel.refresh()
        elif design_subtab["value"] == "budget":
            budget_summary_panel.refresh()
            caches = session.ensure_domain(sl.slot_id, "budget")
            if freq_plot is not None:
                freq_plot.update_figure(plot_frequency_response(sl.last_cascade, budget=caches.budget))
            if sfdr_plot is not None:
                sfdr_plot.update_figure(plot_sfdr_waterfall(sl.last_cascade, spec=sl.doc.requirements.spec))

    sub_tabs.on_value_change(lambda e: _on_subtab_change(str(e.value)))

    def refresh_full() -> None:
        refresh_display()
        drawer_content.refresh()

    return refresh_full, refresh_display, drawer_content.refresh
