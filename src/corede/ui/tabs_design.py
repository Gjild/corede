"""Workspace 1 — Design & Ladder (KPI cards, wrapping stage strip, drawer, ladder, table, budget, warnings).

Zero RF physics math: delegates all physics & table/plot generation to ``corede.engine`` and ``corede.render``.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np
from nicegui import ui

from corede.engine import (
    LNA,
    ComplianceStatus,
    FilterBranch,
    Mixer,
    RFNode,
    StageGroupMeta,
    SwitchedBank,
    build_evaluation_identity,
    create_generic_stage,
)
from corede.render import (
    StageTableRow,
    build_stage_table,
    plot_empty_state,
    plot_frequency_response,
    plot_level_ladder,
    plot_sfdr_waterfall,
)
from corede.render.suite_presentation import frequency_mhz, noise_source_diagnostic_lines, suite_path_label, suite_status_label
from corede.ui.stage_editor import (
    open_add_stage_dialog,
    render_adc_drawer_actions,
    render_stage_evidence_panel,
    render_stage_structural_actions,
)
from corede.ui.evidence_dialog import bench_nf_origin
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

_ACTIVATE_STAGE_ON_KEY = """event => {
    if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        if (!event.repeat) event.currentTarget.click();
    }
}"""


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
    restore_adc_btn: Any = None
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
                    _is_prov = st_val in (
                        ComplianceStatus.PROVISIONAL_ESTIMATED,
                        ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
                    )
                    col = (
                        "positive"
                        if st_val == ComplianceStatus.PASS
                        else ("negative" if st_val in (ComplianceStatus.FAIL, ComplianceStatus.INVALID) else ("amber-3" if _is_prov else "blue-grey-8"))
                    )
                    tcol = "dark" if col == "amber-3" else "white"
                    label = f"Previous run: {suite_status_label(st_val)}" if sl.result_stale else f"Governing: {suite_status_label(st_val)}"
                    ui.badge(label, color=col, text_color=tcol).props("dense").tooltip(st_val.value)
                    record = sl.last_record
                    if not sl.result_stale and record.overall_status in (
                        ComplianceStatus.PROVISIONAL_ESTIMATED, ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE, ComplianceStatus.UNEVALUATED,
                        ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH,
                    ):
                        why_title = "Why provisional?" if record.overall_status.value.startswith("PROVISIONAL") else "Why open?"
                        with ui.button(why_title, icon="help_outline").props("flat dense size=xs no-caps color=indigo-8"):
                            with ui.menu().classes("p-3 max-w-lg bg-white"):
                                open_rows = [row for row in record.target_rows if row.status not in (ComplianceStatus.PASS, ComplianceStatus.NOT_APPLICABLE)]
                                if not open_rows:
                                    ui.label("No enabled governing target has a result. Review targets in Sign-Off.").classes("text-xs text-slate-700")
                                stage_names = {stage.id: stage.name or stage.id for stage in sl.doc.chain.stages}
                                for row in open_rows:
                                    detail_txt = row.note or row.evidence_status
                                    if "PARTIAL_FREQ_COVERAGE" in detail_txt and record.warnings:
                                        cov_warns = [w.message for w in record.warnings if w.code == "COMPLIANCE_PARTIAL_FREQ_COVERAGE"]
                                        if cov_warns:
                                            detail_txt = f"{detail_txt} — {cov_warns[0]}"
                                    with ui.column().classes("w-full gap-0.5 py-1 border-b border-slate-100"):
                                        ui.label(f"{row.metric} · {suite_status_label(row.status)}").classes("text-xs font-semibold text-slate-900")
                                        ui.label(detail_txt).classes("text-xs text-slate-700")
                                        with ui.row().classes("gap-1 flex-wrap"):
                                            for sid in row.affected_stages:
                                                if sid in stage_names:
                                                    ui.button(
                                                        f"Evidence for {stage_names[sid]}", on_click=lambda sid=sid: ctx.on_select_stage(sid, True),
                                                    ).props("flat dense size=xs no-caps color=primary")
                                ui.button("Review governing targets and audits", on_click=lambda: ctx.on_switch_workspace("signoff")).props("flat dense size=xs no-caps color=indigo mt-1")
                    ui.badge(f"Eval {sl.last_record.full_short_id}", color="blue-grey").props("outline dense")
                ui.badge(f"Rev {sl.doc.content_revision[:8]}", color="blue-grey").props("outline dense")
                if sl.suite_drill_context and sl.suite_drill_context.get("target_freq_hz") is not None:
                    tf_mhz = float(sl.suite_drill_context["target_freq_hz"]) / 1e6
                    sf_mhz = (
                        float(sl.suite_drill_context["sliced_freq_hz"]) / 1e6
                        if sl.suite_drill_context.get("sliced_freq_hz") is not None
                        else tf_mhz
                    )
                    exact_m = bool(sl.suite_drill_context.get("exact_freq_match", True))
                    slice_lbl = (
                        f"Sliced @ {sf_mhz:g} MHz"
                        if exact_m
                        else f"Local grid @ {sf_mhz:g} MHz · finding @ {tf_mhz:g} MHz"
                    )
                    ui.badge(slice_lbl, color="indigo").props("outline dense")
                if sl.is_dirty:
                    ui.badge("Unsaved", color="amber-8").props("outline dense")
                active_warns = [
                    (src, w) for src, w in session.aggregated_warnings(sl.slot_id)
                    if (w.severity.value if hasattr(w.severity, "value") else str(w.severity)).lower() in ("warning", "critical")
                ]
                if active_warns:
                    n_crit = sum(
                        1 for _, w in active_warns
                        if (w.severity.value if hasattr(w.severity, "value") else str(w.severity)).lower() == "critical"
                    )
                    w_col = "negative" if n_crit else "amber-3"
                    w_tcol = "white" if n_crit else "dark"
                    w_lbl = f"{len(active_warns)} RF warning{'s' if len(active_warns) != 1 else ''}"
                    if n_crit:
                        w_lbl = f"{n_crit} critical · {w_lbl}"
                    w_codes = ", ".join(dict.fromkeys(w.code for _, w in active_warns[:4]))
                    ui.button(
                        w_lbl,
                        icon="warning",
                        on_click=lambda: ui.run_javascript(
                            "(() => { const el = document.getElementById('corede-warnings-section');"
                            " if (!el) return; el.scrollIntoView({behavior:'smooth', block:'center'});"
                            " const hdr = el.querySelector('.q-expansion-item__container > .q-item');"
                            " if (hdr && el.getAttribute('aria-expanded') !== 'true') hdr.click(); })()"
                        ),
                    ).props(f"unelevated dense size=xs no-caps color={w_col} text-color={w_tcol}").tooltip(f"Active RF warnings: {w_codes}")
                if sl.last_error:
                    ui.badge(sl.last_error, color="negative").props("dense")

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
        grid_cols = "grid-cols-2 sm:grid-cols-4 lg:grid-cols-7" if len(cards) >= 7 else "grid-cols-2 sm:grid-cols-3 lg:grid-cols-6"
        with ui.element("div").classes(f"w-full grid {grid_cols} gap-1"):
            for title, data in cards:
                f_lim = data.get("f_lim_mhz")
                t_lim = data.get("t_lim_c")
                lim_parts: list[str] = []
                if f_lim is not None:
                    lim_parts.append(f"{f_lim:.1f} MHz")
                if t_lim is not None:
                    lim_parts.append(f"{t_lim:+.0f}°C")
                lim_s = f" @ {', '.join(lim_parts)}" if lim_parts else ""
                if title == "DC Power":
                    n_ch = int(data.get("n_channels") or 1)
                    dc_tot = data.get("dc_total_w")
                    sub_line = (
                        f"{float(dc_tot):.2f} W ({n_ch} ch)"
                        if (n_ch > 1 and dc_tot is not None)
                        else "Steady draw (1 ch)"
                    )
                elif title == "ADC Headroom":
                    sub_line = (
                        f"Ref: {', '.join(lim_parts)}"
                        if lim_parts
                        else "Point stimulus ref"
                    )
                else:
                    sub_line = f"@ {f_ref_mhz:.1f} MHz | Wst {data['worst']}{lim_s}"
                with ui.card().classes("min-w-0 px-2 py-1 bg-white border border-slate-200 shadow-none gap-0 overflow-hidden").tooltip(
                    f"{title}: {data['spot']} ({sub_line})"
                ):
                    ui.label(title).classes("w-full text-[9.5px] font-bold uppercase tracking-wider text-slate-500 truncate")
                    ui.label(f"{data['spot']}").classes("w-full text-sm font-bold text-slate-900 leading-tight truncate")
                    ui.label(sub_line).classes(
                        "w-full text-[9.5px] text-slate-600 leading-tight truncate"
                    )

    # ------------------------------------------------------------------
    # Wrapping Clickable Native Quasar Stage Strip (with Stage Groups)
    # ------------------------------------------------------------------
    collapsed_groups: set[str] = set()

    def _active_stage_groups(sl: Any) -> list[StageGroupMeta]:
        if sl is None or not sl.parent_suite_slot_id or not sl.parent_definition_id:
            return []
        ssl = session.suite_slots.get(sl.parent_suite_slot_id)
        if ssl is None:
            return []
        d_obj = next((d for d in ssl.suite.designs if d.definition_id == sl.parent_definition_id), None)
        return list(d_obj.stage_groups) if d_obj is not None else []

    def _open_manage_sections_dialog() -> None:
        sl = session.active_slot
        if sl is None or not sl.parent_suite_slot_id or not sl.parent_definition_id:
            ui.notify("Stage section grouping is available for suite-linked receivers.", type="info")
            return
        ssl = session.suite_slots.get(sl.parent_suite_slot_id)
        if ssl is None:
            return
        groups = _active_stage_groups(sl)
        box: dict[str, Any] = {"label": "Front End", "stage_ids": [s.id for s in sl.doc.chain.stages[:2]]}
        stage_opts = {s.id: f"{s.id} ({s.kind})" for s in sl.doc.chain.stages}
        with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4 bg-white"):
            ui.label("Manage Stage Sections (Navigational Only)").classes("text-base font-bold text-slate-900 mb-1")
            ui.label("Groups stages visually without changing flat solver topology or IDs.").classes("text-xs text-slate-500 mb-2")
            for idx, grp in enumerate(groups):
                with ui.row().classes("w-full items-center justify-between border border-slate-200 rounded p-1.5 mb-1"):
                    ui.label(f"{grp.label}: {', '.join(grp.stage_ids)}").classes("text-xs text-slate-800")
                    ui.button(
                        icon="delete",
                        color="negative",
                        on_click=lambda i=idx: (
                            session.update_receiver_stage_groups(
                                ssl.slot_id,
                                sl.parent_definition_id,  # type: ignore[arg-type]
                                [g for j, g in enumerate(groups) if j != i],
                            ),
                            dlg.close(),
                            _build_or_update_stage_strip(),
                        ),
                    ).props("flat dense round size=sm")
            ui.input("New Section Label", value=box["label"], on_change=lambda e: box.__setitem__("label", str(e.value or ""))).props("outlined dense").classes("w-full mt-2 mb-1")
            ui.select(options=stage_opts, value=box["stage_ids"], multiple=True, label="Stages in Section", on_change=lambda e: box.__setitem__("stage_ids", list(e.value or []))).props("outlined dense use-chips").classes("w-full mb-2")

            def _add_grp() -> None:
                if not box["stage_ids"]:
                    ui.notify("Select at least one stage.", type="warning")
                    return
                import uuid as _uuid

                next_groups = [
                    *groups,
                    StageGroupMeta(
                        group_id=f"grp_{_uuid.uuid4().hex[:6]}",
                        label=str(box["label"] or "Section").strip() or "Section",
                        stage_ids=list(box["stage_ids"]),
                    ),
                ]
                session.update_receiver_stage_groups(ssl.slot_id, sl.parent_definition_id, next_groups)  # type: ignore[arg-type]
                dlg.close()
                _build_or_update_stage_strip()

            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("Close", on_click=dlg.close).props("flat dense")
                ui.button("Add Section", icon="add", on_click=_add_grp).props("unelevated color=primary dense")
        dlg.open()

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
        eff_scen = session.effective_scenario(sl.slot_id)
        tbl = sl.table_data or build_stage_table(
            chain,
            casc,
            freq_idx=sl.freq_idx,
            max_blocker_dbm=float(eff_scen.max_blocker_dbm),
        )
        sl.table_data = tbl
        row_map = {r.stage_id: r for r in tbl.rows}
        if stage_count_label is not None:
            stage_count_label.set_text(
                f"{len(chain.stages)} stage(s)" + (" + ADC" if chain.adc is not None else " (no ADC)")
            )
        if restore_adc_btn is not None:
            restore_adc_btn.set_visibility(chain.adc is None)

        groups = _active_stage_groups(sl)
        stage_to_group: dict[str, StageGroupMeta] = {}
        for g in groups:
            for sid in g.stage_ids:
                stage_to_group[sid] = g

        with stage_cards_row:
            if groups:
                with ui.row().classes("w-full items-center gap-1.5 flex-wrap mb-1"):
                    ui.label("Sections:").classes("text-[10px] font-bold text-slate-500")
                    for g in groups:
                        is_col = g.group_id in collapsed_groups
                        ui.button(
                            f"{'▸' if is_col else '▾'} {g.label} ({len(g.stage_ids)})",
                            on_click=lambda gid=g.group_id: (
                                collapsed_groups.remove(gid) if gid in collapsed_groups else collapsed_groups.add(gid),
                                _build_or_update_stage_strip(),
                            ),
                        ).props("outline dense size=xs no-caps color=indigo")
                        ui.button(
                            "Duplicate",
                            icon="content_copy",
                            on_click=lambda grp=g: (
                                session.duplicate_stage_section(sl.slot_id, grp.stage_ids, group_label=f"{grp.label} Copy"),
                                ctx.on_slot_mutated(sl.slot_id),
                            ),
                        ).props("flat dense size=xs no-caps color=slate")

            if chain.antenna is not None:
                ant = chain.antenna
                sel_ant = "ring-2 ring-blue-600" if sl.selected_stage_id == "__ant__" else ""
                with (
                    ui.card()
                    .classes(
                        f"min-w-[104px] max-w-[132px] shrink-0 p-1.5 cursor-pointer border border-slate-300 bg-slate-50 gap-0 shadow-none overflow-hidden {sel_ant}"
                    )
                    .props('data-stage-id="__ant__" tabindex="0" role="button"')
                    .on("click", lambda: ctx.on_select_stage("__ant__", True))
                    .on("keydown", js_handler=_ACTIVATE_STAGE_ON_KEY)
                ) as card:
                    card.props["aria-label"] = f"Edit antenna {ant.name or ant.id}"
                    ui.label("ANTENNA").classes("w-full text-[9px] font-bold text-slate-500 truncate")
                    ui.label(ant.name or ant.id).classes("w-full min-w-0 text-xs font-bold text-slate-900 truncate").tooltip(ant.name or ant.id)
                    ui.label(f"VSWR {ant.vswr:.2f} | {ant.t_ant_mode}").classes("w-full min-w-0 text-[10px] text-slate-600 truncate")

            stage_warns_by_id: dict[str, list[Any]] = {}
            for _src, _w in session.aggregated_warnings(sl.slot_id):
                _sev = (_w.severity.value if hasattr(_w.severity, "value") else str(_w.severity)).lower()
                if _sev in ("warning", "critical") and _w.stage_id:
                    stage_warns_by_id.setdefault(_w.stage_id, []).append(_w)

            for st in chain.stages:
                grp = stage_to_group.get(st.id)
                if grp is not None and grp.group_id in collapsed_groups:
                    continue
                r = row_map.get(st.id)
                k_min = _stage_rollett_k(casc, st.id)
                st_warns = stage_warns_by_id.get(st.id, [])
                has_crit_w = any((w.severity.value if hasattr(w.severity, "value") else str(w.severity)).lower() == "critical" for w in st_warns)
                border_cls = (
                    "border-2 border-red-600 bg-red-50/40"
                    if has_crit_w
                    else ("border-2 border-amber-500 bg-amber-50/30" if st_warns else _stage_border_classes(st, r, k_min))
                )
                sel_ring = "ring-2 ring-blue-600" if sl.selected_stage_id == st.id else ""
                if r and r.is_reflective_stopband and r.delta_gt_db is not None:
                    g_txt = f"|S21| {r.delta_gt_db:+.1f} dB"
                    g_tip = (
                        f"Reflective stopband attenuation: |S21|={r.delta_gt_db:+.1f} dB "
                        f"(available gain G_A={r.g_a_db:+.1f} dB reflects power back to source)."
                    )
                else:
                    g_txt = f"G_A {r.g_a_db:+.1f} dB" if (r and r.g_a_db is not None) else ("BYP" if st.bypassed else "OSC")
                    g_tip = (
                        f"G_A={r.g_a_db:+.1f} dB" + (f" | ΔG_T={r.delta_gt_db:+.1f} dB" if r.delta_gt_db is not None else "")
                        if (r and r.g_a_db is not None)
                        else ""
                    )
                nf_txt = f"NF% {r.nf_contrib_pct:.0f}%" if (r and r.nf_contrib_pct is not None) else ""
                disp_name = st.name or st.id
                with (
                    ui.card()
                    .classes(f"min-w-[116px] max-w-[148px] shrink-0 p-1.5 cursor-pointer gap-0 shadow-none overflow-hidden {border_cls} {sel_ring}")
                    .props(f'data-stage-id="{st.id}" tabindex="0" role="button"')
                    .on("click", lambda sid=st.id: ctx.on_select_stage(sid, True))
                    .on("keydown", js_handler=_ACTIVATE_STAGE_ON_KEY)
                ) as card:
                    card.props["aria-label"] = f"Edit stage {disp_name}"
                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap min-w-0"):
                        ui.label(disp_name).classes("min-w-0 flex-1 text-[11px] font-bold text-slate-900 truncate").tooltip(
                            f"{disp_name} ({st.id})" if disp_name != st.id else st.id
                        )
                        with ui.row().classes("items-center gap-0.5 shrink-0 flex-nowrap"):
                            if st_warns:
                                ui.icon("warning", size="14px").classes(
                                    "text-red-600" if has_crit_w else "text-amber-600"
                                ).tooltip("; ".join(f"[{w.code}] {w.message}" for w in st_warns[:3]))
                            ui.badge(st.kind, color="blue-grey").props("outline dense")
                    g_lbl = ui.label(f"{g_txt} {nf_txt}".strip()).classes(
                        "w-full min-w-0 text-[10px] font-semibold text-amber-900 truncate"
                        if (r and r.is_reflective_stopband)
                        else "w-full min-w-0 text-[10px] text-slate-700 truncate"
                    )
                    if g_tip:
                        g_lbl.tooltip(g_tip)
                    if r and r.p1db_margin_db is not None:
                        m_cls = "text-red-700 font-bold" if r.p1db_margin_db < 0 else "text-slate-600"
                        ui.label(f"P1dB mgn {r.p1db_margin_db:+.1f} dB").classes(f"w-full min-w-0 text-[10px] truncate {m_cls}")

            if chain.adc is not None:
                adc = chain.adc
                adc_warns = stage_warns_by_id.get(adc.id, [])
                adc_crit = any((w.severity.value if hasattr(w.severity, "value") else str(w.severity)).lower() == "critical" for w in adc_warns)
                adc_border = (
                    "border-2 border-red-600 bg-red-50/40"
                    if adc_crit
                    else ("border-2 border-amber-500 bg-amber-50/40" if adc_warns else "border-2 border-purple-500 bg-purple-50/40")
                )
                sel_ring = "ring-2 ring-purple-600" if sl.selected_stage_id == "__adc__" else ""
                with (
                    ui.card()
                    .classes(
                        f"min-w-[118px] max-w-[152px] shrink-0 p-1.5 cursor-pointer gap-0 shadow-none overflow-hidden {adc_border} {sel_ring}"
                    )
                    .props('data-stage-id="__adc__" tabindex="0" role="button"')
                    .on("click", lambda: ctx.on_select_stage("__adc__", True))
                    .on("keydown", js_handler=_ACTIVATE_STAGE_ON_KEY)
                ) as card:
                    card.props["aria-label"] = f"Edit ADC {adc.name or adc.id}"
                    with ui.row().classes("w-full items-center justify-between gap-1 flex-nowrap min-w-0"):
                        ui.label("ADC ENDPOINT").classes("text-[9px] font-bold text-purple-800 truncate")
                        if adc_warns:
                            ui.icon("warning", size="14px").classes(
                                "text-red-600" if adc_crit else "text-amber-600"
                            ).tooltip("; ".join(f"[{w.code}] {w.message}" for w in adc_warns[:3]))
                    ui.label(adc.name or adc.id).classes("w-full min-w-0 text-xs font-bold text-slate-900 truncate").tooltip(adc.name or adc.id)
                    ui.label(f"fs={adc.fs_hz/1e9:.2g}G | NSD={adc.nsd_dbfs_hz:.0f}").classes("w-full min-w-0 text-[10px] text-slate-700 truncate")

        ui.run_javascript("window.__coredeInitStageThreads?.()")

    # ------------------------------------------------------------------
    # Stage Edit Drawer Content
    # ------------------------------------------------------------------
    @ui.refreshable
    def drawer_content() -> None:
        sl = session.active_slot
        if sl is None or ctx.active_workspace != "design" or ctx.ui_mode not in ("standalone", "member_drill", "suite"):
            return
        if ctx.ui_mode == "suite" and ctx.suite_tab != "receivers":
            return
        sid = _editable_stage_id(sl.selected_stage_id)
        if sid is None:
            ui.label("Click any stage card or table link to inspect & edit.").classes("text-xs text-slate-500")
            return

        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label(f"Edit Stage: {sid}").classes("text-sm font-bold text-slate-900")
            ui.button(icon="close", on_click=lambda: ctx.on_select_stage(None, False)).props("flat dense round size=sm")

        finding = ctx.suite_finding_returns.get(sl.parent_suite_slot_id or "", {})
        suite_slot = (
            session.active_suite_slot
            if ctx.ui_mode == "member_drill" or (ctx.ui_mode == "suite" and ctx.suite_tab == "receivers")
            else None
        )
        if (suite_slot is not None and suite_slot.slot_id == sl.parent_suite_slot_id
                and finding.get("target") == "receivers" and finding.get("definition_id") == sl.parent_definition_id
                and finding.get("stage_id") == sid and finding.get("service_id") == suite_slot.active_service_id):
            record = finding["baseline_record"]
            with ui.card().classes("w-full p-2 mb-2 bg-indigo-50 border border-indigo-200 gap-1"):
                ui.label(f"Suite finding · {finding['finding_label']}").classes("text-xs font-semibold")
                ui.label(suite_path_label(record, finding["instance_id"], finding["interface_id"] or "—")).classes("text-xs")
                if item := finding.get("noise_source_diagnostic"):
                    scope, comparison = noise_source_diagnostic_lines(item)
                    ui.label(f"{item['stage_label']} · {scope}").classes("text-xs")
                    ui.label(comparison).classes("text-xs")
                    ui.label("Use noise parameters or bench NF applicable to the presented stage source and frequency range.").classes("text-xs")
                elif finding.get("freq_hz") is not None:
                    corner = f" · {finding['temp_c']:+g} °C" if finding.get("temp_c") is not None else ""
                    ui.label(f"{frequency_mhz(finding['freq_hz'])} MHz RF{corner}").classes("text-xs")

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
            adc_draft: dict[str, float] = {}
            _ADC_MHZ_FIELDS = frozenset({"fs_hz", "f_adc_bw_hz"})
            for fname, lbl, lo, hi, step in (
                ("fs_hz", "Sample Rate fs (MHz)", 1.0, 20000.0, 50.0),
                ("f_adc_bw_hz", "Analog BW (MHz)", 1.0, 40000.0, 50.0),
                ("p_fs_dbm", "Full-Scale P_FS (dBm)", -10.0, 25.0, 0.5),
                ("nsd_dbfs_hz", "NSD (dBFS/Hz)", -175.0, -110.0, 1.0),
                ("enob", "ENOB (bits)", 4.0, 20.0, 0.5),
                ("sfdr_db", "SFDR (dB)", 30.0, 120.0, 1.0),
                ("z_in_diff_ohm", "Diff Input Z (Ω)", 25.0, 1000.0, 10.0),
                ("clock_skew_ps", "ADC Clock Skew (ps)", 0.0, 500.0, 1.0),
                ("dc_power_w", "DC Power (W)", 0.0, 30.0, 0.1),
            ):
                cur_v = getattr(adc, fname, None)
                scale = 1e6 if fname in _ADC_MHZ_FIELDS else 1.0
                disp_v = (float(cur_v) / scale) if cur_v is not None else None
                num = ui.number(
                    lbl,
                    value=round(disp_v, 6) if disp_v is not None else None,
                    min=lo,
                    max=hi,
                    step=step,
                    on_change=lambda e, f=fname, sc=scale: adc_draft.__setitem__(f, float(e.value) * sc) if e.value is not None else adc_draft.pop(f, None),
                ).props("outlined dense").classes("w-full mb-1.5")
                if cur_v is None:
                    num.props('placeholder="Unknown"')

            def _apply_adc_staged() -> None:
                if not adc_draft:
                    return
                try:
                    session.update_doc(
                        sl.slot_id,
                        lambda doc: doc.model_copy(
                            update={
                                "chain": doc.chain.model_copy(
                                    update={"adc": doc.chain.adc.model_copy(update=dict(adc_draft))}  # type: ignore[union-attr]
                                )
                            }
                        ),
                    )
                    adc_draft.clear()
                    ctx.on_slot_mutated(sl.slot_id)
                except Exception as exc:
                    ui.notify(f"ADC edit rejected: {exc}", type="negative")

            ui.button("Apply ADC Changes", icon="check", on_click=_apply_adc_staged).props(
                "unelevated color=primary dense size=sm no-caps"
            ).classes("w-full mt-1")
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

        # Dedicated SwitchedBank Editor
        if isinstance(stage, SwitchedBank):
            f_ref = (
                float(sl.last_cascade.freqs_rf_hz[sl.freq_idx])
                if sl.last_cascade is not None and sl.last_cascade.freqs_rf_hz.size > sl.freq_idx
                else 2.2e9
            )
            active_br = stage.select_branch_for_freq(f_ref)
            with ui.expansion(
                f"SwitchedBank Branches ({len(stage.branches)}) — Active @ {f_ref/1e6:g} MHz: {active_br.branch_id}",
                icon="alt_route",
                value=True,
            ).classes("w-full bg-slate-50 border border-slate-200 rounded mb-2"):
                with ui.column().classes("w-full p-2 gap-1.5"):
                    br_opts = {"__auto__": "Auto (by tune frequency)"}
                    for br in stage.branches:
                        br_opts[br.branch_id] = f"Force {br.branch_id} ({br.f_low_hz/1e6:g}–{br.f_high_hz/1e6:g} MHz)"
                    ui.select(
                        options=br_opts,
                        value=stage.active_branch_id or "__auto__",
                        label="Branch Selection Mode",
                        on_change=lambda e: (
                            session.update_switched_bank(
                                sl.slot_id,
                                stage.id,
                                lambda sb: sb.model_copy(
                                    update={"active_branch_id": None if str(e.value) == "__auto__" else str(e.value)}
                                ),
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    ).props("outlined dense").classes("w-full")

                    with ui.row().classes("w-full gap-1.5 flex-wrap"):
                        cj_ff = float(stage.c_junc_f) * 1e15 if stage.c_junc_f is not None else None
                        cj_in = ui.number("c_junc (fF)", value=cj_ff, min=0.0, max=10000.0, step=5.0).props("outlined dense clearable").classes("w-32")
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
                        ui.checkbox(
                            "Recombine Adjacent",
                            value=bool(stage.recombine_adjacent),
                            on_change=lambda e: (
                                session.update_stage_fields(sl.slot_id, stage.id, {"recombine_adjacent": bool(e.value)}),
                                ctx.on_slot_mutated(sl.slot_id),
                            ),
                        ).classes("text-xs")

                    def _add_branch() -> None:
                        existing_bids = {b.branch_id for b in stage.branches}
                        idx = len(stage.branches) + 1
                        while f"b{idx}" in existing_bids:
                            idx += 1
                        new_bid = f"b{idx}"
                        last_hi = max(b.f_high_hz for b in stage.branches)
                        f_lo = last_hi
                        f_hi = last_hi + 1.0e9
                        existing_sids = {s.id for s in sl.doc.chain.stages}
                        for s in sl.doc.chain.stages:
                            if isinstance(s, SwitchedBank):
                                existing_sids.update(sub.id for br in s.branches for sub in br.stages)
                        sub_id = f"{stage.id}_{new_bid}_bpf"
                        while sub_id in existing_sids:
                            sub_id = f"{sub_id}_x"
                        sub_node = create_generic_stage("filter", sub_id, f_min_hz=f_lo, f_max_hz=f_hi)
                        new_br = FilterBranch(branch_id=new_bid, f_low_hz=f_lo, f_high_hz=f_hi, stages=[sub_node])  # type: ignore[list-item]
                        session.update_switched_bank(
                            sl.slot_id,
                            stage.id,
                            lambda sb: sb.model_copy(update={"branches": [*sb.branches, new_br]}),
                        )
                        ctx.on_slot_mutated(sl.slot_id)

                    ui.button("+ Add Branch", icon="add", on_click=_add_branch).props("outline dense size=sm no-caps color=primary")

                    for b_idx, br in enumerate(stage.branches):
                        is_active = br.branch_id == active_br.branch_id
                        b_cls = "border-primary bg-blue-50/40" if is_active else "border-slate-200 bg-white"
                        with ui.card().classes(f"w-full p-2 border {b_cls} shadow-none gap-1"):
                            with ui.row().classes("w-full items-center justify-between gap-1 flex-wrap"):
                                ui.label(
                                    f"#{b_idx+1} {br.branch_id}" + (" [ACTIVE]" if is_active else "")
                                ).classes("text-xs font-bold text-slate-800")
                                with ui.row().classes("gap-0.5"):
                                    if b_idx > 0:
                                        ui.button(
                                            icon="arrow_upward",
                                            on_click=lambda i=b_idx: (
                                                session.update_switched_bank(
                                                    sl.slot_id,
                                                    stage.id,
                                                    lambda sb: sb.model_copy(
                                                        update={
                                                            "branches": [
                                                                sb.branches[i] if k == i - 1 else (sb.branches[i - 1] if k == i else sb.branches[k])
                                                                for k in range(len(sb.branches))
                                                            ]
                                                        }
                                                    ),
                                                ),
                                                ctx.on_slot_mutated(sl.slot_id),
                                            ),
                                        ).props("flat dense round size=xs")
                                    if b_idx < len(stage.branches) - 1:
                                        ui.button(
                                            icon="arrow_downward",
                                            on_click=lambda i=b_idx: (
                                                session.update_switched_bank(
                                                    sl.slot_id,
                                                    stage.id,
                                                    lambda sb: sb.model_copy(
                                                        update={
                                                            "branches": [
                                                                sb.branches[i + 1] if k == i else (sb.branches[i] if k == i + 1 else sb.branches[k])
                                                                for k in range(len(sb.branches))
                                                            ]
                                                        }
                                                    ),
                                                ),
                                                ctx.on_slot_mutated(sl.slot_id),
                                            ),
                                        ).props("flat dense round size=xs")
                                    if len(stage.branches) > 1:
                                        ui.button(
                                            icon="delete",
                                            color="negative",
                                            on_click=lambda bid=br.branch_id: (
                                                session.update_switched_bank(
                                                    sl.slot_id,
                                                    stage.id,
                                                    lambda sb: sb.model_copy(
                                                        update={
                                                            "branches": [b for b in sb.branches if b.branch_id != bid],
                                                            "active_branch_id": None if sb.active_branch_id == bid else sb.active_branch_id,
                                                        }
                                                    ),
                                                ),
                                                ctx.on_slot_mutated(sl.slot_id),
                                            ),
                                        ).props("flat dense round size=xs")

                            with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                                f_lo_in = ui.number("f_low (MHz)", value=float(br.f_low_hz) / 1e6, min=0.001, step=10.0).props("outlined dense").classes("w-28")
                                f_hi_in = ui.number("f_high (MHz)", value=float(br.f_high_hz) / 1e6, min=0.001, step=10.0).props("outlined dense").classes("w-28")

                                def _upd_branch(idx: int = b_idx, w_lo: Any = f_lo_in, w_hi: Any = f_hi_in) -> None:
                                    if w_lo.value is None or w_hi.value is None:
                                        return
                                    try:
                                        new_brs = [b.model_dump(mode="python") for b in stage.branches]
                                        new_brs[idx]["f_low_hz"] = float(w_lo.value) * 1e6
                                        new_brs[idx]["f_high_hz"] = float(w_hi.value) * 1e6
                                        session.update_stage_fields(sl.slot_id, stage.id, {"branches": new_brs})
                                        ctx.on_slot_mutated(sl.slot_id)
                                    except Exception as exc:
                                        ui.notify(str(exc), type="negative")

                                f_lo_in.on("blur", lambda _, fn=_upd_branch: fn())
                                f_hi_in.on("blur", lambda _, fn=_upd_branch: fn())

                            # Sub-stages inside branch
                            for sub in br.stages:
                                with ui.row().classes("w-full items-center justify-between bg-slate-50 rounded px-1.5 py-0.5 gap-1 flex-wrap"):
                                    ui.label(f"{sub.id} ({sub.kind})").classes("text-[10px] font-semibold text-slate-700")
                                    with ui.row().classes("items-center gap-1"):
                                        if hasattr(sub, "insertion_loss_db"):
                                            il_in = ui.number("IL (dB)", value=float(getattr(sub, "insertion_loss_db")), step=0.2).props("outlined dense").classes("w-20")
                                            il_in.on(
                                                "blur",
                                                lambda _, w=il_in, bid=br.branch_id, sid_sub=sub.id: (
                                                    session.update_bank_substage_fields(
                                                        sl.slot_id, stage.id, bid, sid_sub, {"insertion_loss_db": float(w.value or 0.0)}
                                                    ),
                                                    ctx.on_slot_mutated(sl.slot_id),
                                                ),
                                            )
                                        elif hasattr(sub, "gain_db"):
                                            g_in = ui.number("Gain (dB)", value=float(getattr(sub, "gain_db")), step=0.5).props("outlined dense").classes("w-20")
                                            g_in.on(
                                                "blur",
                                                lambda _, w=g_in, bid=br.branch_id, sid_sub=sub.id: (
                                                    session.update_bank_substage_fields(
                                                        sl.slot_id, stage.id, bid, sid_sub, {"gain_db": float(w.value or 0.0)}
                                                    ),
                                                    ctx.on_slot_mutated(sl.slot_id),
                                                ),
                                            )
                                        ui.button(
                                            icon="close",
                                            color="negative",
                                            on_click=lambda bid=br.branch_id, sid_sub=sub.id: (
                                                session.delete_bank_substage(sl.slot_id, stage.id, bid, sid_sub),
                                                ctx.on_slot_mutated(sl.slot_id),
                                            ),
                                        ).props("flat dense round size=xs")

                            with ui.row().classes("w-full items-center gap-1"):
                                for add_k, add_lbl in (("filter", "+ Filter"), ("lna", "+ LNA"), ("dsa", "+ DSA")):
                                    ui.button(
                                        add_lbl,
                                        on_click=lambda bid=br.branch_id, k=add_k: (
                                            session.add_stage_to_bank_branch(sl.slot_id, stage.id, bid, k),
                                            ctx.on_slot_mutated(sl.slot_id),
                                        ),
                                    ).props("flat dense size=xs no-caps color=primary")

        # Typed Grouped Stage Inspector & Explicit Unknown State (Staged Multi-Field Apply)
        draft_scalars: dict[str, Any] = {}
        draft_clear: set[str] = set()
        draft_meta: dict[str, Any] = {"source": None, "note": ""}
        draft_noise_params: dict[str, Any] = {
            "f_min_db": float(stage.f_min_db) if isinstance(stage, LNA) and stage.f_min_db is not None else None,
            "gamma_mag": abs(stage.gamma_opt) if isinstance(stage, LNA) and stage.gamma_opt is not None else None,
            "gamma_deg": (
                math.degrees(cmath.phase(stage.gamma_opt))
                if isinstance(stage, LNA) and stage.gamma_opt is not None
                else None
            ),
            "rn_ohm": float(stage.rn_ohm) if isinstance(stage, LNA) and stage.rn_ohm is not None else None,
            "dirty": False,
        }
        mixer_controls: dict[str, str] = {}
        mixer_frequencies = {"lo_freq_hz": "fixed_lo", "if_freq_hz": "tuned_if"}

        _NULLABLE_RATINGS = frozenset({"iip3_dbm", "iip2_dbm", "p1db_dbm", "p_max_cw_dbm"})
        _CONSUMED_FIELDS = frozenset(
            {"gain_db", "gain_delta_db", "insertion_loss_db", "conversion_gain_db", "attenuation_db", "nf_db", "iip3_dbm", "p1db_dbm", "p_max_cw_dbm", "dc_power_w", "lo_freq_hz", "if_freq_hz", "r_irm_db"}
        )
        _FIELD_TO_PROV_GROUP = {
            "gain_db": "s_params",
            "insertion_loss_db": "s_params",
            "conversion_gain_db": "s_params",
            "gain_delta_db": "s_params",
            "nf_db": "nf",
            "f_min_db": "nf",
            "gamma_opt": "nf",
            "rn_ohm": "nf",
            "iip3_dbm": "iip3",
            "iip2_dbm": "iip2",
            "p1db_dbm": "p1db",
            "p_max_cw_dbm": "p_max_cw",
            "dc_power_w": "dc_power",
        }
        _FIELD_MAP = {row[0]: row for row in EDITABLE_STAGE_FIELDS}
        _SECTIONS: list[tuple[str, str, list[str], bool]] = [
            ("Identity & Ports", "badge", ["z0_ohm", "vswr", "vswr_in", "vswr_out", "impedance_ratio_nz", "amp_imbalance_db", "phase_imbalance_deg", "length_m"], False),
            ("Frequency & Transfer", "tune", ["gain_db", "gain_delta_db", "insertion_loss_db", "conversion_gain_db", "attenuation_db", "f_low_hz", "f_high_hz", "order", "stopband_floor_db", "lo_freq_hz", "if_freq_hz", "r_irm_db", "switch_loss_db", "switch_isolation_db"], True),
            ("Noise & Linearity", "graphic_eq", ["nf_db", "iip3_dbm", "iip2_dbm", "p1db_dbm", "gain_tempco_db_per_c", "nf_tempco_db_per_c"], True),
            ("Operating States & Ratings", "security", ["p_max_cw_dbm", "clamping_threshold_dbm", "lo_drive_nom_dbm"], False),
            ("Power", "bolt", ["dc_power_w"], False),
        ]

        def _prov_badge_for(fname: str, cur_v: Any) -> tuple[str, str]:
            if cur_v is None and fname in _NULLABLE_RATINGS:
                return ("Unknown", "warning")
            grp = _FIELD_TO_PROV_GROUP.get(fname)
            if grp is None:
                return ("Param", "slate")
            if grp == "nf" and (origin := bench_nf_origin(sl.doc, stage)) is not None:
                return origin.replace("_", " ").capitalize(), {
                    "measured": "positive", "synthetic": "deep-purple", "unknown": "warning",
                }.get(origin, "amber-8")
            prov = stage.get_param_provenance(grp)
            if prov.is_synthetic:
                return ("Synthetic", "deep-purple")
            mapping = {
                "evb_measured": ("Measured", "positive"),
                "sparam": ("S-Param", "teal"),
                "datasheet": ("Datasheet", "primary"),
                "estimated": ("Estimated", "amber-8"),
                "unknown": ("Unknown", "warning"),
                "analytical": ("Analytical", "blue-grey"),
            }
            return mapping.get(prov.source, (prov.source, "slate"))

        for sec_title, sec_icon, sec_fields, default_open in _SECTIONS:
            visible_fields: list[str] = []
            for fn in sec_fields:
                if fn not in _FIELD_MAP and fn != "z0_ohm":
                    continue
                if stage.is_sparam_backed and fn in ("gain_db", "insertion_loss_db", "conversion_gain_db"):
                    continue
                if fn == "gain_delta_db" and not stage.is_sparam_backed:
                    continue
                if hasattr(stage, fn):
                    visible_fields.append(fn)

            has_mixer_selects = sec_title == "Frequency & Transfer" and isinstance(stage, Mixer)
            has_identity_txt = sec_title == "Identity & Ports"
            if not visible_fields and not has_mixer_selects and not has_identity_txt:
                continue

            with ui.expansion(sec_title, icon=sec_icon, value=default_open).classes("w-full border border-slate-200 rounded mb-1.5 bg-white"):
                with ui.column().classes("w-full p-2 gap-1.5"):
                    if has_identity_txt:
                        name_in = ui.input(
                            "Stage Name",
                            value=stage.name or "",
                            on_change=lambda e: draft_scalars.__setitem__("__name", str(e.value or "")),
                        ).props("outlined dense").classes("w-full")
                        pn_in = ui.input(
                            "Part Number",
                            value=stage.part_number or "",
                            on_change=lambda e: draft_scalars.__setitem__("__part_number", str(e.value or "").strip() or None),
                        ).props("outlined dense").classes("w-full")
                        del name_in, pn_in
                    if has_mixer_selects and isinstance(stage, Mixer):
                        lo_mode_select = ui.select(
                            options={"fixed_lo": "fixed_lo (Spot/Instantaneous Dwell)", "tuned_if": "tuned_if (Swept-LO Constant IF)"},
                            value=stage.lo_mode,
                            label="Mixer LO Mode",
                            on_change=lambda e: mixer_controls.__setitem__("lo_mode", str(e.value)),
                        ).props("outlined dense").classes("w-full")
                        ui.select(
                            options={"low": "Low-Side LO", "high": "High-Side LO"},
                            value=stage.lo_side,
                            label="LO Side",
                            on_change=lambda e: mixer_controls.__setitem__("lo_side", str(e.value)),
                        ).props("outlined dense").classes("w-full")
                        ui.select(
                            options={"diff": "Difference (|f_RF - f_LO|)", "sum": "Sum (f_RF + f_LO)"},
                            value=stage.mixing_mode,
                            label="Mixing Mode",
                            on_change=lambda e: mixer_controls.__setitem__("mixing_mode", str(e.value)),
                        ).props("outlined dense").classes("w-full")

                    _STAGE_MHZ_FIELDS = frozenset({"lo_freq_hz", "if_freq_hz", "f_low_hz", "f_high_hz"})
                    for fn in visible_fields:
                        if fn == "z0_ohm":
                            lbl, lo, hi, step = ("Port Z0 (Ω)", 1.0, 1000.0, 5.0)
                        else:
                            _, lbl, lo, hi, step = _FIELD_MAP[fn]
                        is_mhz = fn in _STAGE_MHZ_FIELDS
                        if is_mhz:
                            lbl = lbl.replace("(Hz)", "(MHz)")
                            lo, hi, step = lo / 1e6, hi / 1e6, max(0.1, step / 1e6)
                        cur_v = getattr(stage, fn, None)
                        if cur_v is None and fn == "gain_delta_db" and stage.is_sparam_backed:
                            cur_v = 0.0
                        badge_txt, badge_col = _prov_badge_for(fn, cur_v)
                        with ui.row().classes("w-full items-center justify-between gap-1") as field_header:
                            with ui.row().classes("items-center gap-1"):
                                ui.label(lbl).classes("text-[11px] font-semibold text-slate-800")
                                ui.badge(badge_txt, color=badge_col).props("outline dense")
                                if fn in _CONSUMED_FIELDS:
                                    ui.badge("Consumed", color="indigo").props("outline dense")
                            if cur_v is not None and fn in _NULLABLE_RATINGS:
                                ui.button(
                                    "Clear to Unknown",
                                    on_click=lambda f=fn: (
                                        draft_clear.add(f),
                                        draft_scalars.pop(f, None),
                                        ui.notify(f"{f} staged to clear to Unknown — click Apply Changes.", type="info"),
                                    ),
                                ).props("flat dense size=xs no-caps color=amber-9")

                        disp_val = (round(float(cur_v) / 1e6, 6) if is_mhz else float(cur_v)) if cur_v is not None else None
                        scale = 1e6 if is_mhz else 1.0
                        num = ui.number(
                            value=disp_val,
                            min=lo,
                            max=hi,
                            step=step,
                            on_change=lambda e, f=fn, sc=scale: (
                                draft_scalars.__setitem__(f, int(round(float(e.value))) if f == "order" else float(e.value) * sc),
                                draft_clear.discard(f),
                            ) if e.value is not None else (
                                draft_scalars.__setitem__(f, None) if f in mixer_frequencies else draft_scalars.pop(f, None)
                            ),
                        ).props("outlined dense").classes("w-full")
                        num.props["aria-label"] = lbl
                        if isinstance(stage, Mixer) and fn in mixer_frequencies:
                            mode = mixer_frequencies[fn]
                            field_header.bind_visibility_from(lo_mode_select, "value", lambda value, m=mode: value == m)
                            num.bind_visibility_from(lo_mode_select, "value", lambda value, m=mode: value == m)
                        if cur_v is None:
                            num.props('placeholder="Unknown — enter value to set"')

                    if sec_title == "Noise & Linearity" and isinstance(stage, LNA):
                        has_np = stage.f_min_db is not None and stage.gamma_opt is not None and stage.rn_ohm is not None
                        with ui.expansion(
                            "Source-Mismatch Noise Params (F_min, Γ_opt, R_n)" + (" · Active" if has_np else ""),
                            icon="settings_input_antenna",
                            value=has_np,
                        ).classes("w-full bg-slate-50 border border-slate-200 rounded mt-1"):
                            with ui.column().classes("w-full p-2 gap-1.5"):
                                ui.label(
                                    "Optional 2-port scalar noise parameters override 50 Ω scalar NF under source mismatch (|Γ_S| > 0.05). Enter all values together."
                                ).classes("text-[11px] text-slate-600")
                                with ui.row().classes("w-full gap-1.5"):
                                    ui.number(
                                        "F_min (dB)",
                                        value=draft_noise_params["f_min_db"],
                                        min=0.0,
                                        max=30.0,
                                        step=0.1,
                                        on_change=lambda e: (
                                            draft_noise_params.__setitem__("f_min_db", float(e.value) if e.value is not None else None),
                                            draft_noise_params.__setitem__("dirty", True),
                                        ),
                                    ).props("outlined dense clearable").classes("flex-1")
                                    ui.number(
                                        "R_n (Ω)",
                                        value=draft_noise_params["rn_ohm"],
                                        min=0.0,
                                        max=1000.0,
                                        step=1.0,
                                        on_change=lambda e: (
                                            draft_noise_params.__setitem__("rn_ohm", float(e.value) if e.value is not None else None),
                                            draft_noise_params.__setitem__("dirty", True),
                                        ),
                                    ).props("outlined dense clearable").classes("flex-1")
                                with ui.row().classes("w-full gap-1.5"):
                                    ui.number(
                                        "|Γ_opt|",
                                        value=round(draft_noise_params["gamma_mag"], 4) if draft_noise_params["gamma_mag"] is not None else None,
                                        min=0.0,
                                        max=0.99,
                                        step=0.02,
                                        on_change=lambda e: (
                                            draft_noise_params.__setitem__("gamma_mag", float(e.value) if e.value is not None else None),
                                            draft_noise_params.__setitem__("dirty", True),
                                        ),
                                    ).props("outlined dense clearable").classes("flex-1")
                                    ui.number(
                                        "∠Γ_opt (deg)",
                                        value=round(draft_noise_params["gamma_deg"], 2) if draft_noise_params["gamma_deg"] is not None else None,
                                        min=-180.0,
                                        max=180.0,
                                        step=5.0,
                                        on_change=lambda e: (
                                            draft_noise_params.__setitem__("gamma_deg", float(e.value) if e.value is not None else None),
                                            draft_noise_params.__setitem__("dirty", True),
                                        ),
                                    ).props("outlined dense clearable").classes("flex-1")
                                if has_np:
                                    ui.button(
                                        "Clear Noise Params",
                                        on_click=lambda: (
                                            draft_clear.update(("f_min_db", "gamma_opt", "rn_ohm")),
                                            draft_noise_params.update({"f_min_db": None, "gamma_mag": None, "gamma_deg": None, "rn_ohm": None, "dirty": False}),
                                            ui.notify("Noise parameters staged to clear — click Apply Changes.", type="info"),
                                        ),
                                    ).props("flat dense size=xs no-caps color=amber-9")

        # Provenance & Staged Apply Footer (non-overlapping natural flow below scrollable sections)
        with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2 mt-2 gap-1.5 shadow-sm"):
            ui.label("Commit Parameter Edits with Provenance").classes("text-[11px] font-bold text-slate-700")
            with ui.row().classes("w-full gap-1.5"):
                ui.select(
                    options={"datasheet": "Datasheet", "estimated": "Estimated", "evb_measured": "Measured (EVB/Bench)", "unknown": "Unknown"},
                    value=draft_meta["source"],
                    label="Edit Provenance",
                    on_change=lambda e: draft_meta.__setitem__("source", e.value),
                ).props("outlined dense").classes("w-44")
                ui.input(
                    "Source / Note",
                    value=draft_meta["note"],
                    on_change=lambda e: draft_meta.__setitem__("note", str(e.value or "")),
                ).props("outlined dense").classes("flex-1")
            ui.label("Choose evidence for changed ratings. Untouched ratings keep their provenance.").classes("text-xs text-slate-600")

            def _apply_staged_stage_edits() -> None:
                try:
                    scalar_changes: dict[str, Any] = {
                        field: value for field, value in draft_scalars.items()
                        if not field.startswith("__") and field not in ("z0_ohm", *mixer_frequencies)
                        and value != getattr(stage, field)
                    }
                    if isinstance(stage, LNA) and draft_noise_params["dirty"]:
                        np_fmin = draft_noise_params["f_min_db"]
                        np_rn = draft_noise_params["rn_ohm"]
                        np_gmag = draft_noise_params["gamma_mag"]
                        np_gdeg = draft_noise_params["gamma_deg"]
                        if all(v is None for v in (np_fmin, np_rn, np_gmag, np_gdeg)):
                            draft_clear.update(("f_min_db", "gamma_opt", "rn_ohm"))
                        else:
                            if np_fmin is None or np_rn is None or np_gmag is None:
                                ui.notify("Enter F_min (dB), |Γ_opt|, and R_n (Ω) together (∠Γ_opt defaults to 0°).", type="warning")
                                return
                            if not (0.0 <= float(np_gmag) < 1.0):
                                ui.notify("|Γ_opt| must be in [0, 1).", type="warning")
                                return
                            ang_rad = math.radians(float(np_gdeg or 0.0))
                            gopt_c = complex(float(np_gmag) * math.cos(ang_rad), float(np_gmag) * math.sin(ang_rad))
                            scalar_changes["f_min_db"] = float(np_fmin)
                            scalar_changes["gamma_opt"] = gopt_c
                            scalar_changes["rn_ohm"] = float(np_rn)
                            draft_clear.difference_update(("f_min_db", "gamma_opt", "rn_ohm"))
                    requires_provenance = any(
                        (group := _FIELD_TO_PROV_GROUP.get(field)) is not None
                        and (group != "s_params" or not stage.is_sparam_backed)
                        for field in scalar_changes
                    )
                    if requires_provenance and draft_meta["source"] is None:
                        ui.notify("Choose Edit Provenance for your changed ratings before applying.", type="warning")
                        return
                    updates: dict[str, Any] = dict(mixer_controls)
                    for draft_key, field in (("__name", "name"), ("__part_number", "part_number"), ("z0_ohm", "z0_ohm")):
                        if draft_key in draft_scalars:
                            updates[field] = draft_scalars[draft_key]
                    if isinstance(stage, Mixer):
                        mode = mixer_controls.get("lo_mode", stage.lo_mode)
                        field = "if_freq_hz" if mode == "tuned_if" else "lo_freq_hz"
                        if field in draft_scalars:
                            updates[field] = draft_scalars[field]
                    updates = {field: value for field, value in updates.items() if value != getattr(stage, field)}
                    if not (updates or scalar_changes or draft_clear):
                        return
                    src_lit = cast(Literal["datasheet", "estimated", "evb_measured", "unknown"], draft_meta["source"] or "unknown")
                    session.update_stage_fields(
                        sl.slot_id, stage.id, updates, scalar_updates=scalar_changes,
                        clear_fields=sorted(draft_clear), source=src_lit, note=draft_meta["note"] or None,
                    )
                    draft_scalars.clear()
                    draft_clear.clear()
                    ctx.on_slot_mutated(sl.slot_id)
                except Exception as exc:
                    ui.notify(f"Stage edit rejected: {exc}", type="negative")

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Reset", on_click=lambda: drawer_content.refresh()).props("flat dense size=sm no-caps")
                ui.button("Apply Changes", icon="check", on_click=_apply_staged_stage_edits).props(
                    "unelevated color=primary dense size=sm no-caps"
                )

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
                    "Add Stage",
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
                restore_adc_btn = ui.button(
                    "Restore / Add ADC",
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
                ui.button(
                    "Manage Sections",
                    icon="folder_open",
                    on_click=_open_manage_sections_dialog,
                ).props("flat dense size=sm no-caps color=indigo")
            ui.label("Click any stage card to edit").classes("text-[10px] text-slate-400 hidden sm:inline")

        with (
            ui.element("div")
            .props('id="corede-stage-wrap"')
            .classes("relative w-full overflow-x-auto bg-slate-50/70 border border-slate-200/80 rounded")
        ):
            ui.html(
                '<svg id="corede-stage-threads" class="corede-stage-threads" aria-hidden="true"></svg>',
                sanitize=False,
            ).classes("corede-stage-threads-host")
            stage_cards_row = ui.row().props('id="corede-stage-cards"').classes("w-max min-w-full flex-nowrap items-stretch gap-3 p-2")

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
                with ui.column().classes("gap-0"):
                    ui.label("Stage-by-Stage Power & Closed-Sum Bottleneck Table").classes("text-sm font-bold text-slate-800")
                    stage_table_scope_label = ui.label("").classes("text-[11px] text-slate-500")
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
            with ui.expansion("Solver Audit Warnings", icon="warning").props('id="corede-warnings-section"').classes("w-full mt-2"):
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
        if sl is None or sl.last_cascade is None or sl.result_stale:
            if ctx.active_workspace == "design":
                disp_name = session.display_name_for_slot(sl.slot_id) if sl is not None else ""
                msg = f"Evaluating {disp_name}..." if (sl is not None and sl.is_evaluating) else "Run evaluation to inspect cascade."
                if ladder_plot is not None:
                    ladder_plot.update_figure(plot_empty_state("RF Level Ladder", msg))
                if freq_plot is not None:
                    freq_plot.update_figure(plot_empty_state("Frequency Response", msg))
                if sfdr_plot is not None:
                    sfdr_plot.update_figure(plot_empty_state("Dynamic Range / SFDR Waterfall", msg))
            return
        chain = sl.last_resolved_chain or sl.doc.chain
        if ctx.active_workspace != "design":
            return
        if design_subtab["value"] == "ladder":
            eff_scen = session.effective_scenario(sl.slot_id)
            if ladder_plot is not None:
                ladder_plot.update_figure(
                    plot_level_ladder(
                        chain,
                        sl.last_cascade,
                        freq_idx=sl.freq_idx,
                        max_blocker_dbm=float(eff_scen.max_blocker_dbm),
                        corner_temp_c=sl.inspected_ladder_corner_c,
                        adc_interface=sl.last_adc_res,
                    )
                )
            if stage_table_el is not None:
                stage_table_el.rows = _stage_table_rows()
                stage_table_el.columns = _visible_stage_columns()
                stage_table_el.update()
            if sl.table_data is not None and sl.table_data.multi_corner:
                corners_str = "/".join(f"{t:+.0f}°C" for t in sl.table_data.evaluated_temp_corners_c)
                spot_t = sl.inspected_ladder_corner_c
                spot_tag = f"{spot_t:+.0f}°C" if spot_t is not None else "worst-case NF corner"
                stage_table_scope_label.set_text(
                    f"Spot powers & NF% @ {spot_tag}; P1dB/CW margins & V/I stress show worst corner across {corners_str}."
                )
            else:
                stage_table_scope_label.set_text("")
            warnings_panel.refresh()
        elif design_subtab["value"] == "budget":
            budget_summary_panel.refresh()
            caches = session.ensure_domain(sl.slot_id, "budget")
            if freq_plot is not None:
                active_band = caches.budget.bands.get("active") if caches.budget is not None else None
                freq_plot.update_figure(plot_frequency_response(sl.last_cascade, budget_band=active_band))
            if sfdr_plot is not None:
                sfdr_plot.update_figure(plot_sfdr_waterfall(sl.last_cascade, spec=sl.doc.requirements.spec))

    sub_tabs.on_value_change(lambda e: _on_subtab_change(str(e.value)))

    def refresh_full() -> None:
        refresh_display()
        drawer_content.refresh()

    return refresh_full, refresh_display, drawer_content.refresh
