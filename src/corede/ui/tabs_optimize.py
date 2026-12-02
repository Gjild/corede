"""Workspace 2 — Optimize & Compare (Compare A/B, Guided 1D & 2D Pareto Sweep, Gain Leveler & Synthesis).

Zero RF physics math: delegates strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from nicegui import ui

from corede.engine import (
    BandSpec,
    DSA,
    LNA,
    eligible_sweep_fields,
    level_chain_gain,
    replace_stage,
    synthesize_gain_distribution,
)
from corede.engine.identity import canonical_digest
from corede.render import plot_empty_state, plot_sweep_1d, plot_sweep_2d
from corede.ui.compare_view import build_compare_panel
from corede.ui.toolbar import WorkbenchUIContext


def build_optimize_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build Workspace 2 (Optimize & Compare) and return its refresh callback."""
    session = ctx.session
    subtab_state = {"value": "compare"}
    sweep_plot: ui.plotly | None = None
    sweep_cfg: dict[str, Any] = {
        "mode": "1d",
        "stage_x": "",
        "field_x": "",
        "min_x": 0.0,
        "max_x": 20.0,
        "steps_x": 11,
        "stage_y": "",
        "field_y": "",
        "min_y": 0.0,
        "max_y": 20.0,
        "steps_y": 7,
        "metric_2d": "nf_ieee_db",
        "point_idx": 0,
    }
    level_cfg: dict[str, Any] = {
        "stage_id": "",
        "target_adc_loading_db": 8.0,
    }
    sweep_controls_ref: dict[str, Any] = {}
    leveler_panel_ref: dict[str, Any] = {}
    adoption_banner_state: dict[str, Any] = {"slot_id": None, "title": None, "before": None}

    def _update_sweep_plot() -> None:
        sl = session.active_slot
        if sl is None or sweep_plot is None or ctx.active_workspace != "optimize" or subtab_state["value"] != "sweep":
            return
        if sweep_cfg["mode"] == "1d" and session.is_guided_sweep_current(sl.slot_id) and sl.last_sweep_result is not None:
            sweep_plot.update_figure(plot_sweep_1d(sl.last_sweep_result, ref_freq_idx=sl.freq_idx))
        elif sweep_cfg["mode"] == "2d" and sl.domain_caches.sweep_2d is not None and not sl.result_stale:
            sweep_plot.update_figure(
                plot_sweep_2d(sl.domain_caches.sweep_2d, ref_freq_idx=sl.freq_idx, metric=sweep_cfg["metric_2d"])
            )
        else:
            disp_name = session.display_name_for_slot(sl.slot_id)
            sweep_plot.update_figure(
                plot_empty_state(
                    f"1D / 2D Sweep — {disp_name}",
                    "Click Run Sweep to explore parameter trade-offs for the current receiver.",
                )
            )

    def _run_sweep() -> None:
        sl = session.active_slot
        if sl is None:
            return
        try:
            vals_x = np.linspace(float(sweep_cfg["min_x"]), float(sweep_cfg["max_x"]), int(sweep_cfg["steps_x"]))
            if sweep_cfg["mode"] == "1d":
                session.run_guided_sweep_1d(sl.slot_id, sweep_cfg["stage_x"], sweep_cfg["field_x"], vals_x)
            else:
                vals_y = np.linspace(float(sweep_cfg["min_y"]), float(sweep_cfg["max_y"]), int(sweep_cfg["steps_y"]))
                req_k = canonical_digest(sweep_cfg)
                session.run_sweep_2d(
                    sl.slot_id,
                    (sweep_cfg["stage_x"], sweep_cfg["field_x"]),
                    vals_x,
                    (sweep_cfg["stage_y"], sweep_cfg["field_y"]),
                    vals_y,
                    request_key=req_k,
                )
            if "refresh" in sweep_controls_ref:
                sweep_controls_ref["refresh"]()
            _update_sweep_plot()
        except Exception as exc:
            ui.notify(f"Sweep error: {exc}", type="negative")

    def _preview_1d_point() -> None:
        sl = session.active_slot
        if sl is None:
            return
        try:
            session.preview_guided_sweep_point(sl.slot_id, int(sweep_cfg["point_idx"]))
            if "refresh" in sweep_controls_ref:
                sweep_controls_ref["refresh"]()
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _adopt_preview() -> None:
        sl = session.active_slot
        if sl is None:
            return
        before_kpi = session.compute_slot_kpi_summary(sl)
        preview_title = (sl.pending_preview or {}).get("title") or (sl.pending_preview or {}).get("description") or "candidate change"
        if session.adopt_preview(sl.slot_id):
            adoption_banner_state["slot_id"] = sl.slot_id
            adoption_banner_state["design_id"] = sl.doc.design_id
            adoption_banner_state["definition_id"] = sl.parent_definition_id
            adoption_banner_state["title"] = preview_title
            adoption_banner_state["before"] = before_kpi
            adoption_banner_state["after"] = None
            ctx.on_slot_mutated(sl.slot_id)
            if "refresh" in sweep_controls_ref:
                sweep_controls_ref["refresh"]()
            if "refresh" in leveler_panel_ref:
                leveler_panel_ref["refresh"]()
            ui.notify("Adopted candidate chain.", type="positive")

    def _run_leveler() -> None:
        sl = session.active_slot
        if sl is None or sl.last_record is None:
            return
        try:
            freqs = np.asarray(sl.last_record.evaluated_grid_hz, dtype=float)
            scen = session.effective_scenario(sl.slot_id)
            eff_lin = scen.linearity_mode or scen.conservatism.linearity_mode
            eff_temp = float(scen.temp_c) if scen.temp_c is not None else None
            res = level_chain_gain(
                sl.last_resolved_chain or sl.doc.chain,
                level_cfg["stage_id"],
                freqs,
                target_adc_loading_db=float(level_cfg["target_adc_loading_db"]),
                max_blocker_dbm=float(scen.max_blocker_dbm),
                temp_c=eff_temp,
                linearity_mode=eff_lin,
                conservatism=scen.conservatism,
            )
            min_clip = (
                float(np.nanmin(res.adc_clipping_margin_db))
                if res.adc_clipping_margin_db.size
                else float("nan")
            )
            msg = (
                f"{res.stage_id}.{res.parameter_name}: {res.old_value:.2f} -> {res.new_value:.2f} dB | "
                f"Min ADC loading {res.min_achieved_loading_db:.2f} dB (target {res.target_adc_loading_db:.1f} dB) | "
                f"Min clip margin {min_clip:+.2f} dB | Converged={res.converged}"
            )
            session.create_preview(sl.slot_id, "Gain Leveler Preview", res.leveled_chain, msg)
            if not res.converged:
                ui.notify("Gain leveler did not fully converge; inspect preview before adopting.", type="warning")
            if "refresh" in leveler_panel_ref:
                leveler_panel_ref["refresh"]()
        except Exception as exc:
            ui.notify(f"Leveler error: {exc}", type="negative")

    def _run_synth() -> None:
        sl = session.active_slot
        if sl is None or sl.last_record is None:
            return
        try:
            freqs = np.asarray(sl.last_record.evaluated_grid_hz, dtype=float)
            dsa_ids = [s.id for s in sl.doc.chain.stages if isinstance(s, DSA) and not s.bypassed]
            if not dsa_ids:
                ui.notify("No active DSA stages for gain-distribution synthesis.", type="warning")
                return
            eff_scen = session.effective_scenario(sl.slot_id)
            band = BandSpec(
                band_id="active",
                f_low_hz=float(freqs[0]),
                f_high_hz=float(freqs[-1]),
                max_blocker_dbm=float(eff_scen.max_blocker_dbm),
                n_points=int(freqs.size),
            )
            res = synthesize_gain_distribution(
                sl.last_resolved_chain or sl.doc.chain,
                dsa_ids,
                [band],
                temp_corners=list(sl.last_cascade.evaluated_temp_corners_c) if sl.last_cascade else [25.0],
                conservatism=eff_scen.conservatism,
            )
            desc = f"Feasible={res.feasible} | Violations={len(res.constraint_violations)}"
            session.create_preview(sl.slot_id, "Gain Synthesis Preview", res.synthesized_chain, desc)
            if "refresh" in leveler_panel_ref:
                leveler_panel_ref["refresh"]()
        except Exception as exc:
            ui.notify(f"Synthesis error: {exc}", type="negative")

    with ui.tabs(value="compare").props(
        "dense inline-label align=left"
    ).classes("w-full bg-slate-50 border border-slate-200 rounded mb-2") as opt_tabs:
        t_cmp = ui.tab("compare", label="Compare (A/B & Common Scenario)", icon="compare_arrows")
        t_sw = ui.tab("sweep", label="1D / 2D Pareto Sweep", icon="tune")
        t_lvl = ui.tab("leveler", label="Gain Leveler & Synthesis", icon="auto_fix_high")

    @ui.refreshable
    def _embedded_suite_note() -> None:
        sl = session.active_slot
        if sl is not None and sl.parent_suite_slot_id:
            ui.label(
                "Member-level comparison — use SystemSuite REVIEW → A/B Trade Comparison to compare full suites on a frozen brief."
            ).classes("text-xs text-indigo-900 bg-indigo-50 border border-indigo-200 rounded px-2.5 py-1 mb-2 w-full")

    with ui.tab_panels(opt_tabs, value=t_cmp).props("animated=false").classes("w-full p-0"):
        with ui.tab_panel(t_cmp).classes("p-0"):
            _embedded_suite_note()
            compare_refresh_fn = build_compare_panel(
                session,
                on_open_file_dialog=ctx.on_open_file_dialog,
                workspace_io=ctx.workspace_io,
            )

        with ui.tab_panel(t_sw).classes("p-0"):
            @ui.refreshable
            def sweep_controls() -> None:
                sl = session.active_slot
                if sl is None:
                    ui.label("Open or create a design to run sweeps.").classes("text-xs text-slate-500")
                    return
                chain = sl.doc.chain
                stage_opts = {s.id: f"{s.id} ({s.kind})" for s in chain.stages if not s.bypassed and eligible_sweep_fields(s)}
                if not stage_opts:
                    ui.label("No eligible sweepable parameters in current chain.").classes("text-xs text-slate-500")
                    return
                if sweep_cfg["stage_x"] not in stage_opts:
                    sweep_cfg["stage_x"] = next(iter(stage_opts))
                sx = next(s for s in chain.stages if s.id == sweep_cfg["stage_x"])
                fx_opts = {f[0]: f[1] for f in eligible_sweep_fields(sx)}
                if sweep_cfg["field_x"] not in fx_opts:
                    sweep_cfg["field_x"] = next(iter(fx_opts))

                if sweep_cfg["stage_y"] not in stage_opts:
                    keys = list(stage_opts.keys())
                    sweep_cfg["stage_y"] = keys[1] if len(keys) > 1 else keys[0]
                sy = next(s for s in chain.stages if s.id == sweep_cfg["stage_y"])
                fy_opts = {f[0]: f[1] for f in eligible_sweep_fields(sy)}
                if sweep_cfg["field_y"] not in fy_opts:
                    sweep_cfg["field_y"] = next(iter(fy_opts))

                eval_doc_sw, scen_ov_sw, _fg_sw, suite_ctx_sw = session.build_suite_member_eval_inputs(sl.slot_id)
                eff_scen_sw = scen_ov_sw or eval_doc_sw.scenario
                sw_corners = (
                    tuple(float(t) for t in eff_scen_sw.temp_corners_c)
                    if (eff_scen_sw.temp_corners_c is not None and len(eff_scen_sw.temp_corners_c) > 0)
                    else (float(eff_scen_sw.temp_c),)
                )
                corners_lbl = (
                    "/".join(f"{t:+.0f}°C" for t in sw_corners) + (" (worst-case)" if len(sw_corners) > 1 else "")
                )
                eff_enabled_sw = list(eval_doc_sw.requirements.enabled_targets)
                if not eff_enabled_sw:
                    ui.label(
                        f"Operating margins only (Corners: {corners_lbl}) — no governing targets are enabled on this receiver. "
                        "Feasibility reflects model validity and stage P1dB headroom only."
                    ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded px-2.5 py-1 mb-2 w-full")
                elif suite_ctx_sw is not None:
                    t_list = ", ".join(eff_enabled_sw)
                    if not suite_ctx_sw.get("plane_mapped", True):
                        ui.label(
                            f"Native-plane proxy only ({t_list}, Corners: {corners_lbl}) — physical plane not mapped to "
                            f"{suite_ctx_sw.get('required_plane_label', 'required plane')}."
                        ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded px-2.5 py-1 mb-2 w-full")
                    else:
                        ui.label(
                            f"Enforcing active Suite governing targets: {t_list} "
                            f"({suite_ctx_sw['f_min_mhz']:g}–{suite_ctx_sw['f_max_mhz']:g} MHz, "
                            f"RBW {suite_ctx_sw['rbw_khz']:g} kHz, Corners: {corners_lbl})."
                        ).classes("text-xs text-indigo-900 bg-indigo-50 border border-indigo-200 rounded px-2.5 py-1 mb-2 w-full")
                else:
                    ui.label(
                        f"Enforcing governing targets: {', '.join(eff_enabled_sw)} (Corners: {corners_lbl})."
                    ).classes("text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded px-2.5 py-1 mb-2 w-full")

                if (
                    adoption_banner_state.get("slot_id") == sl.slot_id
                    and adoption_banner_state.get("design_id") != sl.doc.design_id
                    and adoption_banner_state.get("title")
                ):
                    adoption_banner_state.clear()
                if (
                    adoption_banner_state.get("slot_id") == sl.slot_id
                    and adoption_banner_state.get("design_id") == sl.doc.design_id
                    and adoption_banner_state.get("definition_id") == sl.parent_definition_id
                    and adoption_banner_state.get("title")
                ):
                    before_k = adoption_banner_state.get("before") or {}
                    if adoption_banner_state.get("after") is None and not (sl.is_evaluating or sl.result_stale):
                        adoption_banner_state["after"] = session.compute_slot_kpi_summary(sl)
                    after_k = adoption_banner_state.get("after") or {}
                    bits_a: list[str] = [f"Adopted {adoption_banner_state['title']}."]
                    if sl.is_evaluating or sl.result_stale:
                        bits_a.append("Re-evaluating adopted chain...")
                    elif before_k.get("available") and after_k.get("available"):
                        bits_a.append(f"Worst MDS: {before_k['MDS']['worst']} → {after_k['MDS']['worst']}")
                        bits_a.append(f"Worst SFDR3: {before_k['SFDR3']['worst']} → {after_k['SFDR3']['worst']}")
                        bits_a.append(f"ADC Headroom: {before_k['ADC_HR']['worst']} → {after_k['ADC_HR']['worst']}")
                    with ui.row().classes("w-full items-center justify-between gap-2 bg-emerald-50 border border-emerald-300 rounded px-2.5 py-1.5 mb-2"):
                        ui.label(" · ".join(bits_a)).classes("text-xs font-semibold text-emerald-950")
                        ui.button(
                            icon="close",
                            on_click=lambda: (adoption_banner_state.clear(), sweep_controls.refresh()),
                        ).props("flat dense round size=xs color=emerald")

                with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                    ui.select(
                        options={"1d": "Guided 1D Sweep", "2d": "2D Pareto Sweep"},
                        value=sweep_cfg["mode"],
                        label="Sweep Mode",
                        on_change=lambda e: (sweep_cfg.__setitem__("mode", str(e.value)), sweep_controls.refresh()),
                    ).props("outlined dense").classes("w-40")
                    ui.select(
                        options=stage_opts,
                        value=sweep_cfg["stage_x"],
                        label="X Stage",
                        on_change=lambda e: (sweep_cfg.__setitem__("stage_x", str(e.value)), sweep_controls.refresh()),
                    ).props("outlined dense").classes("w-40")
                    ui.select(
                        options=fx_opts,
                        value=sweep_cfg["field_x"],
                        label="X Parameter",
                        on_change=lambda e: sweep_cfg.__setitem__("field_x", str(e.value)),
                    ).props("outlined dense").classes("w-44")
                    ui.number("X Min", value=sweep_cfg["min_x"], step=1.0, on_change=lambda e: sweep_cfg.__setitem__("min_x", float(e.value or 0.0))).props("outlined dense").classes("w-24")
                    ui.number("X Max", value=sweep_cfg["max_x"], step=1.0, on_change=lambda e: sweep_cfg.__setitem__("max_x", float(e.value or 10.0))).props("outlined dense").classes("w-24")
                    ui.number("Pts", value=sweep_cfg["steps_x"], min=2, max=101, step=1, on_change=lambda e: sweep_cfg.__setitem__("steps_x", int(e.value or 11))).props("outlined dense").classes("w-20")
                    ui.button("Run Sweep", icon="play_arrow", on_click=_run_sweep).props("unelevated color=primary dense")

                if sweep_cfg["mode"] == "2d":
                    with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                        ui.select(options=stage_opts, value=sweep_cfg["stage_y"], label="Y Stage", on_change=lambda e: (sweep_cfg.__setitem__("stage_y", str(e.value)), sweep_controls.refresh())).props("outlined dense").classes("w-40")
                        ui.select(options=fy_opts, value=sweep_cfg["field_y"], label="Y Parameter", on_change=lambda e: sweep_cfg.__setitem__("field_y", str(e.value))).props("outlined dense").classes("w-44")
                        ui.number("Y Min", value=sweep_cfg["min_y"], step=1.0, on_change=lambda e: sweep_cfg.__setitem__("min_y", float(e.value or 0.0))).props("outlined dense").classes("w-24")
                        ui.number("Y Max", value=sweep_cfg["max_y"], step=1.0, on_change=lambda e: sweep_cfg.__setitem__("max_y", float(e.value or 10.0))).props("outlined dense").classes("w-24")
                        ui.number("Y Pts", value=sweep_cfg["steps_y"], min=2, max=51, step=1, on_change=lambda e: sweep_cfg.__setitem__("steps_y", int(e.value or 7))).props("outlined dense").classes("w-20")
                        ui.select(
                            options={"nf_ieee_db": "NF (dB)", "iip3_dbm": "IIP3 (dBm)", "sfdr3_thermal_db": "SFDR3 (dB)"},
                            value=sweep_cfg["metric_2d"],
                            label="2D Metric",
                            on_change=lambda e: (sweep_cfg.__setitem__("metric_2d", str(e.value)), _update_sweep_plot()),
                        ).props("outlined dense").classes("w-36")

                if sweep_cfg["mode"] == "1d" and session.is_guided_sweep_current(sl.slot_id) and sl.last_sweep_result is not None:
                    sw = sl.last_sweep_result
                    if sw.closest_infeasible_idx is not None and sw.min_constraint_violation_summary:
                        with ui.row().classes("w-full items-center justify-between gap-2 bg-amber-50 border border-amber-300 rounded p-2 mb-2"):
                            ui.label(sw.min_constraint_violation_summary).classes("text-xs font-semibold text-amber-950")
                            ui.button(
                                "Preview Closest Knee",
                                icon="my_location",
                                on_click=lambda k=int(sw.closest_infeasible_idx): (
                                    sweep_cfg.__setitem__("point_idx", k),
                                    _preview_1d_point(),
                                ),
                            ).props("unelevated color=amber-9 dense size=sm no-caps")
                    f_i = max(0, min(sl.freq_idx, sw.freqs_hz.size - 1))
                    val_opts: dict[int, str] = {}
                    sw_rows: list[dict[str, Any]] = []
                    for pt_i, pt_val in enumerate(sw.values):
                        band_ok = bool(np.all(sw.feasible_mask[pt_i])) if sw.feasible_mask is not None else True
                        hr_v = (
                            float(sw.adc_headroom_db[pt_i])
                            if (sw.adc_headroom_db is not None and np.isfinite(sw.adc_headroom_db[pt_i]))
                            else None
                        )
                        if band_ok:
                            st_lbl = "PASS"
                        elif hr_v is not None and hr_v < 0.0:
                            st_lbl = "FAIL (ADC Clip)"
                        else:
                            st_lbl = "FAIL"
                        val_opts[pt_i] = f"{float(pt_val):g} ({st_lbl})"
                        p1_v = float(np.min(sw.min_p1db_margin_db[pt_i]))
                        sw_rows.append(
                            {
                                "idx": pt_i,
                                "value": f"{float(pt_val):g}",
                                "mds": f"{float(np.max(sw.mds_rbw_dbm[pt_i])):.2f}",
                                "nf": f"{float(np.max(sw.nf_ieee_db[pt_i])):.2f}",
                                "sfdr3": f"{float(np.min(sw.sfdr3_thermal_db[pt_i])):.2f}",
                                "adc_hr": f"{hr_v:+.2f}" if hr_v is not None else "n/a",
                                "p1db": f"{p1_v:+.2f}" if np.isfinite(p1_v) else "n/a",
                                "status": st_lbl,
                            }
                        )
                    cur_pt = max(0, min(int(sweep_cfg["point_idx"]), len(sw.values) - 1))
                    sweep_cfg["point_idx"] = cur_pt
                    with ui.row().classes("w-full items-center gap-2 flex-wrap bg-slate-50 border border-slate-200 rounded p-2 mb-2"):
                        ui.label(f"Sweep {sl.last_sweep_axis}: {sw.values.size} pts").classes("text-xs font-semibold")
                        ui.select(
                            options=val_opts,
                            value=cur_pt,
                            label="Candidate Value",
                            on_change=lambda e: (sweep_cfg.__setitem__("point_idx", int(e.value)), _preview_1d_point()),
                        ).props("outlined dense").classes("w-44 bg-white")
                        ui.button("Preview Point", on_click=_preview_1d_point).props("outline dense size=sm no-caps")
                        if session.is_preview_current(sl.slot_id):
                            assert sl.pending_preview is not None
                            ui.badge(sl.pending_preview["description"], color="info").props("outline dense")
                            imp = session.preview_member_adoption_suite_impact(sl.slot_id)
                            if imp is not None:
                                ui.label(
                                    f"Suite Impact: re-evaluates {len(imp['affected_instance_ids'])} instance(s); "
                                    f"revalidation needed for {len(imp['power_entry_ids'])} power, "
                                    f"{len(imp['window_observation_ids'])} window, {len(imp['joint_declaration_ids'])} joint obs."
                                ).classes("text-[11px] text-amber-900")
                            with ui.row().classes("items-center gap-2"):
                                ui.button("Adopt Preview", icon="check", on_click=_adopt_preview).props("unelevated color=positive dense size=sm no-caps")
                                ui.button(
                                    "Clear Preview",
                                    icon="close",
                                    on_click=lambda: (setattr(sl, "pending_preview", None), sweep_controls.refresh()),
                                ).props("flat dense size=sm no-caps color=slate")
                    with ui.expansion(
                        f"Numeric Sweep Table ({sw.values.size} pts · band worst-case across corners)",
                        icon="table_chart",
                        value=True,
                    ).classes("w-full bg-white border border-slate-200 rounded mb-2"):
                        sw_cols = [
                            {"name": "value", "label": f"{sw.param_path}", "field": "value", "align": "right"},
                            {"name": "mds", "label": "Worst MDS (dBm)", "field": "mds", "align": "right"},
                            {"name": "nf", "label": "Worst NF (dB)", "field": "nf", "align": "right"},
                            {"name": "sfdr3", "label": "Min SFDR3 (dB)", "field": "sfdr3", "align": "right"},
                            {"name": "adc_hr", "label": "ADC HR (dB)", "field": "adc_hr", "align": "right"},
                            {"name": "p1db", "label": "Min P1dB (dB)", "field": "p1db", "align": "right"},
                            {"name": "status", "label": "Status", "field": "status", "align": "center"},
                            {"name": "act", "label": "", "field": "idx", "align": "right"},
                        ]
                        sw_tbl = ui.table(columns=sw_cols, rows=sw_rows, row_key="idx", pagination={"rowsPerPage": 0}).props(
                            "flat dense bordered hide-bottom"
                        ).classes("w-full text-xs")
                        sw_tbl.add_slot(
                            "body-cell-status",
                            """
                            <q-td :props="props">
                              <q-badge :color="props.value === 'PASS' ? 'positive' : 'negative'" :label="props.value" dense />
                            </q-td>
                            """,
                        )
                        sw_tbl.add_slot(
                            "body-cell-act",
                            """
                            <q-td :props="props">
                              <q-btn flat dense size="xs" no-caps color="primary" label="Preview" @click="$parent.$emit('preview_idx', props.row.idx)" />
                            </q-td>
                            """,
                        )
                        sw_tbl.on(
                            "preview_idx",
                            lambda e: (sweep_cfg.__setitem__("point_idx", int(e.args)), _preview_1d_point()),
                        )

            sweep_controls_ref["refresh"] = sweep_controls.refresh
            sweep_controls()
            sweep_plot = ui.plotly(plot_empty_state("1D / 2D Sweep", "Click Run Sweep to explore parameter trade-offs.")).classes("w-full")

        with ui.tab_panel(t_lvl).classes("p-0"):
            @ui.refreshable
            def leveler_panel() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                opts = session.tunable_level_stage_options(sl.slot_id)
                if not opts:
                    ui.label("No tunable LNA/DSA stages available in active chain.").classes("text-xs text-slate-500")
                    return
                if level_cfg["stage_id"] not in opts:
                    level_cfg["stage_id"] = next(iter(opts))
                with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                    ui.select(
                        options={k: f"{k} ({v})" for k, v in opts.items()},
                        value=level_cfg["stage_id"],
                        label="Tunable Stage",
                        on_change=lambda e: level_cfg.__setitem__("stage_id", str(e.value)),
                    ).props("outlined dense").classes("w-48")
                    ui.number(
                        "Target ADC Noise Loading (dB)",
                        value=level_cfg["target_adc_loading_db"],
                        min=0.0,
                        max=30.0,
                        step=0.5,
                        on_change=lambda e: level_cfg.__setitem__(
                            "target_adc_loading_db", float(e.value if e.value is not None else 8.0)
                        ),
                    ).props("outlined dense").classes("w-48")
                    ui.button("Level Gain (Preview)", icon="tune", on_click=_run_leveler).props("unelevated color=primary dense no-caps")
                    ui.button("Synthesize DSA Distribution", icon="auto_fix_high", on_click=_run_synth).props("outline color=deep-purple dense no-caps")

                if session.is_preview_current(sl.slot_id) and sl.pending_preview is not None:
                    with ui.card().classes("w-full bg-emerald-50 border border-emerald-200 p-2.5"):
                        ui.label(sl.pending_preview["title"]).classes("text-xs font-bold text-emerald-950")
                        ui.label(sl.pending_preview["description"]).classes("text-xs text-emerald-900")
                        imp = session.preview_member_adoption_suite_impact(sl.slot_id)
                        if imp is not None:
                            ui.label(
                                f"Suite Scope Impact: Adopting updates {imp['definition_id']} across {len(imp['affected_instance_ids'])} instance(s), "
                                f"triggers full suite reevaluation, and may require revalidating {len(imp['power_entry_ids'])} power / "
                                f"{len(imp['window_observation_ids'])} window / {len(imp['joint_declaration_ids'])} joint observations."
                            ).classes("text-[11px] text-amber-900 mt-1")
                        ui.button("Adopt Candidate Chain", icon="check", on_click=_adopt_preview).props("unelevated color=positive dense size=sm no-caps mt-1")

            leveler_panel_ref["refresh"] = leveler_panel.refresh
            leveler_panel()

    def refresh() -> None:
        if ctx.active_workspace != "optimize":
            return
        if subtab_state["value"] == "compare":
            _embedded_suite_note.refresh()
            compare_refresh_fn()
        elif subtab_state["value"] == "sweep":
            sweep_controls.refresh()
            _update_sweep_plot()
        elif subtab_state["value"] == "leveler":
            leveler_panel.refresh()

    opt_tabs.on_value_change(lambda e: (subtab_state.__setitem__("value", str(e.value)), ui.timer(0.05, refresh, once=True)))

    return refresh
