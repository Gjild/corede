"""Workspace 5 — Sign-Off & Export (Governing vs. Diagnostic Compliance, MC, Tornado, Rails, EVB, Reports & Code).

Zero RF physics math: delegates strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import ui

from corede.engine import (
    ComplianceStatus,
    export_tuning_snapshot_yaml,
    generate_override_snippet,
)
from corede.render import (
    format_supply_rail_table_html,
    plot_empty_state,
    plot_monte_carlo_distributions,
    plot_tornado_risk,
    render_chain_svg,
    render_system_svg,
)
from corede.render.suite_presentation import suite_status_label
from corede.ui.toolbar import WorkbenchUIContext
from corede.ui.workspace_io import safe_filename


def build_signoff_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build Workspace 5 (Sign-Off & Export) and return its refresh callback."""
    session = ctx.session
    tornado_plot: ui.plotly | None = None
    mc_plot: ui.plotly | None = None

    @ui.refreshable
    def signoff_controls_and_tables() -> None:
        sl = session.active_slot
        if sl is None:
            return
        audit = sl.doc.effective_audit_settings
        if not session.is_domain_fresh(sl.slot_id, "signoff"):
            error = ctx.on_ensure_domain_async(sl.slot_id, "signoff")
            with ui.row().classes("items-center gap-2 py-3"):
                if error is None:
                    ui.spinner(size="sm")
                    ui.label("Computing Sign-Off audits (Spurs, LPI, Tornado, Monte Carlo)...").classes(
                        "text-xs text-slate-600"
                    )
                else:
                    ui.label(error).classes("text-xs text-red-700")
            return
        caches = sl.domain_caches
        comp = caches.signoff_compliance

        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap mb-2"):
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.select(
                    options=["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"],
                    value=audit.reva_target_metric,
                    label="Tornado Metric",
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls
                        else (
                            session.update_audit_settings(sl.slot_id, reva_target_metric=str(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                ).props("outlined dense").classes("w-36")
                mc_in = ui.number(
                    "MC Trials",
                    value=int(audit.mc_trials),
                    min=20,
                    max=5000,
                    step=100,
                ).props("outlined dense").classes("w-28")

                def _apply_mc(val: Any) -> None:
                    if ctx.syncing_controls or val is None:
                        return
                    session.update_audit_settings(sl.slot_id, mc_trials=max(20, int(val)))
                    ctx.on_slot_mutated(sl.slot_id)

                mc_in.on("blur", lambda _, w=mc_in: _apply_mc(w.value))
                mc_in.on("keydown.enter", lambda _, w=mc_in: _apply_mc(w.value))
                ui.switch(
                    "Synthetic Demo EVB Overlay",
                    value=bool(audit.evb_overlay_enabled),
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls
                        else (
                            session.update_audit_settings(sl.slot_id, evb_overlay_enabled=bool(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                )
                ui.switch(
                    "De-embed 2x Thru",
                    value=bool(audit.evb_deembed_enabled),
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls
                        else (
                            session.update_audit_settings(sl.slot_id, evb_deembed_enabled=bool(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                )
            with ui.row().classes("items-center gap-1.5 flex-wrap"):
                ui.button(
                    "Run Monte Carlo",
                    icon="casino",
                    on_click=lambda w=mc_in: (
                        session.update_audit_settings(sl.slot_id, mc_trials=max(20, int(w.value or audit.mc_trials))),
                        ctx.on_slot_mutated(sl.slot_id),
                    ),
                ).props("unelevated color=primary dense no-caps")
                ui.button(
                    "N=1000",
                    on_click=lambda: (
                        session.update_audit_settings(sl.slot_id, mc_trials=1000),
                        ctx.on_slot_mutated(sl.slot_id),
                    ),
                ).props("outline color=primary dense size=sm no-caps").tooltip("Set MC Trials to 1000 and rerun")
                ui.button(
                    "Download PDR/CDR HTML Report",
                    icon="description",
                    on_click=ctx.on_download_report,
                ).props("unelevated color=deep-purple dense no-caps")

        if caches.evb_span_notice:
            ui.label(caches.evb_span_notice).classes(
                "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded px-2 py-1 mb-2"
            )

        # Unified Governing Targets vs. Diagnostic Audits
        if sl.parent_suite_slot_id:
            ui.label(
                "Embedded Suite Receiver — Governing compliance is controlled by the SystemSuite Brief (see EVALUATE). "
                "Targets below apply only when exporting or evaluating this receiver as a standalone document."
            ).classes("text-xs text-indigo-900 bg-indigo-50 border border-indigo-200 rounded px-2.5 py-1.5 mb-2 w-full")
        if comp is not None:
            st = comp.overall_status
            _is_prov = st in (
                ComplianceStatus.PROVISIONAL_ESTIMATED,
                ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
            )
            st_col = (
                "positive"
                if st == ComplianceStatus.PASS
                else ("negative" if st in (ComplianceStatus.FAIL, ComplianceStatus.INVALID) else ("amber-3" if _is_prov else "blue-grey-8"))
            )
            st_tcol = "dark" if st_col == "amber-3" else "white"

            def _status_badge_colors(status: ComplianceStatus) -> tuple[str, str]:
                if status == ComplianceStatus.PASS:
                    return "positive", "white"
                if status in (ComplianceStatus.FAIL, ComplianceStatus.INVALID):
                    return "negative", "white"
                if status in (
                    ComplianceStatus.PROVISIONAL_ESTIMATED,
                    ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                    ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
                ):
                    return "amber-3", "dark"
                return "blue-grey-8", "white"

            _NOTE_READABLE: dict[str, str] = {
                "ASSUMPTION_QUALIFIED (ESTIMATED)": "Estimated inputs (provisional)",
                "PARTIAL_TEMP_COVERAGE": "Evaluated at single/partial temperature corner",
                "EXTRAPOLATED": "Contains extrapolated frequency data",
                "UNVERIFIED_SOURCE": "Unverified source impedance condition",
            }

            def _clean_note(raw: str) -> str:
                return _NOTE_READABLE.get(raw.strip(), raw)

            with ui.row().classes("w-full items-center gap-2 mb-1"):
                ui.label("Governing Targets Compliance").classes("text-sm font-bold text-slate-900")
                ui.badge(suite_status_label(st), color=st_col, text_color=st_tcol).props("dense").tooltip(st.value)

            gov_rows = comp.governing_rows
            if gov_rows:
                g_data = []
                for r in gov_rows:
                    scol, stcol = _status_badge_colors(r.status)
                    g_data.append(
                        {
                            "metric": r.metric,
                            "limit": f"{r.operator} {r.limit:g} {r.unit}" if r.limit is not None else "-",
                            "nominal": f"{r.nominal_value:.2f} {r.unit}" if r.nominal_value is not None else "-",
                            "margin": f"{r.nominal_margin:+.2f} {r.margin_unit}" if r.nominal_margin is not None else "-",
                            "yield": f"{r.yield_pct:.1f}%" if r.yield_pct is not None else "-",
                            "status": suite_status_label(r.status),
                            "status_color": scol,
                            "status_text_color": stcol,
                            "conditions": r.evaluated_conditions,
                        }
                    )
                g_cols = [
                    {"name": "metric", "label": "Target", "field": "metric", "align": "left"},
                    {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                    {"name": "nominal", "label": "Nominal", "field": "nominal", "align": "right"},
                    {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                    {"name": "yield", "label": "MC Yield", "field": "yield", "align": "right"},
                    {"name": "status", "label": "Status", "field": "status", "align": "center"},
                    {"name": "conditions", "label": "Evaluated Conditions", "field": "conditions", "align": "left"},
                ]
                g_tbl = ui.table(columns=g_cols, rows=g_data, row_key="metric", pagination={"rowsPerPage": 0}).props(
                    "flat bordered dense hide-bottom wrap-cells"
                ).classes("w-full mb-2")
                g_tbl.add_slot(
                    "body-cell-status",
                    """
                    <q-td :props="props">
                      <q-badge :color="props.row.status_color" :text-color="props.row.status_text_color"
                        :label="props.row.status" dense class="px-1.5 py-0.5 text-[11px]" />
                    </q-td>
                    """,
                )
            else:
                ui.label("No governing targets enabled (promote any diagnostic audit below to govern overall_status).").classes(
                    "text-xs text-slate-600 mb-2"
                )

            diag_rows = comp.diagnostic_rows
            if diag_rows:
                ui.label("Diagnostic Audits (Advisory — Not Governing Overall Verdict)").classes(
                    "text-sm font-bold text-slate-800 mt-1"
                )
                d_data = []
                for r in diag_rows:
                    scol, stcol = _status_badge_colors(r.status)
                    d_data.append(
                        {
                            "metric": r.metric,
                            "limit": f"{r.operator} {r.limit:g} {r.unit}" if r.limit is not None else "-",
                            "nominal": f"{r.nominal_value:.2f} {r.unit}" if r.nominal_value is not None else "-",
                            "margin": f"{r.nominal_margin:+.2f} {r.margin_unit}" if r.nominal_margin is not None else "-",
                            "status": suite_status_label(r.status),
                            "status_color": scol,
                            "status_text_color": stcol,
                            "note": _clean_note(r.note or r.evidence_status),
                        }
                    )
                d_cols = [
                    {"name": "metric", "label": "Audit Metric", "field": "metric", "align": "left"},
                    {"name": "limit", "label": "Default Limit", "field": "limit", "align": "right"},
                    {"name": "nominal", "label": "Nominal", "field": "nominal", "align": "right"},
                    {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                    {"name": "status", "label": "Status", "field": "status", "align": "center"},
                    {"name": "note", "label": "Evidence / Note", "field": "note", "align": "left"},
                    {"name": "promote", "label": "Action", "field": "promote", "align": "center"},
                ]
                d_tbl = ui.table(columns=d_cols, rows=d_data, row_key="metric", pagination={"rowsPerPage": 0}).props(
                    "flat bordered dense hide-bottom wrap-cells"
                ).classes("w-full mb-2")
                d_tbl.add_slot(
                    "body-cell-status",
                    """
                    <q-td :props="props">
                      <q-badge :color="props.row.status_color" :text-color="props.row.status_text_color"
                        :label="props.row.status" dense class="px-1.5 py-0.5 text-[11px]" />
                    </q-td>
                    """,
                )
                btn_label = "Enable in Standalone Doc" if sl.parent_suite_slot_id else "Promote to Governing Target"
                d_tbl.add_slot(
                    "body-cell-promote",
                    f"""
                    <q-td :props="props">
                      <q-btn flat dense no-caps size="sm" color="primary" label="{btn_label}"
                        @click="$parent.$emit('promote', props.row.metric)" />
                    </q-td>
                    """,
                )
                def _open_promote_dialog(metric_name: str) -> None:
                    req = sl.doc.requirements
                    spec = req.spec
                    scen = session.effective_scenario(sl.slot_id)
                    def_lim_map = {
                        "MDS": spec.target_mds_dbm if spec.target_mds_dbm is not None else -120.0,
                        "SFDR3": spec.sfdr3_db,
                        "MAX_DC_POWER": spec.max_dc_power_w if spec.max_dc_power_w is not None else 10.0,
                        "GROUP_DELAY_RIPPLE": spec.max_group_delay_ripple_ns if spec.max_group_delay_ripple_ns is not None else 2.0,
                        "RF_DELAY_PHASE": req.max_rf_delay_phase_deg if req.max_rf_delay_phase_deg is not None else 3.0,
                        "ADC_CLIPPING_HEADROOM": req.min_adc_headroom_db if req.min_adc_headroom_db is not None else 3.0,
                        "MIXER_SPUR_SUPPRESSION": spec.min_mixer_spur_suppression_db if spec.min_mixer_spur_suppression_db is not None else 60.0,
                    }
                    cur_scope = req.target_temp_scopes_c.get(metric_name)
                    if cur_scope is None:
                        t_list = scen.temp_corners_c or (float(scen.temp_c if scen.temp_c is not None else 25.0),)
                        cur_scope = (float(min(t_list)), float(max(t_list)))

                    with ui.dialog() as pdlg, ui.card().classes("w-96 p-4"):
                        ui.label(f"Promote '{metric_name}' to Governing Target").classes("text-sm font-bold text-slate-900 mb-1")
                        ui.label(
                            "Confirm the governing limit and temperature scope before promoting from Diagnostic Audits."
                        ).classes("text-xs text-slate-600 mb-2")
                        lim_in = ui.number(
                            "Limit",
                            value=float(def_lim_map.get(metric_name, 0.0)),
                            step=0.5,
                        ).props("outlined dense").classes("w-full mb-2")
                        with ui.row().classes("w-full gap-2 mb-2"):
                            tmin_in = ui.number("T_min (°C)", value=float(cur_scope[0]), step=5.0).props("outlined dense").classes("flex-1")
                            tmax_in = ui.number("T_max (°C)", value=float(cur_scope[1]), step=5.0).props("outlined dense").classes("flex-1")
                        rtbw_in = None
                        drive_in = None
                        if metric_name == "MIXER_SPUR_SUPPRESSION":
                            drive_in = ui.number(
                                "Available RF stimulus (dBm)",
                                value=spec.mixer_spur_input_dbm if spec.mixer_spur_input_dbm is not None else scen.max_blocker_dbm,
                            ).props("outlined dense").classes("w-full mb-2")
                            ui.label(f"Required channel width {spec.rtbw_hz / 1e6:g} MHz").classes("text-xs")
                        if metric_name == "RF_DELAY_PHASE":
                            rtbw_in = ui.number(
                                "Ref RTBW (MHz)",
                                value=float((req.rf_delay_rtbw_hz or scen.rtbw_hz) / 1e6),
                                min=0.001,
                                step=1.0,
                            ).props("outlined dense").classes("w-full mb-2")

                        def _confirm_promote() -> None:
                            if lim_in.value is None or tmin_in.value is None or tmax_in.value is None:
                                ui.notify("Limit and temperature scope are required.", type="warning")
                                return
                            if drive_in is not None and drive_in.value is None:
                                ui.notify("Enter the required RF stimulus level.", type="warning")
                                return
                            session.promote_diagnostic_target(
                                sl.slot_id,
                                metric_name,
                                limit=float(lim_in.value),
                                temp_scope_c=(float(tmin_in.value), float(tmax_in.value)),
                                rtbw_hz=(float(rtbw_in.value) * 1e6 if rtbw_in is not None and rtbw_in.value is not None else None),
                                spur_input_dbm=float(drive_in.value) if drive_in is not None else None,
                            )
                            pdlg.close()
                            ctx.on_slot_mutated(sl.slot_id)
                            ui.notify(f"Promoted {metric_name} to Governing Targets.", type="positive")

                        with ui.row().classes("w-full justify-end gap-2 mt-2"):
                            ui.button("Cancel", on_click=pdlg.close).props("flat dense")
                            ui.button("Confirm & Promote", on_click=_confirm_promote).props("unelevated color=primary dense")
                    pdlg.open()

                d_tbl.on(
                    "promote",
                    lambda e: _open_promote_dialog(str(e.args)),
                )

        if caches.rail_rollup is not None:
            with ui.expansion("DC Supply-Rail Power-Tree & Regulator Loss Rollup", value=False).classes("w-full mt-1"):
                ui.html(format_supply_rail_table_html(caches.rail_rollup), sanitize=False).classes("w-full overflow-x-auto")

    @ui.refreshable
    def exports_and_svg_panel() -> None:
        sl = session.active_slot
        if sl is None or sl.last_cascade is None:
            return
        chain = sl.doc.chain if sl.parent_suite_slot_id else (sl.last_resolved_chain or sl.doc.chain)
        base_chain = sl.source_preset_chain or sl.pinned_baseline_chain or sl.doc.chain
        base_label = (
            sl.source_preset_name
            or (f"Saved {sl.doc.name} baseline" if sl.pinned_baseline_chain is not None else sl.doc.name)
        )
        snippet = generate_override_snippet(
            base_chain,
            chain,
            source_label=f"Source: {base_label}",
        )

        def _export_eval(fmt: str) -> None:
            try:
                j_txt, c_txt, base = session.export_active_evaluation(sl.slot_id)
                if fmt == "json":
                    ui.download(j_txt.encode("utf-8"), filename=f"{base}.results.json")
                else:
                    ui.download(c_txt.encode("utf-8"), filename=f"{base}.results.csv")
            except Exception as exc:
                ui.notify(str(exc), type="negative")

        with ui.expansion("Exports, Schematics (SVG) & Python .model_copy Override", value=False).classes("w-full mt-2"):
            with ui.row().classes("gap-2 flex-wrap mb-2"):
                ui.button("Export Evaluation JSON", icon="code", on_click=lambda: _export_eval("json")).props("outline dense no-caps")
                ui.button("Export Evaluation CSV", icon="table_view", on_click=lambda: _export_eval("csv")).props("outline dense no-caps")
                ui.button(
                    "Export YAML Snapshot",
                    icon="description",
                    on_click=lambda: ui.download(
                        export_tuning_snapshot_yaml(chain, base_chain=base_chain).encode("utf-8"),
                        filename=safe_filename(sl.doc.name, "_snapshot.yaml"),
                    ),
                ).props("outline dense no-caps")
                ui.button(
                    "Copy Python .model_copy Override",
                    icon="content_copy",
                    on_click=lambda: (
                        ui.run_javascript(f"navigator.clipboard?.writeText({snippet!r})"),
                        ui.notify("Copied Python .model_copy override snippet.", type="positive"),
                    ),
                ).props("outline dense no-caps color=primary")
                sys_svg = render_system_svg(chain, result=sl.last_cascade, freq_idx=sl.freq_idx)
                eff_scen_svg = session.effective_scenario(sl.slot_id)
                act_svg = render_chain_svg(
                    chain, sl.last_cascade, freq_idx=sl.freq_idx, max_blocker_dbm=float(eff_scen_svg.max_blocker_dbm)
                )
                ui.button(
                    "Download System SVG",
                    icon="download",
                    on_click=lambda: ui.download(sys_svg.encode("utf-8"), filename=safe_filename(sl.doc.name, "_system.svg")),
                ).props("outline dense no-caps")
                ui.button(
                    "Download Active Path SVG",
                    icon="download",
                    on_click=lambda: ui.download(act_svg.encode("utf-8"), filename=safe_filename(sl.doc.name, "_active.svg")),
                ).props("outline dense no-caps")
            ui.code(snippet, language="python").classes("w-full text-xs")
            ui.html(sys_svg, sanitize=False).classes("w-full overflow-x-auto mt-2")

    signoff_controls_and_tables()
    tornado_plot = ui.plotly(plot_empty_state("OAT Tornado Risk Register", "Open Sign-Off tab to evaluate.")).classes("w-full mt-2")
    mc_plot = ui.plotly(plot_empty_state("Monte Carlo Yield Distributions", "Open Sign-Off tab to evaluate.")).classes("w-full mt-2")
    exports_and_svg_panel()

    def refresh() -> None:
        sl = session.active_slot
        if sl is None or ctx.active_workspace != "signoff":
            return
        signoff_controls_and_tables.refresh()
        exports_and_svg_panel.refresh()
        disp_name = session.display_name_for_slot(sl.slot_id)
        if not session.is_domain_fresh(sl.slot_id, "signoff"):
            wait_msg = (
                f"Evaluating {disp_name}..."
                if (sl.is_evaluating or sl.result_stale)
                else f"Computing Sign-Off statistics for {disp_name}..."
            )
            if tornado_plot is not None:
                tornado_plot.update_figure(plot_empty_state(f"OAT Tornado Risk Register — {disp_name}", wait_msg))
            if mc_plot is not None:
                mc_plot.update_figure(plot_empty_state(f"Monte Carlo Yield Distributions — {disp_name}", wait_msg))
            return
        caches = sl.domain_caches
        if tornado_plot is not None:
            if caches.tornado is not None:
                tornado_plot.update_figure(plot_tornado_risk(caches.tornado))
            else:
                tornado_plot.update_figure(plot_empty_state(f"OAT Tornado Risk Register — {disp_name}", "No OAT Tornado result available."))
        if mc_plot is not None:
            if caches.mc is not None:
                mc_plot.update_figure(plot_monte_carlo_distributions(caches.mc))
            else:
                mc_plot.update_figure(plot_empty_state(f"Monte Carlo Yield Distributions — {disp_name}", "No Monte Carlo result available."))

    return refresh
