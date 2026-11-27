"""Thin NiceGUI SystemSuite Overview workspace (zero RF physics math)."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from corede.engine import ComplianceStatus, compute_authoring_checkpoint
from corede.render import (
    plot_empty_state,
    plot_suite_chassis_power,
    plot_suite_sampled_metric,
    render_suite_svg,
)
from corede.ui.toolbar import WorkbenchUIContext

_SEVERITY_ORDER: dict[ComplianceStatus, int] = {
    ComplianceStatus.INVALID: 0,
    ComplianceStatus.FAIL: 1,
    ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH: 2,
    ComplianceStatus.UNEVALUATED: 3,
    ComplianceStatus.PROVISIONAL_EXTRAPOLATED: 4,
    ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: 5,
    ComplianceStatus.PROVISIONAL_ESTIMATED: 6,
    ComplianceStatus.PASS: 7,
    ComplianceStatus.NOT_APPLICABLE: 8,
}


def build_suite_workspace(ctx: WorkbenchUIContext):
    """Render the SystemSuite Overview tab with incremental refresh islands and return its refresh callable."""
    session = ctx.session
    ui_state_by_slot: dict[str, dict[str, Any]] = {}
    plot_refs: dict[str, Any] = {"sampled": None, "power": None, "slot_id": None}

    def _get_state(slot_id: str) -> dict[str, Any]:
        st = ui_state_by_slot.get(slot_id)
        if st is None:
            st = {
                "role_filter": "governing",
                "service_id": None,
                "metric": None,
                "temp_c": "all",
                "include_unmapped": False,
                "editor_expanded": False,
                "staged_priorities": {},
                "staged_power": {},
                "staged_checkpoint": None,
            }
            ui_state_by_slot[slot_id] = st
        return st

    def _sync_staged_inputs(s_slot: Any, st: dict[str, Any], *, force: bool = False) -> None:
        cp = compute_authoring_checkpoint(s_slot.suite)
        if force or st.get("staged_checkpoint") != cp:
            st["staged_priorities"] = {a.allocation_id: int(a.priority) for a in s_slot.suite.allocations}
            st["staged_power"] = {
                pe.entry_id: float(pe.power_w)
                for pe in s_slot.suite.verification_inputs.chassis_power_entries
                if pe.power_w is not None
            }
            st["staged_checkpoint"] = cp

    @ui.refreshable
    def suite_empty_or_shell() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            plot_refs["sampled"] = None
            plot_refs["power"] = None
            plot_refs["slot_id"] = None
            ui.label("No SystemSuite open. Use Open File or Workspace Files to open a .corede-suite.json.").classes(
                "text-sm text-slate-500 p-4"
            )
            return

        st = _get_state(s_slot.slot_id)
        _sync_staged_inputs(s_slot, st)

        @ui.refreshable
        def suite_status_bar() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None:
                return
            suite = cur_slot.suite
            rec = cur_slot.last_record
            exp_ctx = session.describe_suite_export_context(cur_slot.slot_id)

            with ui.card().classes("w-full p-3 bg-slate-50 border border-slate-200"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    with ui.column().classes("gap-0.5"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(suite.name).classes("text-base font-bold text-slate-900")
                            if cur_slot.is_dirty:
                                ui.badge("Unsaved", color="amber").props("dense")
                            if cur_slot.is_evaluating:
                                ui.spinner(size="xs", color="primary")
                                cp_short = (
                                    cur_slot.active_evaluation.input_key[:8]
                                    if cur_slot.active_evaluation is not None
                                    else ""
                                )
                                ui.label(f"Evaluating rev {cp_short}...").classes("text-xs text-blue-700 font-medium")
                            if exp_ctx.is_stale and rec is not None:
                                ui.badge("Stale Result", color="orange").props("dense").tooltip(
                                    exp_ctx.stale_reason or "Result is stale."
                                )
                        if suite.brief.engineering_question:
                            ui.label(suite.brief.engineering_question).classes("text-xs text-slate-600")
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        if rec is not None:
                            color_map = {
                                "PASS": "positive",
                                "FAIL": "negative",
                                "INVALID": "negative",
                            }
                            ui.badge(
                                rec.overall_status.value,
                                color=color_map.get(rec.overall_status.value, "warning"),
                            ).props("dense")
                            counts = {
                                "fail": sum(
                                    1 for r in rec.governing_rows if r.status in (ComplianceStatus.FAIL, ComplianceStatus.INVALID)
                                ),
                                "open": sum(
                                    1
                                    for r in rec.governing_rows
                                    if r.status in (ComplianceStatus.UNEVALUATED, ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH)
                                ),
                                "prov": sum(
                                    1
                                    for r in rec.governing_rows
                                    if r.status
                                    in (
                                        ComplianceStatus.PROVISIONAL_ESTIMATED,
                                        ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                                        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
                                    )
                                ),
                                "pass": sum(1 for r in rec.governing_rows if r.status == ComplianceStatus.PASS),
                            }
                            ui.label(
                                f"{counts['fail']} failed · {counts['open']} open · {counts['prov']} provisional · {counts['pass']} passed"
                            ).classes("text-[11px] text-slate-600")
                            ui.label(f"Run: {rec.suite_run_id[:12]}").classes("text-xs font-mono text-slate-600")

                            j_lbl = "Export Stale Run JSON" if exp_ctx.is_stale else "Export Suite JSON"
                            h_lbl = "Export Stale Run HTML" if exp_ctx.is_stale else "Export Suite HTML"
                            exp_col = "orange" if exp_ctx.is_stale else "primary"
                            ui.button(
                                j_lbl,
                                icon="download",
                                on_click=lambda: (
                                    lambda txt, fn: ui.download(txt.encode("utf-8"), filename=fn)
                                )(*session.build_suite_result_json(cur_slot.slot_id)),
                            ).props(f"outline dense size=sm no-caps color={exp_col}").tooltip(
                                exp_ctx.stale_reason or "Export canonical evaluated SuiteEvaluationRecord JSON"
                            )
                            ui.button(
                                h_lbl,
                                icon="description",
                                on_click=lambda: (
                                    lambda h, fn: ui.download(h.encode("utf-8"), filename=fn)
                                )(*session.build_suite_report_html(cur_slot.slot_id)),
                            ).props(f"outline dense size=sm no-caps color={exp_col}").tooltip(
                                exp_ctx.stale_reason or "Export offline HTML review from recorded evaluation"
                            )
                        ui.button(
                            "Re-evaluate",
                            icon="refresh",
                            on_click=lambda: ctx.on_schedule_suite_eval(cur_slot.slot_id),
                        ).props("unelevated color=primary dense size=sm no-caps")

                if cur_slot.last_error:
                    ui.label(f"Evaluation Error (Draft Repair Mode): {cur_slot.last_error}").classes(
                        "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mt-2 w-full"
                    )

        @ui.refreshable
        def suite_findings_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            with ui.card().classes("w-full p-3"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1"):
                    ui.label("Requirements & Obligations Matrix").classes("text-sm font-bold text-slate-800")
                    ui.select(
                        options={
                            "governing": f"Governing ({len(rec.governing_rows)})",
                            "diagnostic": f"Diagnostic ({len(rec.diagnostic_rows)})",
                            "exploratory": f"Exploratory ({len(rec.exploratory_rows)})",
                            "all": "All Roles",
                        },
                        value=cur_st["role_filter"],
                        label="Scope Role",
                        on_change=lambda e: (
                            cur_st.__setitem__("role_filter", str(e.value)),
                            suite_findings_panel.refresh(),
                        ),
                    ).props("outlined dense").classes("w-48")

                rf_val = cur_st["role_filter"]
                if rf_val == "governing":
                    raw_rows = list(rec.governing_rows)
                elif rf_val == "diagnostic":
                    raw_rows = list(rec.diagnostic_rows)
                elif rf_val == "exploratory":
                    raw_rows = list(rec.exploratory_rows)
                else:
                    raw_rows = [*rec.governing_rows, *rec.diagnostic_rows, *rec.exploratory_rows]

                sorted_rows = sorted(raw_rows, key=lambda r: (_SEVERITY_ORDER.get(r.status, 99), r.row_id))
                cols = [
                    {"name": "scope_label", "label": "Requirement", "field": "scope_label", "align": "left"},
                    {"name": "case_svc", "label": "Case / Service", "field": "case_svc", "align": "left"},
                    {"name": "status", "label": "Status", "field": "status", "align": "left"},
                    {"name": "value", "label": "Value", "field": "value", "align": "right"},
                    {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                    {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                    {"name": "reason", "label": "Notes / Open Reason", "field": "reason", "align": "left"},
                ]
                rows_data = []
                for r in sorted_rows:
                    val_str = f"{r.value:.4g} {r.unit or ''}".strip() if r.value is not None else "n/a"
                    if r.method == "chassis_power" and r.value is not None:
                        vk = r.details.get("value_kind")
                        if vk == "lower_subtotal_incomplete":
                            val_str += " (lower subtotal)"
                        elif vk == "nominal_estimate":
                            val_str += " (nominal est.)"
                    rows_data.append(
                        {
                            "row_id": r.row_id,
                            "scope_label": f"{r.scope_label} [{r.row_id}]",
                            "case_svc": " / ".join(x for x in (r.case_id, r.service_id, r.plane_id) if x) or "—",
                            "status": r.status.value,
                            "value": val_str,
                            "limit": f"{r.limit:.4g} {r.unit or ''}".strip() if r.limit is not None else "n/a",
                            "margin": f"{r.signed_margin:+.4g}" if r.signed_margin is not None else "n/a",
                            "reason": r.reason,
                        }
                    )
                ui.table(columns=cols, rows=rows_data, row_key="row_id").props(
                    "dense flat bordered wrap-cells"
                ).classes("w-full")

        @ui.refreshable
        def suite_diagram_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            with ui.card().classes("w-full p-3"):
                ui.label("SystemSuite Routing & Architecture").classes("text-sm font-bold text-slate-800 mb-1")
                ui.html(render_suite_svg(cur_slot.last_record), sanitize=False).classes("w-full overflow-x-auto")

        @ui.refreshable
        def suite_members_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None:
                return
            suite = cur_slot.suite
            with ui.card().classes("w-full p-3"):
                ui.label("Installed Receiver Definitions & Instances").classes("text-sm font-bold text-slate-800 mb-1")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    for def_obj in suite.designs:
                        insts = [i for i in suite.instances if i.definition_id == def_obj.definition_id]
                        inst_lbl = ", ".join(i.instance_id for i in insts) or "none"
                        with ui.card().classes("p-2.5 border border-slate-200 bg-white min-w-[260px]"):
                            ui.label(f"{def_obj.label} ({def_obj.definition_id})").classes("text-xs font-bold text-slate-900")
                            ui.label(f"Instances: {inst_lbl}").classes("text-[11px] text-slate-600")
                            ui.button(
                                "Open in Member Workbench",
                                icon="open_in_new",
                                on_click=lambda did=def_obj.definition_id: ctx.on_drill_into_suite_member(
                                    cur_slot.slot_id, did
                                ),
                            ).props("flat dense size=sm no-caps color=primary").classes("mt-1")

        def _update_plots() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            if rec.sample_traces and plot_refs["sampled"] is not None:
                svc_ids = sorted({t.service_id for t in rec.sample_traces})
                if cur_st["service_id"] not in svc_ids:
                    cur_st["service_id"] = svc_ids[0]
                metrics = sorted({t.metric for t in rec.sample_traces if t.service_id == cur_st["service_id"]})
                if cur_st["metric"] not in metrics:
                    cur_st["metric"] = metrics[0]
                t_val = None if cur_st["temp_c"] == "all" else float(cur_st["temp_c"])
                fig = plot_suite_sampled_metric(
                    rec,
                    cur_st["service_id"],
                    cur_st["metric"],
                    temp_c=t_val,
                    include_unmapped_native=bool(cur_st["include_unmapped"]),
                )
                plot_refs["sampled"].update_figure(fig)
            elif plot_refs["sampled"] is not None:
                plot_refs["sampled"].update_figure(plot_empty_state("Sampled Performance", "No sampled traces recorded."))

            if rec.power_summaries and plot_refs["power"] is not None:
                plot_refs["power"].update_figure(plot_suite_chassis_power(rec))
            elif plot_refs["power"] is not None:
                plot_refs["power"].update_figure(plot_empty_state("Chassis Power", "No chassis power scopes evaluated."))

        @ui.refreshable
        def suite_plot_controls_and_cards() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            if not rec.sample_traces and not rec.power_summaries:
                return

            with ui.row().classes("w-full gap-2 flex-wrap"):
                if rec.sample_traces:
                    svc_ids = sorted({t.service_id for t in rec.sample_traces})
                    if cur_st["service_id"] not in svc_ids:
                        cur_st["service_id"] = svc_ids[0]
                    metrics = sorted({t.metric for t in rec.sample_traces if t.service_id == cur_st["service_id"]})
                    if cur_st["metric"] not in metrics:
                        cur_st["metric"] = metrics[0]
                    temps = sorted({t.temp_c for t in rec.sample_traces if t.service_id == cur_st["service_id"] and t.metric == cur_st["metric"]})
                    temp_opts: dict[str, str] = {"all": "All Corners"}
                    for t in temps:
                        temp_opts[str(t)] = f"{t:+g} °C"
                    if cur_st["temp_c"] not in temp_opts:
                        cur_st["temp_c"] = "all"

                    with ui.card().classes("flex-1 min-w-[340px] p-2"):
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mb-1"):
                            ui.select(
                                options=svc_ids,
                                value=cur_st["service_id"],
                                label="Service",
                                on_change=lambda e: (
                                    cur_st.__setitem__("service_id", str(e.value)),
                                    _update_plots(),
                                ),
                            ).props("outlined dense").classes("w-36")
                            ui.select(
                                options=metrics,
                                value=cur_st["metric"],
                                label="Metric",
                                on_change=lambda e: (
                                    cur_st.__setitem__("metric", str(e.value)),
                                    _update_plots(),
                                ),
                            ).props("outlined dense").classes("w-28")
                            ui.select(
                                options=temp_opts,
                                value=cur_st["temp_c"],
                                label="Corner",
                                on_change=lambda e: (
                                    cur_st.__setitem__("temp_c", str(e.value)),
                                    _update_plots(),
                                ),
                            ).props("outlined dense").classes("w-32")
                            ui.checkbox(
                                "Show unmapped native",
                                value=bool(cur_st["include_unmapped"]),
                                on_change=lambda e: (
                                    cur_st.__setitem__("include_unmapped", bool(e.value)),
                                    _update_plots(),
                                ),
                            ).classes("text-xs")
                        t_val = None if cur_st["temp_c"] == "all" else float(cur_st["temp_c"])
                        fig = plot_suite_sampled_metric(
                            rec,
                            cur_st["service_id"],
                            cur_st["metric"],
                            temp_c=t_val,
                            include_unmapped_native=bool(cur_st["include_unmapped"]),
                        )
                        plot_refs["sampled"] = ui.plotly(fig).classes("w-full h-80")

                if rec.power_summaries:
                    with ui.card().classes("flex-1 min-w-[340px] p-2"):
                        fig_p = plot_suite_chassis_power(rec)
                        plot_refs["power"] = ui.plotly(fig_p).classes("w-full h-80")

        @ui.refreshable
        def suite_editors_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None:
                return
            suite = cur_slot.suite
            cur_st = _get_state(cur_slot.slot_id)
            _sync_staged_inputs(cur_slot, cur_st)

            def _build_candidate_suite() -> Any:
                new_allocs = [
                    a.model_copy(update={"priority": int(cur_st["staged_priorities"].get(a.allocation_id, a.priority))})
                    for a in suite.allocations
                ]
                new_power = [
                    (
                        pe.model_copy(update={"power_w": float(cur_st["staged_power"][pe.entry_id])})
                        if pe.entry_id in cur_st["staged_power"] and pe.power_w is not None
                        else pe
                    )
                    for pe in suite.verification_inputs.chassis_power_entries
                ]
                return suite.model_copy(
                    update={
                        "allocations": new_allocs,
                        "verification_inputs": suite.verification_inputs.model_copy(
                            update={"chassis_power_entries": new_power}
                        ),
                    }
                )

            with ui.expansion(
                "Recurring Route & Power Editors",
                icon="tune",
                value=bool(cur_st["editor_expanded"]),
                on_value_change=lambda e: cur_st.__setitem__("editor_expanded", bool(e.value)),
            ).classes("w-full bg-white border rounded"):
                with ui.column().classes("w-full p-2 gap-2"):
                    @ui.refreshable
                    def _preview_box() -> None:
                        cand = _build_candidate_suite()
                        preview = session.preview_suite_routing_edit(cur_slot.slot_id, cand)
                        if preview.blocking_issues:
                            for iss in preview.blocking_issues:
                                ui.label(f"Blocking Issue: {iss.message}").classes(
                                    "text-xs text-red-700 bg-red-50 border border-red-200 rounded px-2 py-1 w-full"
                                )
                        else:
                            for sd in preview.services:
                                for iss in sd.issues:
                                    ui.label(iss.message).classes(
                                        "text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 w-full"
                                    )
                        with ui.row().classes("items-center gap-2 mt-1"):
                            ui.button(
                                "Apply Route & Power Edits",
                                icon="check",
                                on_click=lambda: _apply_staged(),
                            ).props("unelevated color=primary dense size=sm no-caps").set_enabled(preview.valid)
                            ui.button(
                                "Reset Staged",
                                icon="restart_alt",
                                on_click=lambda: (
                                    _sync_staged_inputs(cur_slot, cur_st, force=True),
                                    suite_editors_panel.refresh(),
                                ),
                            ).props("flat dense size=sm no-caps")

                    def _apply_staged() -> None:
                        cand = _build_candidate_suite()
                        preview = session.preview_suite_routing_edit(cur_slot.slot_id, cand)
                        if not preview.valid:
                            ui.notify(preview.blocking_issues[0].message, type="negative")
                            return
                        session.update_suite(cur_slot.slot_id, lambda _s: cand)
                        _sync_staged_inputs(cur_slot, cur_st, force=True)
                        ctx.on_schedule_suite_eval(cur_slot.slot_id)
                        ui.notify("Applied staged suite edits.", type="info")

                    if suite.allocations:
                        ui.label("Allocation Priorities (Staged — Click Apply to Commit)").classes(
                            "text-xs font-bold text-slate-700"
                        )
                        for alloc in suite.allocations:
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.label(
                                    f"{alloc.allocation_id} ({alloc.service_id} -> {alloc.instance_id}/{alloc.interface_id})"
                                ).classes("text-xs w-80")
                                ui.number(
                                    "Priority",
                                    value=cur_st["staged_priorities"].get(alloc.allocation_id, alloc.priority),
                                    step=1,
                                    on_change=lambda e, aid=alloc.allocation_id: (
                                        None
                                        if e.value is None
                                        else (
                                            cur_st["staged_priorities"].__setitem__(aid, int(round(float(e.value)))),
                                            _preview_box.refresh(),
                                        )
                                    ),
                                ).props("outlined dense").classes("w-28")

                    if suite.verification_inputs.chassis_power_entries:
                        ui.label("Chassis Power Scalar Entries (W)").classes("text-xs font-bold text-slate-700 mt-2")
                        for pe in suite.verification_inputs.chassis_power_entries:
                            if pe.power_w is not None:
                                with ui.row().classes("items-center gap-2 flex-wrap"):
                                    ui.label(
                                        f"{pe.entry_id} ({pe.owner_id or pe.scope_kind}, {pe.bound_kind})"
                                    ).classes("text-xs w-80")
                                    ui.number(
                                        "Power (W)",
                                        value=cur_st["staged_power"].get(pe.entry_id, pe.power_w),
                                        min=0.0,
                                        step=0.5,
                                        on_change=lambda e, eid=pe.entry_id: (
                                            None
                                            if e.value is None
                                            else (
                                                cur_st["staged_power"].__setitem__(eid, float(e.value)),
                                                _preview_box.refresh(),
                                            )
                                        ),
                                    ).props("outlined dense").classes("w-28")

                    _preview_box()

        suite_status_bar()
        suite_members_panel()
        suite_findings_panel()
        suite_diagram_panel()
        suite_plot_controls_and_cards()
        suite_editors_panel()

        ctx.suite_status_refreshers[:] = [suite_status_bar.refresh]

        def _refresh_results_in_place() -> None:
            suite_status_bar.refresh()
            suite_members_panel.refresh()
            suite_findings_panel.refresh()
            suite_diagram_panel.refresh()
            if plot_refs["sampled"] is not None or plot_refs["power"] is not None:
                _update_plots()
            else:
                suite_plot_controls_and_cards.refresh()
            suite_editors_panel.refresh()

        ctx.suite_result_refreshers[:] = [_refresh_results_in_place]

    suite_empty_or_shell()

    def _refresh() -> None:
        s_slot = session.active_suite_slot
        cur_sid = s_slot.slot_id if s_slot is not None else None
        if plot_refs["slot_id"] != cur_sid:
            plot_refs["slot_id"] = cur_sid
            suite_empty_or_shell.refresh()
        elif ctx.suite_result_refreshers:
            ctx.suite_result_refreshers[0]()
        else:
            suite_empty_or_shell.refresh()

    ctx.workspace_refreshers["suite"] = _refresh
    return _refresh
