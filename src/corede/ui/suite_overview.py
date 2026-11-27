"""Thin NiceGUI SystemSuite Overview workspace (zero RF physics math)."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from corede.engine import ChassisPowerEntry, evaluate_suite, export_suite_result_json
from corede.render import (
    plot_suite_chassis_power,
    plot_suite_sampled_metric,
    render_suite_svg,
)
from corede.ui.toolbar import WorkbenchUIContext
from corede.ui.workspace_io import safe_filename


def build_suite_workspace(ctx: WorkbenchUIContext):
    """Render the SystemSuite Overview tab and return its refresh callable."""
    session = ctx.session
    container = ui.column().classes("w-full gap-2")

    def _refresh() -> None:
        container.clear()
        s_slot = session.active_suite_slot
        with container:
            if s_slot is None:
                ui.label("No SystemSuite open. Use Open File or Workspace Files to open a .corede-suite.json.").classes(
                    "text-sm text-slate-500 p-4"
                )
                return

            suite = s_slot.suite
            rec = s_slot.last_record

            # Top status & actions bar
            with ui.card().classes("w-full p-3 bg-slate-50 border border-slate-200"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    with ui.column().classes("gap-0.5"):
                        with ui.row().classes("items-center gap-2"):
                            ui.label(suite.name).classes("text-base font-bold text-slate-900")
                            if s_slot.is_dirty:
                                ui.badge("Unsaved", color="amber").props("dense")
                            if s_slot.is_evaluating:
                                ui.spinner(size="xs", color="primary")
                                ui.label("Evaluating suite...").classes("text-xs text-blue-600")
                            elif s_slot.result_stale:
                                ui.badge("Stale", color="orange").props("dense")
                        if suite.brief.engineering_question:
                            ui.label(suite.brief.engineering_question).classes("text-xs text-slate-600")
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        if rec is not None:
                            color_map = {
                                "PASS": "positive",
                                "FAIL": "negative",
                                "INVALID": "negative",
                            }
                            ui.badge(rec.overall_status.value, color=color_map.get(rec.overall_status.value, "warning")).props(
                                "dense"
                            )
                            ui.label(f"Run: {rec.suite_run_id[:12]}").classes("text-xs font-mono text-slate-600")
                            ui.button(
                                "Export Suite JSON",
                                icon="download",
                                on_click=lambda: ui.download(
                                    export_suite_result_json(rec).encode("utf-8"),
                                    filename=safe_filename(rec.suite_name, ".suite-result.json"),
                                ),
                            ).props("outline dense size=sm no-caps")
                            ui.button(
                                "Export Suite HTML",
                                icon="description",
                                on_click=lambda: (
                                    lambda h, fn: ui.download(h.encode("utf-8"), filename=fn)
                                )(*session.build_suite_report_html(s_slot.slot_id)),
                            ).props("outline dense size=sm no-caps")
                        ui.button(
                            "Re-evaluate",
                            icon="refresh",
                            on_click=lambda: ctx.on_schedule_suite_eval(s_slot.slot_id),
                        ).props("unelevated color=primary dense size=sm no-caps")

                if s_slot.last_error:
                    ui.label(f"Evaluation Error: {s_slot.last_error}").classes(
                        "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mt-2 w-full"
                    )

            # Installed Definitions & Instances (Drill-down)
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
                                    s_slot.slot_id, did
                                ),
                            ).props("flat dense size=sm no-caps color=primary").classes("mt-1")

            if rec is None:
                return

            # SVG Architecture Diagram
            with ui.card().classes("w-full p-3"):
                ui.label("SystemSuite Routing & Architecture").classes("text-sm font-bold text-slate-800 mb-1")
                ui.html(render_suite_svg(rec), sanitize=False).classes("w-full overflow-x-auto")

            # Governing Rows Table
            with ui.card().classes("w-full p-3"):
                ui.label("Governing Obligations & Status").classes("text-sm font-bold text-slate-800 mb-1")
                cols = [
                    {"name": "row_id", "label": "Requirement", "field": "row_id", "align": "left"},
                    {"name": "method", "label": "Method", "field": "method", "align": "left"},
                    {"name": "status", "label": "Status", "field": "status", "align": "left"},
                    {"name": "value", "label": "Value", "field": "value", "align": "right"},
                    {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                    {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                    {"name": "reason", "label": "Notes / Open Reason", "field": "reason", "align": "left"},
                ]
                rows_data = [
                    {
                        "row_id": r.row_id,
                        "method": r.method,
                        "status": r.status.value,
                        "value": f"{r.value:.4g} {r.unit or ''}".strip() if r.value is not None else "n/a",
                        "limit": f"{r.limit:.4g} {r.unit or ''}".strip() if r.limit is not None else "n/a",
                        "margin": f"{r.signed_margin:+.4g}" if r.signed_margin is not None else "n/a",
                        "reason": r.reason,
                    }
                    for r in rec.governing_rows
                ]
                ui.table(columns=cols, rows=rows_data, row_key="row_id").props("dense flat bordered").classes("w-full")

            # Sampled Traces & Chassis Power Plots
            with ui.row().classes("w-full gap-2 flex-wrap"):
                if rec.sample_traces:
                    first_tr = rec.sample_traces[0]
                    with ui.card().classes("flex-1 min-w-[420px] p-2"):
                        fig = plot_suite_sampled_metric(rec, first_tr.service_id, first_tr.metric)
                        ui.plotly(fig).classes("w-full h-80")
                if rec.power_summaries:
                    with ui.card().classes("flex-1 min-w-[420px] p-2"):
                        fig_p = plot_suite_chassis_power(rec)
                        ui.plotly(fig_p).classes("w-full h-80")

            # Recurring Editors: Primary Route Priority & Chassis Power Entries
            with ui.expansion("Recurring Route & Power Editors", icon="tune").classes("w-full bg-white border rounded"):
                with ui.column().classes("w-full p-2 gap-2"):
                    if suite.allocations:
                        ui.label("Allocation Priorities").classes("text-xs font-bold text-slate-700")
                        for idx, alloc in enumerate(suite.allocations):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(f"{alloc.allocation_id} ({alloc.service_id} -> {alloc.instance_id}/{alloc.interface_id})").classes("text-xs w-80")
                                ui.number(
                                    "Priority",
                                    value=alloc.priority,
                                    step=1,
                                    on_change=lambda e, i=idx: (
                                        None
                                        if e.value is None
                                        else (
                                            session.update_suite(
                                                s_slot.slot_id,
                                                lambda st, i=i, p=int(e.value): st.model_copy(
                                                    update={
                                                        "allocations": [
                                                            a.model_copy(update={"priority": p}) if k == i else a
                                                            for k, a in enumerate(st.allocations)
                                                        ]
                                                    }
                                                ),
                                            ),
                                            ctx.on_schedule_suite_eval(s_slot.slot_id),
                                        )
                                    ),
                                ).props("outlined dense").classes("w-28")

                    if suite.verification_inputs.chassis_power_entries:
                        ui.label("Chassis Power Entries (W)").classes("text-xs font-bold text-slate-700 mt-2")
                        for idx, pe in enumerate(suite.verification_inputs.chassis_power_entries):
                            if pe.power_w is not None:
                                with ui.row().classes("items-center gap-2"):
                                    ui.label(f"{pe.entry_id} ({pe.owner_id or pe.scope_kind}, {pe.bound_kind})").classes("text-xs w-80")
                                    ui.number(
                                        "Power (W)",
                                        value=pe.power_w,
                                        min=0.0,
                                        step=0.5,
                                        on_change=lambda e, i=idx: (
                                            None
                                            if e.value is None
                                            else (
                                                session.update_suite(
                                                    s_slot.slot_id,
                                                    lambda st, i=i, pw=float(e.value): st.model_copy(
                                                        update={
                                                            "verification_inputs": st.verification_inputs.model_copy(
                                                                update={
                                                                    "chassis_power_entries": [
                                                                        en.model_copy(update={"power_w": pw}) if k == i else en
                                                                        for k, en in enumerate(st.verification_inputs.chassis_power_entries)
                                                                    ]
                                                                }
                                                            )
                                                        }
                                                    ),
                                                ),
                                                ctx.on_schedule_suite_eval(s_slot.slot_id),
                                            )
                                        ),
                                    ).props("outlined dense").classes("w-28")

    ctx.workspace_refreshers["suite"] = _refresh
    return _refresh
