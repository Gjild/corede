"""SystemSuite System Workspace — Budget, Installed Inventory, Planes, Configs, Routes, Handoffs & 3-Layer Coverage (UX-02, UX-11).

Zero RF physics math: delegates strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import uuid

from nicegui import ui

from corede.engine import (
    Allocation,
    FreqIntervalHz,
    Handoff,
    compute_budget,
    suggest_architectures,
)
from corede.render import (
    plot_empty_state,
    plot_suite_coverage_layers,
    render_suite_svg,
)
from corede.ui.stage_editor import open_new_receiver_in_suite_dialog
from corede.ui.toolbar import WorkbenchUIContext


def build_suite_system_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the System workspace and return its refresh callable."""
    session = ctx.session
    cov_plot_ref: dict[str, Any] = {"plot": None, "slot_id": None}

    def _mutate(slot_id: str, updater: Callable[[Any], Any]) -> None:
        session.update_suite(slot_id, updater)
        ctx.on_schedule_suite_eval(slot_id)

    @ui.refreshable
    def _panel() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            cov_plot_ref["plot"] = None
            ui.label("No SystemSuite open.").classes("text-sm text-slate-500 p-4")
            return
        suite = s_slot.suite
        rec = s_slot.last_record
        active_case_id = s_slot.active_case_id or (suite.brief.cases[0].case_id if suite.brief.cases else None)
        active_svc_id = s_slot.active_service_id or (
            next((s.service_id for s in suite.brief.services if s.case_id == active_case_id), None)
            or (suite.brief.services[0].service_id if suite.brief.services else None)
        )
        active_svc = next((s for s in suite.brief.services if s.service_id == active_svc_id), None)

        # 1. Top-Down System Budget Card
        if active_svc is not None:
            with ui.expansion("Top-Down Service Budget & Starter Feasibility", icon="calculate", value=False).classes("w-full bg-white border rounded mb-2"):
                with ui.column().classes("w-full p-2 gap-1"):
                    f_lo = min(iv.f_min_hz for iv in active_svc.required_intervals_hz)
                    f_hi = max(iv.f_max_hz for iv in active_svc.required_intervals_hz)
                    from corede.engine import RequirementSpec

                    b_spec = RequirementSpec(
                        name=active_svc.label,
                        f_min_hz=f_lo,
                        f_max_hz=f_hi,
                        rtbw_hz=float(active_svc.rtbw_hz or 20e6),
                        rbw_hz=float(active_svc.rbw_hz or 1e3),
                        ref_snr_db=float(active_svc.ref_snr_db if active_svc.ref_snr_db is not None else 10.0),
                    )
                    try:
                        b_res = compute_budget(b_spec)
                        bb = next(iter(b_res.bands.values()))
                        max_nf_s = f"{float(np.min(bb.max_nf_db)):.1f} dB" if np.all(np.isfinite(bb.max_nf_db)) else "INFEASIBLE"
                        min_iip3_s = f"{float(np.max(bb.min_iip3_dbm)):.1f} dBm" if np.all(np.isfinite(bb.min_iip3_dbm)) else "INFEASIBLE"
                        ui.label(
                            f"Band {f_lo/1e6:g}–{f_hi/1e6:g} MHz · Max NF={max_nf_s} · "
                            f"Min IIP3={min_iip3_s} · "
                            f"Ext-Noise Limited={bb.external_noise_limited}"
                        ).classes("text-xs text-slate-800")
                        for w in b_res.warnings:
                            ui.label(f"Budget Note: {w.message}").classes("text-xs text-amber-800")
                    except Exception as exc:
                        ui.label(f"Budget preview unavailable: {exc}").classes("text-xs text-slate-500")

        # 2. Installed Inventory, Planes & Chassis Owner Ledger
        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label("Installed Receivers, Physical Planes & Chassis Membership").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("gap-1.5"):
                    def _open_import_member() -> None:
                        if ctx.workspace_io is None:
                            ui.notify("Use the New SystemSuite wizard or upload from Receivers.", type="info")
                            return
                        d_files = [f for f in ctx.workspace_io.list_workspace_files() if f.kind == "design"]
                        if not d_files:
                            ui.notify("No .corede.json files found in workspace.", type="info")
                            return
                        box = {"rel": d_files[0].rel_path, "direct_map": False}
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label("Import Receiver into Suite").classes("text-sm font-bold mb-2")
                            ui.select(options={f.rel_path: f.rel_path for f in d_files}, value=box["rel"], label="Design File", on_change=lambda e: box.__setitem__("rel", str(e.value))).props("outlined dense").classes("w-full mb-2")
                            ui.checkbox("Confirm direct same-plane correspondence", value=False, on_change=lambda e: box.__setitem__("direct_map", bool(e.value))).classes("text-xs mb-2")

                            def _commit_imp() -> None:
                                try:
                                    full_p = ctx.workspace_io.resolve_safe_path(box["rel"])  # type: ignore[union-attr]
                                    did = f"def_{uuid.uuid4().hex[:6]}"
                                    req_p = active_svc.required_plane_id if active_svc else (suite.brief.physical_planes[0].plane_id if suite.brief.physical_planes else None)
                                    session.import_design_into_suite_slot(
                                        s_slot.slot_id,
                                        full_p,
                                        definition_id=did,
                                        workspace_root=ctx.workspace_io.root,  # type: ignore[union-attr]
                                        direct_map_to_plane_id=(req_p if box["direct_map"] else None),
                                    )
                                    dlg.close()
                                    ctx.on_schedule_suite_eval(s_slot.slot_id)
                                except Exception as exc:
                                    ui.notify(str(exc), type="negative")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Import", on_click=_commit_imp).props("unelevated color=primary dense")
                        dlg.open()

                    if ctx.workspace_io is not None:
                        ui.button("Import Receiver", icon="upload_file", on_click=_open_import_member).props("outline dense size=sm no-caps color=primary")
                    ui.button(
                        "New Receiver",
                        icon="add",
                        on_click=lambda: open_new_receiver_in_suite_dialog(ctx, s_slot.slot_id),
                    ).props("unelevated dense size=sm no-caps color=primary")

            with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
                for def_obj in suite.designs:
                    insts = [i for i in suite.instances if i.definition_id == def_obj.definition_id]
                    with ui.card().classes("p-2.5 border border-slate-200 bg-slate-50 min-w-[260px]"):
                        ui.label(f"{def_obj.label} ({def_obj.definition_id})").classes("text-xs font-bold text-slate-900")
                        ui.label(f"Instances: {', '.join(i.instance_id for i in insts) or 'none'}").classes("text-[11px] text-slate-600")
                        with ui.row().classes("gap-1 mt-1"):
                            ui.button(
                                "Open in Member Workbench",
                                icon="open_in_new",
                                on_click=lambda did=def_obj.definition_id: ctx.on_drill_into_suite_member(s_slot.slot_id, did),
                            ).props("flat dense size=sm no-caps color=primary")
                            if len(insts) > 1:
                                ui.button(
                                    f"Clone for {insts[-1].instance_id}",
                                    on_click=lambda iid=insts[-1].instance_id: (
                                        session.clone_definition_and_reassign_instance(s_slot.slot_id, iid),
                                        ctx.on_schedule_suite_eval(s_slot.slot_id),
                                    ),
                                ).props("flat dense size=sm no-caps")

            # Chassis Owner Membership & Plane Correspondence
            if suite.instances or suite.resources:
                ui.label("Chassis Owner Ledger & Interface Plane Mapping").classes("text-xs font-bold text-slate-700 mt-1")
                for inst in suite.instances:
                    with ui.row().classes("w-full items-center gap-2 border-b border-slate-100 py-1 flex-wrap"):
                        ui.label(f"Instance {inst.instance_id} (def={inst.definition_id}, native={inst.native_plane_id})").classes("text-xs w-72")
                        ui.select(
                            options=["included", "excluded", "unresolved"],
                            value=inst.chassis_membership,
                            label="Chassis",
                            on_change=lambda e, iid=inst.instance_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "instances": [
                                            x.model_copy(update={"chassis_membership": str(e.value)}) if x.instance_id == iid else x
                                            for x in s.instances
                                        ]
                                    }
                                ),
                            ),
                        ).props("outlined dense").classes("w-36")
                for ifc in suite.interfaces:
                    inst_m = next((i for i in suite.instances if i.instance_id == ifc.target_instance_id), None)
                    req_p = active_svc.required_plane_id if active_svc else (suite.brief.physical_planes[0].plane_id if suite.brief.physical_planes else "")
                    nat_p = inst_m.native_plane_id if inst_m else ""
                    mapped = bool(nat_p and req_p and ifc.direct_plane_correspondence.get(nat_p) == req_p)
                    with ui.row().classes("w-full items-center gap-2 border-b border-slate-100 py-1 flex-wrap"):
                        ui.label(f"Interface {ifc.interface_id} ({ifc.role} -> {ifc.target_instance_id or 'unattached'})").classes("text-xs w-72")
                        ui.badge("DIRECT MATCH" if mapped else "UNMAPPED", color="positive" if mapped else "warning").props("dense")
                        if nat_p and req_p:
                            ui.checkbox(
                                f"Maps {nat_p} -> {req_p}",
                                value=mapped,
                                on_change=lambda e, ifid=ifc.interface_id, np=nat_p, rp=req_p: _mutate(
                                    s_slot.slot_id,
                                    lambda s: s.model_copy(
                                        update={
                                            "interfaces": [
                                                x.model_copy(
                                                    update={
                                                        "direct_plane_correspondence": (
                                                            {**x.direct_plane_correspondence, np: rp}
                                                            if e.value
                                                            else {k: v for k, v in x.direct_plane_correspondence.items() if k != np}
                                                        )
                                                    }
                                                )
                                                if x.interface_id == ifid
                                                else x
                                                for x in s.interfaces
                                            ]
                                        }
                                    ),
                                ),
                            ).classes("text-xs")

        # 3. Configuration, Case Assignment, Routes & Joint Crossover Move (UX-02)
        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1 flex-wrap gap-2"):
                ui.label("Configurations, Allocations & Crossover Seams").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("gap-1.5"):
                    if active_svc is not None and len(suite.allocations) >= 2:
                        def _open_crossover_dialog() -> None:
                            svc_allocs = [a for a in suite.allocations if a.service_id == active_svc.service_id]
                            if len(svc_allocs) < 2:
                                ui.notify("Need at least two allocations on the selected service.", type="info")
                                return
                            box = {
                                "from_id": svc_allocs[0].allocation_id,
                                "to_id": svc_allocs[1].allocation_id,
                                "seam_mhz": svc_allocs[0].eligible_intervals_hz[-1].f_max_hz / 1e6,
                                "from_pri": svc_allocs[0].priority,
                                "to_pri": svc_allocs[1].priority,
                            }
                            with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                                ui.label("Move Crossover Seam (Joint Edit)").classes("text-sm font-bold mb-2")
                                ui.select(options={a.allocation_id: f"{a.allocation_id} ({a.instance_id})" for a in svc_allocs}, value=box["from_id"], label="From Allocation", on_change=lambda e: box.__setitem__("from_id", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                                ui.select(options={a.allocation_id: f"{a.allocation_id} ({a.instance_id})" for a in svc_allocs}, value=box["to_id"], label="To Allocation", on_change=lambda e: box.__setitem__("to_id", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                                ui.number("New Seam Frequency (MHz)", value=box["seam_mhz"], min=0.001, step=50.0, on_change=lambda e: box.__setitem__("seam_mhz", float(e.value or 6000.0))).props("outlined dense").classes("w-full mb-1.5")
                                with ui.row().classes("w-full gap-2 mb-2"):
                                    ui.number("From Priority", value=box["from_pri"], step=1, on_change=lambda e: box.__setitem__("from_pri", int(e.value or 1))).props("outlined dense").classes("flex-1")
                                    ui.number("To Priority", value=box["to_pri"], step=1, on_change=lambda e: box.__setitem__("to_pri", int(e.value or 2))).props("outlined dense").classes("flex-1")

                                def _apply_move() -> None:
                                    try:
                                        session.apply_joint_crossover_move(
                                            s_slot.slot_id,
                                            service_id=active_svc.service_id,
                                            from_allocation_id=box["from_id"],
                                            to_allocation_id=box["to_id"],
                                            new_seam_freq_hz=float(box["seam_mhz"]) * 1e6,
                                            new_from_priority=int(box["from_pri"]),
                                            new_to_priority=int(box["to_pri"]),
                                        )
                                        dlg.close()
                                        ctx.on_schedule_suite_eval(s_slot.slot_id)
                                        ui.notify("Moved crossover seam and updated handoff.", type="positive")
                                    except Exception as exc:
                                        ui.notify(f"Rejected crossover move: {exc}", type="negative")

                                with ui.row().classes("w-full justify-end gap-2"):
                                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                    ui.button("Apply Move", on_click=_apply_move).props("unelevated color=primary dense")
                            dlg.open()

                        ui.button("Move Crossover (Joint Edit)", icon="alt_route", on_click=_open_crossover_dialog).props("unelevated color=indigo dense size=sm no-caps")

            # Active Case Configuration Modes & Availability
            if active_case_id and suite.configurations:
                ca = next((c for c in suite.case_assignments if c.case_id == active_case_id), None)
                cfg = next((c for c in suite.configurations if ca and c.config_id == ca.config_id), suite.configurations[0])
                with ui.row().classes("w-full items-center gap-2 flex-wrap mb-2"):
                    ui.label(f"Config '{cfg.config_id}' for Case '{active_case_id}':").classes("text-xs font-semibold text-slate-700")
                    for inst in suite.instances:
                        ui.select(
                            options=["active", "standby", "off"],
                            value=cfg.instance_modes.get(inst.instance_id, "active"),
                            label=f"{inst.instance_id} mode",
                            on_change=lambda e, iid=inst.instance_id, cid=cfg.config_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "configurations": [
                                            c.model_copy(update={"instance_modes": {**c.instance_modes, iid: str(e.value)}})
                                            if c.config_id == cid
                                            else c
                                            for c in s.configurations
                                        ]
                                    }
                                ),
                            ),
                        ).props("outlined dense").classes("w-36")
                    for ifc in suite.interfaces:
                        ui.select(
                            options=["available", "unavailable", "unresolved"],
                            value=cfg.interface_availability.get(ifc.interface_id, "available"),
                            label=f"{ifc.interface_id} avail",
                            on_change=lambda e, ifid=ifc.interface_id, cid=cfg.config_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "configurations": [
                                            c.model_copy(update={"interface_availability": {**c.interface_availability, ifid: str(e.value)}})
                                            if c.config_id == cid
                                            else c
                                            for c in s.configurations
                                        ]
                                    }
                                ),
                            ),
                        ).props("outlined dense").classes("w-40")

            # Allocation Table with inline interval/priority edit
            for al in suite.allocations:
                ivs_s = ", ".join(f"{iv.f_min_hz/1e6:g}–{iv.f_max_hz/1e6:g} MHz" for iv in al.eligible_intervals_hz)
                ui.label(
                    f"Allocation {al.allocation_id}: {al.service_id} -> {al.instance_id}/{al.interface_id} | {ivs_s} | {al.role} | priority={al.priority}"
                ).classes("text-xs text-slate-700")

        # 4. 3-Layer Coverage View & Accessible Interval Table (UX-11)
        with ui.card().classes("w-full p-3"):
            ui.label("System Architecture & 3-Layer Frequency Coverage").classes("text-sm font-bold text-slate-800 mb-1")
            if rec is not None:
                ui.html(render_suite_svg(rec), sanitize=False).classes("w-full overflow-x-auto mb-2")
                if active_svc_id and active_svc_id in rec.routing_by_service:
                    fig_cov = plot_suite_coverage_layers(rec, active_svc_id)
                    cov_plot_ref["plot"] = ui.plotly(fig_cov).classes("w-full h-80 mb-2")
                    rt_s = rec.routing_by_service[active_svc_id]
                    rows = []
                    for sp in rt_s.selected_spans:
                        lo_b = "[" if sp.get("include_lo", True) else "("
                        hi_b = "]" if sp.get("include_hi", True) else ")"
                        rows.append(
                            {
                                "kind": "Selected",
                                "range": f"{lo_b}{sp['f_lo_hz']/1e6:.6g}, {sp['f_hi_hz']/1e6:.6g}{hi_b} MHz",
                                "owner": f"{sp['instance_id']} / {sp['interface_id']}",
                                "note": f"allocs={','.join(sp.get('allocation_ids', []))}",
                            }
                        )
                    for ua in rt_s.uncovered_spans:
                        rows.append(
                            {
                                "kind": "Uncovered Gap",
                                "range": f"{ua['f_lo_hz']/1e6:.6g}–{ua['f_hi_hz']/1e6:.6g} MHz",
                                "owner": "None",
                                "note": ua.get("reason", "gap"),
                            }
                        )
                    for sm in rt_s.seams:
                        rows.append(
                            {
                                "kind": "Physical Seam",
                                "range": f"{sm['seam_freq_hz']/1e6:.6g} MHz",
                                "owner": f"{sm['from_instance_id']} -> {sm['to_instance_id']}",
                                "note": f"{sm['from_interface_id']} -> {sm['to_interface_id']}",
                            }
                        )
                    if rows:
                        ui.table(
                            columns=[
                                {"name": "kind", "label": "Type", "field": "kind", "align": "left"},
                                {"name": "range", "label": "Frequency", "field": "range", "align": "left"},
                                {"name": "owner", "label": "Owner / Transition", "field": "owner", "align": "left"},
                                {"name": "note", "label": "Details", "field": "note", "align": "left"},
                            ],
                            rows=rows,
                        ).props("dense flat bordered wrap-cells").classes("w-full")
                else:
                    cov_plot_ref["plot"] = ui.plotly(plot_empty_state("Coverage Layers", "Select a service to view coverage.")).classes("w-full h-64")

    _panel()
    return _panel.refresh
