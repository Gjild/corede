"""SystemSuite System Workspace — Budget, Installed Inventory, Planes, Configs, Routes, Handoffs & 3-Layer Coverage (UX-02, UX-11).

Zero RF physics math: delegates strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import uuid

from nicegui import ui
import numpy as np

from corede.engine import (
    Allocation,
    CaseAssignment,
    FreqIntervalHz,
    Handoff,
    InternalAttachment,
    Mixer,
    OperatingConfiguration,
    ReceiverInstance,
    RequirementSpec,
    SampledTargetRequirement,
    SharedResource,
    SystemInterface,
    SystemSuite,
    compute_budget,
    preview_routing_edit,
)
from corede.render import (
    plot_empty_state,
    plot_suite_coverage_layers,
    render_suite_svg,
)
from corede.ui.form_parsing import (
    parse_required_float,
    parse_required_int,
    validate_freq_interval_mhz,
)
from corede.ui.stage_editor import open_new_receiver_in_suite_dialog
from corede.ui.suite_route_ui import describe_route_preview, frequency_mhz, route_span_label
from corede.ui.toolbar import WorkbenchUIContext


def _set_mode(mapping: dict[str, str], object_id: str, value: str) -> None:
    if value == "unresolved":
        mapping.pop(object_id, None)
    else:
        mapping[object_id] = value


_MODE_OPTIONS = {"unresolved": "Unresolved", "active": "Active", "standby": "Standby", "off": "Off"}
_AVAILABILITY = {"unresolved": "Unresolved", "available": "Available", "unavailable": "Unavailable"}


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
        case_services = [svc for svc in suite.brief.services if svc.case_id == active_case_id]
        active_svc_id = next(
            (svc.service_id for svc in case_services if svc.service_id == s_slot.active_service_id),
            case_services[0].service_id if case_services else None,
        )
        active_svc = next((s for s in suite.brief.services if s.service_id == active_svc_id), None)
        plane_ids = [p.plane_id for p in suite.brief.physical_planes]
        def_ids = [d.definition_id for d in suite.designs]
        inst_ids = [i.instance_id for i in suite.instances]
        res_ids = [r.resource_id for r in suite.resources]
        svc_ids = [s.service_id for s in suite.brief.services]

        # 1. Top-Down System Budget Card
        if active_svc is not None:
            with ui.expansion("Top-Down Service Budget & Starter Feasibility", icon="calculate", value=False).classes("w-full bg-white border rounded mb-2"):
                service_targets = [
                    requirement for requirement in suite.brief.requirements
                    if isinstance(requirement, SampledTargetRequirement)
                    and requirement.service_id == active_svc.service_id and requirement.role == "governing"
                ]
                if not service_targets:
                    ui.label("Add a governing MDS or SFDR3 requirement to derive a budget for this service.").classes("text-xs text-slate-600")
                for requirement in service_targets:
                    mds = requirement.metric == "MDS"
                    unit = "dBm max" if mds else "dB min"
                    ui.label(f"{requirement.label} [{requirement.requirement_id}] · {requirement.limit:g} {unit}").classes("text-xs font-semibold")
                    if active_svc.rbw_hz is None or active_svc.rtbw_hz is None or active_svc.ref_snr_db is None:
                        ui.label("Set service RBW, RTBW and reference SNR to derive the budget.").classes("text-xs text-amber-800")
                        continue
                    ui.label(
                        "Sizing preview with the budget model's default antenna and noise profile."
                        + (" SFDR3 sizing also assumes the model's reference noise floor." if not mds else "")
                    ).classes("text-xs text-slate-600")
                    for interval in requirement.scope_intervals_hz or active_svc.required_intervals_hz:
                        try:
                            b_spec = RequirementSpec(
                                name=requirement.label, f_min_hz=interval.f_min_hz, f_max_hz=interval.f_max_hz,
                                rtbw_hz=active_svc.rtbw_hz, rbw_hz=active_svc.rbw_hz,
                                ref_snr_db=active_svc.ref_snr_db,
                                **({"target_mds_dbm": requirement.limit} if mds else {"sfdr3_db": requirement.limit}),
                            )
                            b_res = compute_budget(b_spec)
                            bb = next(iter(b_res.bands.values()))
                            values = bb.max_nf_db if mds else bb.min_iip3_dbm
                            result = "Infeasible"
                            if np.all(np.isfinite(values)):
                                result = f"Max NF {float(np.min(values)):.2f} dB" if mds else f"Min IIP3 {float(np.max(values)):.2f} dBm"
                            ui.label(
                                f"{interval.f_min_hz / 1e6:g}–{interval.f_max_hz / 1e6:g} MHz · {result}"
                            ).classes("text-xs text-slate-800")
                            for warning in b_res.warnings:
                                ui.label(warning.message).classes("text-xs text-amber-800")
                        except ValueError as exc:
                            ui.label(f"Budget preview unavailable: {exc}").classes("text-xs text-amber-800")

        # 2. Installed Inventory, Shared Resources, Planes & Chassis Owner Ledger
        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1 flex-wrap gap-2"):
                ui.label("Installed Receivers, Shared Resources, Physical Planes & Chassis Membership").classes(
                    "text-sm font-bold text-slate-800"
                )
                with ui.row().classes("gap-1.5 flex-wrap"):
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
                                    req_p = active_svc.required_plane_id if active_svc else (plane_ids[0] if plane_ids else None)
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

                    def _open_add_instance() -> None:
                        if not def_ids:
                            ui.notify("Add or import a Receiver Definition first.", type="warning")
                            return
                        ibox = {
                            "iid": f"inst_{len(suite.instances) + 1}",
                            "did": def_ids[0],
                            "lbl": f"Instance {len(suite.instances) + 1}",
                            "nat_plane": plane_ids[0] if plane_ids else "p_ant",
                            "chassis": "included",
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label("Commission Receiver Instance").classes("text-sm font-bold mb-2")
                            err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                            ui.input("Instance ID", value=ibox["iid"], on_change=lambda e: ibox.__setitem__("iid", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Label", value=ibox["lbl"], on_change=lambda e: ibox.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select(options=def_ids, value=ibox["did"], label="Receiver Definition", on_change=lambda e: ibox.__setitem__("did", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Native Plane ID", value=ibox["nat_plane"], on_change=lambda e: ibox.__setitem__("nat_plane", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select(options=["included", "excluded", "unresolved"], value=ibox["chassis"], label="Chassis Membership", on_change=lambda e: ibox.__setitem__("chassis", str(e.value))).props("outlined dense").classes("w-full mb-2")

                            def _commit_inst() -> None:
                                try:
                                    iid = ibox["iid"].strip()
                                    np_id = ibox["nat_plane"].strip() or "p_ant"
                                    if not iid:
                                        raise ValueError("Instance ID is required.")
                                    if any(i.instance_id == iid for i in suite.instances):
                                        raise ValueError(f"Instance ID '{iid}' already exists.")
                                    new_inst = ReceiverInstance(
                                        instance_id=iid,
                                        definition_id=ibox["did"],
                                        label=ibox["lbl"].strip() or iid,
                                        native_plane_id=np_id,
                                        chassis_membership=ibox["chassis"],  # type: ignore[arg-type]
                                    )
                                    def _upd(s: Any) -> Any:
                                        planes = list(s.brief.physical_planes)
                                        brief = s.brief
                                        if not any(p.plane_id == np_id for p in planes):
                                            from corede.engine import PhysicalRFPlane

                                            planes.append(PhysicalRFPlane(plane_id=np_id, label=f"{iid} Native Plane"))
                                            brief = s.brief.model_copy(update={"physical_planes": planes})
                                        return s.model_copy(update={"brief": brief, "instances": [*s.instances, new_inst]})

                                    _mutate(s_slot.slot_id, _upd)
                                    dlg.close()
                                except Exception as exc:
                                    err_lbl.set_text(str(exc))
                                    err_lbl.classes(remove="hidden")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Add Instance", on_click=_commit_inst).props("unelevated color=primary dense")
                        dlg.open()

                    def _open_add_resource() -> None:
                        rbox = {
                            "rid": f"res_{len(suite.resources) + 1}",
                            "lbl": "Shared Resource",
                            "kind": "switch_matrix",
                            "chassis": "included",
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label("Add Shared Hardware Resource").classes("text-sm font-bold mb-2")
                            err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                            ui.input("Resource ID", value=rbox["rid"], on_change=lambda e: rbox.__setitem__("rid", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Label", value=rbox["lbl"], on_change=lambda e: rbox.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Kind (e.g. switch_matrix, lo_dist, clk_dist, power_supply)", value=rbox["kind"], on_change=lambda e: rbox.__setitem__("kind", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select(options=["included", "excluded", "unresolved"], value=rbox["chassis"], label="Chassis Membership", on_change=lambda e: rbox.__setitem__("chassis", str(e.value))).props("outlined dense").classes("w-full mb-2")

                            def _commit_res() -> None:
                                try:
                                    rid = rbox["rid"].strip()
                                    if not rid:
                                        raise ValueError("Resource ID is required.")
                                    if any(r.resource_id == rid for r in suite.resources):
                                        raise ValueError(f"Resource ID '{rid}' already exists.")
                                    new_r = SharedResource(
                                        resource_id=rid,
                                        label=rbox["lbl"].strip() or rid,
                                        kind=rbox["kind"].strip() or "auxiliary",
                                        chassis_membership=rbox["chassis"],  # type: ignore[arg-type]
                                    )
                                    _mutate(s_slot.slot_id, lambda s: s.model_copy(update={"resources": [*s.resources, new_r]}))
                                    dlg.close()
                                except Exception as exc:
                                    err_lbl.set_text(str(exc))
                                    err_lbl.classes(remove="hidden")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Add Resource", on_click=_commit_res).props("unelevated color=primary dense")
                        dlg.open()

                    def _open_iface_dialog(existing: SystemInterface | None = None) -> None:
                        if not inst_ids and existing is None:
                            ui.notify("Add a Receiver Instance first.", type="warning")
                            return
                        def_inst = existing.target_instance_id if existing else (inst_ids[0] if inst_ids else None)
                        def_nat = next((i.native_plane_id for i in suite.instances if i.instance_id == def_inst), plane_ids[0] if plane_ids else "p_ant")
                        def_req = active_svc.required_plane_id if active_svc else (plane_ids[0] if plane_ids else "p_ant")
                        def_mapped_to = existing.direct_plane_correspondence.get(def_nat, "") if existing and def_nat else ""
                        fbox: dict[str, Any] = {
                            "ifid": existing.interface_id if existing else f"if_{len(suite.interfaces) + 1}",
                            "lbl": existing.label if existing else f"Interface {len(suite.interfaces) + 1}",
                            "role": existing.role if existing else "rf_input",
                            "src_ep": existing.source_endpoint or "" if existing else "",
                            "target_iid": def_inst or "",
                            "driver_rid": existing.driver_resource_id or "" if existing else "",
                            "exposed": list(existing.exposed_plane_ids) if existing else ([def_req] if def_req else []),
                            "map_to_plane": def_mapped_to,
                            "stage": existing.internal_attachment.stage_id if existing and existing.internal_attachment else "",
                            "port": existing.internal_attachment.port if existing and existing.internal_attachment else "in",
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4"):
                            ui.label("Add System Interface" if existing is None else f"Edit Interface: {existing.interface_id}").classes("text-sm font-bold mb-2")
                            err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                            ui.input("Interface ID", value=fbox["ifid"], on_change=lambda e: fbox.__setitem__("ifid", str(e.value or ""))).props("outlined dense" + (" readonly" if existing else "")).classes("w-full mb-1.5")
                            ui.input("Label", value=fbox["lbl"], on_change=lambda e: fbox.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            with ui.row().classes("w-full gap-2 mb-1.5"):
                                ui.select(options=["rf_input", "rf_feed", "internal_tap", "lo_dist", "clk_dist", "aux"], value=fbox["role"], label="Role", on_change=lambda e: fbox.__setitem__("role", str(e.value))).props("outlined dense").classes("flex-1")
                                if inst_ids:
                                    ui.select(options=inst_ids, value=fbox["target_iid"] if fbox["target_iid"] in inst_ids else inst_ids[0], label="Target Instance", on_change=lambda e: (
                                        fbox.update(target_iid=str(e.value), stage="", port="in"), _attachment_fields.refresh()
                                    )).props("outlined dense").classes("flex-1")
                            ui.input("Source Endpoint (optional)", value=fbox["src_ep"], on_change=lambda e: fbox.__setitem__("src_ep", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            if res_ids:
                                ui.select(options={"": "(none)", **{r: r for r in res_ids}}, value=fbox["driver_rid"], label="Driver Resource", on_change=lambda e: fbox.__setitem__("driver_rid", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            if plane_ids:
                                ui.select(options=plane_ids, value=fbox["exposed"], multiple=True, label="Exposed Planes", on_change=lambda e: fbox.__setitem__("exposed", list(e.value or []))).props("outlined dense").classes("w-full mb-1.5")
                                ui.select(options={"": "(Unmapped — no direct correspondence)", **{p: f"Maps instance native -> {p}" for p in plane_ids}}, value=fbox["map_to_plane"], label="Direct Plane Correspondence", on_change=lambda e: fbox.__setitem__("map_to_plane", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")

                            @ui.refreshable
                            def _attachment_fields() -> None:
                                inst = next((item for item in suite.instances if item.instance_id == fbox["target_iid"]), None)
                                definition = next((item for item in suite.designs if inst and item.definition_id == inst.definition_id), None)
                                if definition is None:
                                    return
                                chain = definition.design.chain
                                nodes = {stage.id: stage for stage in chain.stages}
                                if chain.antenna:
                                    nodes[chain.antenna.id] = chain.antenna
                                if chain.adc:
                                    nodes[chain.adc.id] = chain.adc
                                with ui.row().classes("w-full gap-2 flex-wrap"):
                                    ui.select(
                                        {"": "No internal attachment", **{sid: f"{stage.name or sid} ({sid})" for sid, stage in nodes.items()}},
                                        value=fbox["stage"], label="Attachment Stage",
                                        on_change=lambda e: (fbox.update(stage=e.value, port=("out" if chain.antenna and e.value == chain.antenna.id else "in")), _attachment_fields.refresh()),
                                    ).props("outlined dense").classes("min-w-44 flex-1")
                                    stage = nodes.get(fbox["stage"])
                                    if stage is not None:
                                        ports = {"in": "Input", "out": "Output"}
                                        if isinstance(stage, Mixer):
                                            ports["lo"] = "Local oscillator"
                                        if chain.antenna and stage.id == chain.antenna.id:
                                            ports = {"out": "Output"}
                                        if chain.adc and stage.id == chain.adc.id:
                                            ports = {"in": "Analog input", "clk": "Clock"}
                                        if fbox["port"] not in ports:
                                            ports[fbox["port"]] = fbox["port"]
                                        ui.select(
                                            ports, value=fbox["port"], label="Stage Port",
                                            on_change=lambda e: fbox.__setitem__("port", e.value),
                                        ).props("outlined dense").classes("min-w-28 flex-1")

                            _attachment_fields()

                            def _commit_if() -> None:
                                try:
                                    ifid = fbox["ifid"].strip()
                                    if not ifid:
                                        raise ValueError("Interface ID is required.")
                                    if existing is None and any(x.interface_id == ifid for x in suite.interfaces):
                                        raise ValueError(f"Interface ID '{ifid}' already exists.")
                                    tiid = str(fbox["target_iid"]).strip() or None
                                    inst_obj = next((i for i in suite.instances if i.instance_id == tiid), None)
                                    corr = dict(existing.direct_plane_correspondence) if existing else {}
                                    if inst_obj is not None:
                                        if fbox["map_to_plane"]:
                                            corr[inst_obj.native_plane_id] = str(fbox["map_to_plane"])
                                        else:
                                            corr.pop(inst_obj.native_plane_id, None)
                                    attachment = None
                                    if fbox["stage"] and tiid:
                                        attachment = InternalAttachment(instance_id=tiid, stage_id=fbox["stage"], port=fbox["port"])
                                    unresolved = existing.unresolved_attachment if existing and attachment is None else None
                                    if unresolved is not None and unresolved.instance_id != tiid:
                                        raise ValueError("Select a stage and port before moving a broken attachment to another instance.")
                                    if fbox["role"] == "internal_tap" and attachment is None and unresolved is None:
                                        raise ValueError("Select an attachment stage and port for the internal tap.")
                                    new_if = SystemInterface(
                                        interface_id=ifid,
                                        label=fbox["lbl"].strip() or ifid,
                                        role=fbox["role"],  # type: ignore[arg-type]
                                        source_endpoint=fbox["src_ep"].strip() or None,
                                        target_instance_id=tiid,
                                        driver_resource_id=str(fbox["driver_rid"]).strip() or None,
                                        exposed_plane_ids=list(fbox["exposed"]),
                                        direct_plane_correspondence=corr,
                                        internal_attachment=attachment,
                                        unresolved_attachment=unresolved,
                                    )
                                    _mutate(
                                        s_slot.slot_id,
                                        lambda s: SystemSuite.model_validate(s.model_copy(
                                            update={
                                                "interfaces": [new_if if x.interface_id == ifid else x for x in s.interfaces]
                                                if existing else [*s.interfaces, new_if]
                                            }
                                        )),
                                    )
                                    dlg.close()
                                except Exception as exc:
                                    err_lbl.set_text(str(exc))
                                    err_lbl.classes(remove="hidden")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Save Interface", on_click=_commit_if).props("unelevated color=primary dense")
                        dlg.open()

                    if ctx.workspace_io is not None:
                        ui.button("Import Receiver", icon="upload_file", on_click=_open_import_member).props("outline dense size=sm no-caps color=primary")
                    ui.button("New Receiver", icon="add", on_click=lambda: open_new_receiver_in_suite_dialog(ctx, s_slot.slot_id)).props("unelevated dense size=sm no-caps color=primary")
                    if def_ids:
                        ui.button("Add Instance", icon="developer_board", on_click=_open_add_instance).props("outline dense size=sm no-caps")
                    ui.button("Add Resource", icon="memory", on_click=_open_add_resource).props("outline dense size=sm no-caps")
                    if inst_ids:
                        ui.button("Add Interface", icon="cable", on_click=lambda: _open_iface_dialog(None)).props("outline dense size=sm no-caps")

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
                                def _clone(options: list[ReceiverInstance] = insts) -> None:
                                    with ui.dialog() as dialog, ui.card().classes("w-full max-w-sm p-4"):
                                        ui.label("Give one assembly an independent definition").classes("text-sm font-bold")
                                        ui.label("The other installed assemblies keep the original definition. Evidence on the reassigned assembly may need revalidation.").classes("text-xs")
                                        chosen = ui.select(
                                            {inst.instance_id: f"{inst.label} ({inst.instance_id})" for inst in options},
                                            label="Installed assembly",
                                        ).props("outlined dense").classes("w-full")

                                        def _apply_clone() -> None:
                                            if chosen.value is None:
                                                ui.notify("Select the assembly to reassign.", type="warning")
                                                return
                                            session.clone_definition_and_reassign_instance(s_slot.slot_id, chosen.value)
                                            dialog.close()
                                            ctx.on_schedule_suite_eval(s_slot.slot_id)

                                        with ui.row().classes("w-full justify-end"):
                                            ui.button("Cancel", on_click=dialog.close).props("flat dense")
                                            ui.button("Clone & reassign", on_click=_apply_clone).props("unelevated dense color=primary no-caps")
                                    dialog.open()

                                ui.button("Clone for an instance", on_click=_clone).props("flat dense size=sm no-caps")

            # Chassis Owner Ledger & Interface Plane Correspondence
            if suite.instances or suite.resources or suite.interfaces:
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
                for res in suite.resources:
                    with ui.row().classes("w-full items-center gap-2 border-b border-slate-100 py-1 flex-wrap"):
                        ui.label(f"Resource {res.resource_id} ({res.kind}: {res.label})").classes("text-xs w-72")
                        ui.select(
                            options=["included", "excluded", "unresolved"],
                            value=res.chassis_membership,
                            label="Chassis",
                            on_change=lambda e, rid=res.resource_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "resources": [
                                            x.model_copy(update={"chassis_membership": str(e.value)}) if x.resource_id == rid else x
                                            for x in s.resources
                                        ]
                                    }
                                ),
                            ),
                        ).props("outlined dense").classes("w-36")
                        ui.button(
                            icon="delete",
                            color="negative",
                            on_click=lambda rid=res.resource_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "resources": [x for x in s.resources if x.resource_id != rid],
                                        "interfaces": [
                                            x.model_copy(update={"driver_resource_id": None})
                                            if x.driver_resource_id == rid
                                            else x
                                            for x in s.interfaces
                                        ],
                                    }
                                ),
                            ),
                        ).props("flat dense round size=xs")
                for ifc in suite.interfaces:
                    inst_m = next((i for i in suite.instances if i.instance_id == ifc.target_instance_id), None)
                    req_p = active_svc.required_plane_id if active_svc else (plane_ids[0] if plane_ids else "")
                    nat_p = inst_m.native_plane_id if inst_m else ""
                    mapped = bool(nat_p and req_p and ifc.direct_plane_correspondence.get(nat_p) == req_p)
                    with ui.row().classes("w-full items-center gap-2 border-b border-slate-100 py-1 flex-wrap"):
                        target = ifc.target_instance_id or "unattached"
                        if ifc.internal_attachment:
                            target += f" · {ifc.internal_attachment.stage_id}:{ifc.internal_attachment.port}"
                        ui.label(f"{ifc.label} ({ifc.interface_id} · {ifc.role} → {target})").classes("text-xs min-w-64")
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
                        ui.button("Edit", on_click=lambda if_obj=ifc: _open_iface_dialog(if_obj)).props("flat dense size=sm no-caps")

        # 3. Configurations, Case Assignment, Routes & Joint Crossover Move (UX-02, BR-03)
        with ui.card().props("id=suite-routes").classes("w-full p-3 mb-2 scroll-mt-16"):
            def _open_config_dialog(existing_cfg: OperatingConfiguration | None = None) -> None:
                cbox: dict[str, Any] = {
                    "cid": existing_cfg.config_id if existing_cfg else f"cfg_{len(suite.configurations) + 1}",
                    "lbl": existing_cfg.label if existing_cfg else f"Configuration {len(suite.configurations) + 1}",
                    "inst_modes": dict(existing_cfg.instance_modes) if existing_cfg else {},
                    "res_modes": dict(existing_cfg.resource_modes) if existing_cfg else {},
                    "iface_avail": dict(existing_cfg.interface_availability) if existing_cfg else {},
                    "assign_to_active": existing_cfg is None and active_case_id is not None,
                }
                affected_cases = [ca.case_id for ca in suite.case_assignments if existing_cfg and ca.config_id == existing_cfg.config_id]
                with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
                    ui.label("New Operating Configuration" if existing_cfg is None else f"Edit Configuration: {existing_cfg.config_id}").classes("text-sm font-bold mb-1")
                    if affected_cases:
                        ui.label(f"Assigned to cases: {', '.join(affected_cases)}").classes("text-[11px] text-blue-800 mb-2")
                    err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                    with ui.row().classes("w-full gap-2 mb-2"):
                        ui.input("Config ID", value=cbox["cid"], on_change=lambda e: cbox.__setitem__("cid", str(e.value or ""))).props("outlined dense" + (" readonly" if existing_cfg else "")).classes("flex-1")
                        ui.input("Label", value=cbox["lbl"], on_change=lambda e: cbox.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.label("Declare electrical modes and fixed or selected RF legs. Unresolved inputs leave affected checks open.").classes("text-xs text-slate-600")
                    for key, objects, kind in (
                        ("inst_modes", [(i.instance_id, i.label) for i in suite.instances], "mode"),
                        ("res_modes", [(r.resource_id, r.label) for r in suite.resources], "mode"),
                        ("iface_avail", [(i.interface_id, i.label) for i in suite.interfaces], "availability"),
                    ):
                        for object_id, label in objects:
                            ui.select(
                                _AVAILABILITY if key == "iface_avail" else _MODE_OPTIONS,
                                value=cbox[key].get(object_id, "unresolved"), label=f"{label} ({object_id}) {kind}",
                                on_change=lambda e, k=key, oid=object_id: _set_mode(cbox[k], oid, e.value),
                            ).props("outlined dense").classes("w-full mb-1")
                    if existing_cfg is None and active_case_id:
                        ui.checkbox(f"Assign immediately to Case '{active_case_id}'", value=True, on_change=lambda e: cbox.__setitem__("assign_to_active", bool(e.value))).classes("text-xs mt-1")

                    def _commit_cfg() -> None:
                        try:
                            cid = cbox["cid"].strip()
                            if not cid:
                                raise ValueError("Config ID is required.")
                            if existing_cfg is None and any(c.config_id == cid for c in suite.configurations):
                                raise ValueError(f"Config ID '{cid}' already exists.")
                            new_cfg = OperatingConfiguration(
                                config_id=cid,
                                label=cbox["lbl"].strip() or cid,
                                instance_modes=cbox["inst_modes"],
                                resource_modes=cbox["res_modes"],
                                interface_availability=cbox["iface_avail"],
                            )
                            def _upd(s: Any) -> Any:
                                cfgs = [c for c in s.configurations if c.config_id != cid] + [new_cfg]
                                assigns = list(s.case_assignments)
                                if cbox["assign_to_active"] and active_case_id:
                                    assigns = [ca for ca in assigns if ca.case_id != active_case_id] + [
                                        CaseAssignment(case_id=active_case_id, config_id=cid)
                                    ]
                                return s.model_copy(update={"configurations": cfgs, "case_assignments": assigns})

                            _mutate(s_slot.slot_id, _upd)
                            dlg.close()
                        except Exception as exc:
                            err_lbl.set_text(str(exc))
                            err_lbl.classes(remove="hidden")

                    with ui.row().classes("w-full justify-end gap-2 mt-2"):
                        ui.button("Cancel", on_click=dlg.close).props("flat dense")
                        ui.button("Save Configuration", on_click=_commit_cfg).props("unelevated color=primary dense")
                dlg.open()

            def _open_alloc_dialog(existing_al: Allocation | None = None) -> None:
                if not svc_ids or not inst_ids or not suite.interfaces:
                    ui.notify("Require at least one Service, Instance, and Interface to author a route.", type="warning")
                    return
                def_svc = existing_al.service_id if existing_al else (active_svc_id or svc_ids[0])
                def_inst = existing_al.instance_id if existing_al else inst_ids[0]
                inst_ifaces = [x.interface_id for x in suite.interfaces if x.target_instance_id == def_inst] or [x.interface_id for x in suite.interfaces]
                def_if = existing_al.interface_id if existing_al else inst_ifaces[0]
                abox: dict[str, Any] = {
                    "aid": existing_al.allocation_id if existing_al else f"al_{len(suite.allocations) + 1}",
                    "svc_id": def_svc,
                    "iid": def_inst,
                    "ifid": def_if,
                    "intervals": (
                        [{"f_lo": iv.f_min_hz / 1e6, "f_hi": iv.f_max_hz / 1e6} for iv in existing_al.eligible_intervals_hz]
                        if existing_al
                        else [{"f_lo": 2000.0, "f_hi": 6000.0}]
                    ),
                    "role": existing_al.role if existing_al else "primary",
                    "priority": existing_al.priority if existing_al else 1,
                }
                with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
                    ui.label("Add Service Route / Allocation" if existing_al is None else f"Edit Allocation: {existing_al.allocation_id}").classes("text-sm font-bold mb-2")
                    err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                    with ui.row().classes("w-full gap-2 mb-1.5"):
                        ui.input("Allocation ID", value=abox["aid"], on_change=lambda e: abox.__setitem__("aid", str(e.value or ""))).props("outlined dense" + (" readonly" if existing_al else "")).classes("flex-1")
                        ui.select(options=svc_ids, value=abox["svc_id"], label="Service", on_change=lambda e: abox.__setitem__("svc_id", str(e.value))).props("outlined dense").classes("flex-1")
                    with ui.row().classes("w-full gap-2 mb-1.5"):
                        ui.select(options=inst_ids, value=abox["iid"], label="Instance", on_change=lambda e: (abox.__setitem__("iid", str(e.value)), _refresh_if_opts())).props("outlined dense").classes("flex-1")
                        if_sel = ui.select(options=inst_ifaces, value=abox["ifid"] if abox["ifid"] in inst_ifaces else inst_ifaces[0], label="Interface", on_change=lambda e: abox.__setitem__("ifid", str(e.value))).props("outlined dense").classes("flex-1")

                    def _refresh_if_opts() -> None:
                        opts = [x.interface_id for x in suite.interfaces if x.target_instance_id == abox["iid"]] or [x.interface_id for x in suite.interfaces]
                        if_sel.set_options(opts, value=opts[0] if opts else None)
                        if opts:
                            abox["ifid"] = opts[0]

                    with ui.row().classes("w-full items-center justify-between mt-1 mb-1"):
                        ui.label("Eligible Intervals (MHz)").classes("text-xs font-semibold text-slate-700")
                        ui.button(
                            "Add Interval",
                            icon="add",
                            on_click=lambda: (abox["intervals"].append({"f_lo": 2000.0, "f_hi": 3000.0}), _intervals_ui.refresh()),
                        ).props("flat dense size=sm no-caps color=primary")

                    @ui.refreshable
                    def _intervals_ui() -> None:
                        for iv_idx, iv_row in enumerate(abox["intervals"]):
                            with ui.row().classes("w-full gap-2 items-center mb-1"):
                                ui.number(
                                    f"f_min #{iv_idx + 1} (MHz)",
                                    value=iv_row["f_lo"],
                                    min=0.001,
                                    step=50.0,
                                    on_change=lambda e, r=iv_row: r.__setitem__("f_lo", e.value),
                                ).props("outlined dense").classes("flex-1")
                                ui.number(
                                    f"f_max #{iv_idx + 1} (MHz)",
                                    value=iv_row["f_hi"],
                                    min=0.001,
                                    step=50.0,
                                    on_change=lambda e, r=iv_row: r.__setitem__("f_hi", e.value),
                                ).props("outlined dense").classes("flex-1")
                                if len(abox["intervals"]) > 1:
                                    ui.button(
                                        icon="delete",
                                        color="negative",
                                        on_click=lambda k=iv_idx: (abox["intervals"].pop(k), _intervals_ui.refresh()),
                                    ).props("flat dense round size=xs")

                    _intervals_ui()

                    with ui.row().classes("w-full gap-2 mb-2 mt-1"):
                        ui.select(options=["primary", "diagnostic"], value=abox["role"], label="Role", on_change=lambda e: abox.__setitem__("role", str(e.value))).props("outlined dense").classes("flex-1")
                        ui.number("Priority (int)", value=abox["priority"], step=1, on_change=lambda e: abox.__setitem__("priority", e.value)).props("outlined dense").classes("flex-1")

                    prev_lbl = ui.label("").classes("text-[11px] text-slate-700 bg-slate-50 border border-slate-200 rounded p-2 w-full mb-2 hidden whitespace-pre-line")

                    def _build_candidate() -> Any:
                        aid = abox["aid"].strip()
                        if not aid:
                            raise ValueError("Allocation ID is required.")
                        if existing_al is None and any(a.allocation_id == aid for a in suite.allocations):
                            raise ValueError(f"Allocation ID '{aid}' already exists.")
                        parsed_ivs: list[FreqIntervalHz] = []
                        for iv_idx, iv_row in enumerate(abox["intervals"]):
                            iv_pair, err_iv = validate_freq_interval_mhz(
                                iv_row["f_lo"], iv_row["f_hi"], f"Route interval #{iv_idx + 1}"
                            )
                            if err_iv or iv_pair is None:
                                raise ValueError(err_iv or f"Invalid route interval #{iv_idx + 1}.")
                            parsed_ivs.append(FreqIntervalHz(f_min_hz=iv_pair[0] * 1e6, f_max_hz=iv_pair[1] * 1e6))
                        pri_v, err_pri = parse_required_int(abox["priority"], "Priority")
                        if err_pri or pri_v is None:
                            raise ValueError(err_pri or "Invalid priority.")
                        new_al = Allocation(
                            allocation_id=aid,
                            service_id=abox["svc_id"],
                            instance_id=abox["iid"],
                            interface_id=abox["ifid"],
                            eligible_intervals_hz=parsed_ivs,
                            role=abox["role"],  # type: ignore[arg-type]
                            priority=pri_v,
                        )
                        if existing_al is not None:
                            new_allocs = [new_al if a.allocation_id == aid else a for a in suite.allocations]
                        else:
                            new_allocs = [*suite.allocations, new_al]
                        return SystemSuite.model_validate(suite.model_copy(update={"allocations": new_allocs}))

                    def _preview_alloc() -> None:
                        err_lbl.classes(add="hidden")
                        try:
                            cand = _build_candidate()
                            pr = preview_routing_edit(suite, cand, service_ids=[abox["svc_id"]])
                            prev_lbl.set_text("\n".join(describe_route_preview(pr)))
                            prev_lbl.classes(remove="hidden")
                        except Exception as exc:
                            err_lbl.set_text(str(exc))
                            err_lbl.classes(remove="hidden")

                    def _commit_alloc() -> None:
                        err_lbl.classes(add="hidden")
                        try:
                            cand = _build_candidate()
                            pr = preview_routing_edit(suite, cand, service_ids=[abox["svc_id"]])
                            if not pr.valid:
                                raise ValueError("; ".join(iss.message for iss in pr.blocking_issues))
                            _mutate(s_slot.slot_id, lambda _s: cand)
                            dlg.close()
                        except Exception as exc:
                            err_lbl.set_text(str(exc))
                            err_lbl.classes(remove="hidden")

                    with ui.row().classes("w-full justify-between items-center mt-2"):
                        ui.button("Preview Routing", icon="preview", on_click=_preview_alloc).props("outline dense size=sm no-caps")
                        with ui.row().classes("gap-2"):
                            ui.button("Cancel", on_click=dlg.close).props("flat dense")
                            ui.button("Save Allocation", on_click=_commit_alloc).props("unelevated color=primary dense")
                dlg.open()

            with ui.row().classes("w-full items-center justify-between mb-2 flex-wrap gap-2"):
                ui.label("Configurations, Case Assignments, Routes & Crossover Seams").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("gap-1.5 flex-wrap"):
                    ui.button("New Config", icon="settings", on_click=lambda: _open_config_dialog(None)).props("outline dense size=sm no-caps")
                    ui.button("Add Route / Allocation", icon="add_road", on_click=lambda: _open_alloc_dialog(None)).props("outline dense size=sm no-caps color=primary")
                    if active_svc is not None and len([a for a in suite.allocations if a.service_id == active_svc.service_id]) >= 2:
                        def _open_crossover_dialog() -> None:
                            svc_allocs = [a for a in suite.allocations if a.service_id == active_svc.service_id]
                            box: dict[str, Any] = {
                                "from_id": svc_allocs[0].allocation_id,
                                "to_id": svc_allocs[1].allocation_id,
                                "seam_mhz": svc_allocs[0].eligible_intervals_hz[-1].f_max_hz / 1e6,
                                "from_pri": svc_allocs[0].priority,
                                "to_pri": svc_allocs[1].priority,
                            }
                            with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                                ui.label("Move Crossover Seam (Joint Edit)").classes("text-sm font-bold mb-2")
                                err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                                ui.select(options={a.allocation_id: f"{a.allocation_id} ({a.instance_id})" for a in svc_allocs}, value=box["from_id"], label="From Allocation", on_change=lambda e: box.__setitem__("from_id", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                                ui.select(options={a.allocation_id: f"{a.allocation_id} ({a.instance_id})" for a in svc_allocs}, value=box["to_id"], label="To Allocation", on_change=lambda e: box.__setitem__("to_id", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                                ui.number("New Seam Frequency (MHz)", value=box["seam_mhz"], min=0.001, step=50.0, on_change=lambda e: box.__setitem__("seam_mhz", e.value)).props("outlined dense").classes("w-full mb-1.5")
                                with ui.row().classes("w-full gap-2 mb-2"):
                                    ui.number("From Priority", value=box["from_pri"], step=1, on_change=lambda e: box.__setitem__("from_pri", e.value)).props("outlined dense").classes("flex-1")
                                    ui.number("To Priority", value=box["to_pri"], step=1, on_change=lambda e: box.__setitem__("to_pri", e.value)).props("outlined dense").classes("flex-1")

                                def _apply_move() -> None:
                                    err_lbl.classes(add="hidden")
                                    try:
                                        seam_v, err_s = parse_required_float(box["seam_mhz"], "Seam Frequency (MHz)", gt=0.0)
                                        fp_v, err_fp = parse_required_int(box["from_pri"], "From Priority")
                                        tp_v, err_tp = parse_required_int(box["to_pri"], "To Priority")
                                        if err_s or err_fp or err_tp or seam_v is None or fp_v is None or tp_v is None:
                                            raise ValueError(err_s or err_fp or err_tp or "Invalid numeric input.")
                                        session.apply_joint_crossover_move(
                                            s_slot.slot_id,
                                            service_id=active_svc.service_id,
                                            from_allocation_id=box["from_id"],
                                            to_allocation_id=box["to_id"],
                                            new_seam_freq_hz=seam_v * 1e6,
                                            new_from_priority=fp_v,
                                            new_to_priority=tp_v,
                                        )
                                        dlg.close()
                                        ctx.on_schedule_suite_eval(s_slot.slot_id)
                                        ui.notify("Moved crossover seam and updated handoff.", type="positive")
                                    except Exception as exc:
                                        err_lbl.set_text(f"Rejected crossover move: {exc}")
                                        err_lbl.classes(remove="hidden")

                                with ui.row().classes("w-full justify-end gap-2"):
                                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                    ui.button("Apply Move", on_click=_apply_move).props("unelevated color=primary dense")
                            dlg.open()

                        ui.button("Move Crossover (Joint Edit)", icon="alt_route", on_click=_open_crossover_dialog).props("unelevated color=indigo dense size=sm no-caps")

            # Active Case Configuration Assignment & Modes (never fall back to configurations[0]!)
            if active_case_id:
                ca = next((c for c in suite.case_assignments if c.case_id == active_case_id), None)
                assigned_cid = ca.config_id if ca else None
                cfg = next((c for c in suite.configurations if assigned_cid and c.config_id == assigned_cid), None)
                cfg_opts: dict[str, str] = {"__unassigned__": "Unassigned"}
                for c in suite.configurations:
                    cfg_opts[c.config_id] = f"{c.config_id}: {c.label}"

                def _assign_case_cfg(val: str) -> None:
                    new_cid = None if val == "__unassigned__" else val
                    _mutate(
                        s_slot.slot_id,
                        lambda s: s.model_copy(
                            update={
                                "case_assignments": [
                                    x for x in s.case_assignments if x.case_id != active_case_id
                                ] + ([CaseAssignment(case_id=active_case_id, config_id=new_cid)] if new_cid else [])
                            }
                        ),
                    )

                with ui.row().classes("w-full items-center gap-2 flex-wrap mb-2"):
                    ui.select(
                        options=cfg_opts,
                        value=(cfg.config_id if cfg is not None else "__unassigned__"),
                        label=f"Assigned Config for '{active_case_id}'",
                        on_change=lambda e: _assign_case_cfg(str(e.value)),
                    ).props("outlined dense").classes("w-64")
                    if cfg is None:
                        ui.badge("Unassigned", color="warning").props("dense")
                        ui.label(
                            f"Case '{active_case_id}' has no assigned configuration — select or create one."
                        ).classes("text-xs text-amber-900 font-medium")
                    else:
                        shared_cases = [x.case_id for x in suite.case_assignments if x.config_id == cfg.config_id]
                        ui.button("Edit Config", icon="edit", on_click=lambda c_obj=cfg: _open_config_dialog(c_obj)).props("flat dense size=sm no-caps")
                        ui.label(f"(used by: {', '.join(shared_cases)})").classes("text-[11px] text-slate-500")

                if cfg is not None:
                    def _declare(key: str, object_id: str, value: str) -> None:
                        def _apply(s: SystemSuite) -> SystemSuite:
                            current = next(config for config in s.configurations if config.config_id == cfg.config_id)
                            modes = dict(getattr(current, key))
                            _set_mode(modes, object_id, value)
                            updated = current.model_copy(update={key: modes})
                            return s.model_copy(update={
                                "configurations": [updated if c.config_id == cfg.config_id else c for c in s.configurations],
                            })
                        _mutate(s_slot.slot_id, _apply)

                    with ui.row().classes("w-full items-center gap-2 flex-wrap mb-2"):
                        for key, objects, kind in (
                            ("instance_modes", [(i.instance_id, i.label) for i in suite.instances], "mode"),
                            ("resource_modes", [(r.resource_id, r.label) for r in suite.resources], "mode"),
                            ("interface_availability", [(i.interface_id, i.label) for i in suite.interfaces], "availability"),
                        ):
                            for object_id, label in objects:
                                ui.select(
                                    _AVAILABILITY if key == "interface_availability" else _MODE_OPTIONS,
                                    value=getattr(cfg, key).get(object_id, "unresolved"),
                                    label=f"{label} ({object_id}) {kind}",
                                    on_change=lambda e, k=key, oid=object_id: _declare(k, oid, e.value),
                                ).props("outlined dense").classes("min-w-44 flex-1")

            # Allocation Table with Edit / Delete
            for al in suite.allocations:
                ivs_s = ", ".join(f"{iv.f_min_hz/1e6:g}–{iv.f_max_hz/1e6:g} MHz" for iv in al.eligible_intervals_hz)
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-0.5"):
                    ui.label(
                        f"Allocation {al.allocation_id}: {al.service_id} -> {al.instance_id}/{al.interface_id} | {ivs_s} | {al.role} | priority={al.priority}"
                    ).classes("text-xs text-slate-700")
                    with ui.row().classes("gap-1"):
                        ui.button("Edit", on_click=lambda a_obj=al: _open_alloc_dialog(a_obj)).props("flat dense size=sm no-caps")
                        ui.button(
                            icon="delete",
                            color="negative",
                            on_click=lambda aid=al.allocation_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "allocations": [x for x in s.allocations if x.allocation_id != aid],
                                        "handoffs": [
                                            h for h in s.handoffs if h.from_allocation_id != aid and h.to_allocation_id != aid
                                        ],
                                    }
                                ),
                            ),
                        ).props("flat dense round size=xs")

        # 4. 3-Layer Coverage View & Accessible Interval Table (UX-11)
        with ui.card().classes("w-full p-3"):
            ui.label("System Architecture · All Cases / Coverage · Selected Service").classes("text-sm font-bold text-slate-800 mb-1")
            if rec is not None:
                ui.html(render_suite_svg(rec), sanitize=False).classes("w-full overflow-x-auto mb-2")
                if active_svc_id and active_svc_id in rec.routing_by_service:
                    fig_cov = plot_suite_coverage_layers(rec, active_svc_id)
                    cov_plot_ref["plot"] = ui.plotly(fig_cov).classes("w-full h-80 mb-2")
                    rt_s = rec.routing_by_service[active_svc_id]
                    alloc_by_id = {allocation.allocation_id: allocation for allocation in suite.allocations}
                    governing_seams = {
                        row.parent_requirement_id for row in rec.governing_rows
                        if row.method == "static_handoff"
                    }
                    with ui.column().classes("w-full gap-0"):
                        for span in rt_s.selected_spans:
                            with ui.row().classes("w-full items-center gap-2 flex-wrap border-b py-1"):
                                ui.label(f"Selected · {route_span_label(span)} · {span['instance_id']} / {span['interface_id']}").classes("text-xs")
                                for allocation_id in span.get("allocation_ids", ()):
                                    if allocation := alloc_by_id.get(allocation_id):
                                        ui.button(
                                            f"Edit {allocation_id}", icon="edit",
                                            on_click=lambda item=allocation: _open_alloc_dialog(item),
                                        ).props("flat dense size=sm no-caps")
                        for label, spans in (("Uncovered", rt_s.uncovered_spans), ("Unresolved", rt_s.unresolved_spans)):
                            for span in spans:
                                ui.label(
                                    f"{label} · {route_span_label(span)} · {span.get('reason') or label.lower()}"
                                ).classes("text-xs text-amber-900 py-1")
                        for seam in rt_s.seams:
                            ui.label(
                                f"Physical seam · {frequency_mhz(seam['seam_freq_hz'])} MHz · "
                                f"{seam['from_instance_id']}/{seam['from_interface_id']} → "
                                f"{seam['to_instance_id']}/{seam['to_interface_id']}"
                            ).classes("text-xs font-semibold mt-2")
                            matches = [
                                summary for summary in rec.seam_summaries
                                if summary.service_id == active_svc_id and summary.seam_freq_hz == seam["seam_freq_hz"]
                            ]
                            for summary in matches:
                                role = "Governing" if summary.requirement_id in governing_seams else "Supporting"
                                ui.label(f"{role} · {summary.requirement_id} · {summary.status.value} · {summary.reason}").classes("text-xs")
                            if not any(summary.requirement_id in governing_seams for summary in matches):
                                ui.label("No governing seam verification is recorded at this crossover.").classes("text-xs text-amber-900")
                                ui.button(
                                    "Add continuity requirement in Brief",
                                    on_click=lambda: ctx.on_focus_suite_object("brief", {"service_id": active_svc_id}),
                                ).props("flat dense size=sm no-caps")
                else:
                    cov_plot_ref["plot"] = ui.plotly(plot_empty_state("Coverage Layers", "Select a service to view coverage.")).classes("w-full h-64")

    _panel()
    return _panel.refresh
