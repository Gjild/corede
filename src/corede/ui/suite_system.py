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
    StaticHandoffRequirement,
    SystemInterface,
    SystemSuite,
    compute_budget,
    preview_routing_edit,
)
from corede.engine.suite_routing import classify_route_eligibility, resolve_service_routing
from corede.render import (
    plot_empty_state,
    plot_suite_coverage_layers,
    render_suite_svg,
)
from corede.render.suite_presentation import route_reason_label, suite_status_label
from corede.ui.form_parsing import (
    parse_required_float,
    parse_required_int,
    validate_freq_interval_mhz,
)
from corede.ui.stage_editor import open_new_receiver_in_suite_dialog
from corede.ui.suite_evidence import build_suite_evidence_panel
from corede.ui.suite_route_ui import crossover_control_anchor, describe_route_preview, frequency_mhz, route_control_anchor, route_span_label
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
    rendered: dict[str, Any] = {
        "context": None,
        "suite": None,
        "refresh_coverage": None,
        "pending": False,
        "subtab": "routing",
        "sys_tabs": None,
    }

    def _select_system_subtab(name: str) -> None:
        if name not in ("routing", "planes", "evidence"):
            return
        rendered["subtab"] = name
        tabs_el = rendered.get("sys_tabs")
        if tabs_el is not None and tabs_el.value != name:
            tabs_el.set_value(name)

    ctx.on_select_suite_system_subtab = _select_system_subtab

    def _mutate(slot_id: str, updater: Callable[[Any], Any]) -> None:
        session.update_suite(slot_id, updater)
        ctx.on_schedule_suite_eval(slot_id)
        refresh_system()

    @ui.refreshable
    def _panel() -> None:
        rendered["pending"] = False
        s_slot = session.active_suite_slot
        if s_slot is None:
            rendered.update(context=None, suite=None, refresh_coverage=None)
            ui.label("No SystemSuite open.").classes("text-sm text-slate-500 p-4")
            return
        suite = s_slot.suite
        rendered.update(context=(s_slot.slot_id, s_slot.active_case_id, s_slot.active_service_id), suite=suite)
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
        active_case_obj = next((c for c in suite.brief.cases if c.case_id == active_case_id), None)
        active_case_label = active_case_obj.label if active_case_obj is not None else (active_case_id or "Case")
        plane_labels_by_id = {p.plane_id: p.label for p in suite.brief.physical_planes}
        services_by_id = {service.service_id: service for service in suite.brief.services}
        instance_labels = {i.instance_id: i.label for i in suite.instances}
        interface_labels = {i.interface_id: i.label for i in suite.interfaces}
        resources_by_id = {resource.resource_id: resource for resource in suite.resources}
        configuration = next((
            config for config in suite.configurations
            if any(a.case_id == active_case_id and a.config_id == config.config_id for a in suite.case_assignments)
        ), None)

        def _render_budget_expansion() -> None:
            # Top-Down System Budget Card (combined MDS + SFDR3 targets per interval for parity with Member Workbench)
            if active_svc is None:
                return
            with ui.expansion("Top-Down Service Budget & Starter Feasibility", icon="calculate", value=False).classes("w-full bg-white border border-slate-200 rounded mb-2"):
                with ui.column().classes("w-full gap-1 px-2 pb-2"):
                    service_targets = [
                        requirement for requirement in suite.brief.requirements
                        if isinstance(requirement, SampledTargetRequirement)
                        and requirement.service_id == active_svc.service_id and requirement.role == "governing"
                    ]
                    if not service_targets:
                        ui.label("Add a governing MDS or SFDR3 requirement to derive a budget for this service.").classes("text-xs text-slate-600")
                    elif active_svc.rbw_hz is None or active_svc.rtbw_hz is None or active_svc.ref_snr_db is None:
                        ui.label("Set service RBW, RTBW and reference SNR to derive the budget.").classes("text-xs text-amber-800")
                    else:
                        interval_map: dict[tuple[float, float], dict[str, Any]] = {}
                        for requirement in service_targets:
                            for interval in requirement.scope_intervals_hz or active_svc.required_intervals_hz:
                                key = (float(interval.f_min_hz), float(interval.f_max_hz))
                                entry = interval_map.setdefault(
                                    key, {"mds_limits": [], "sfdr3_limits": [], "labels": []}
                                )
                                entry["labels"].append(
                                    f"{requirement.label} ({requirement.limit:g} {'dBm max' if requirement.metric == 'MDS' else 'dB min'})"
                                )
                                if requirement.metric == "MDS":
                                    entry["mds_limits"].append(float(requirement.limit))
                                else:
                                    entry["sfdr3_limits"].append(float(requirement.limit))
                        ui.label(
                            "Combined top-down sizing using active service RBW/RTBW/SNR and governing MDS + SFDR3 limits "
                            "(consistent with Member Workbench budget)."
                        ).classes("text-xs text-slate-600")
                        for (f_lo_hz, f_hi_hz), entry in interval_map.items():
                            spec_kw: dict[str, Any] = {}
                            if entry["mds_limits"]:
                                spec_kw["target_mds_dbm"] = min(entry["mds_limits"])
                            if entry["sfdr3_limits"]:
                                spec_kw["sfdr3_db"] = max(entry["sfdr3_limits"])
                            ui.label(" · ".join(entry["labels"])).classes("text-xs font-semibold text-slate-800")
                            try:
                                b_spec = RequirementSpec(
                                    name=active_svc.label,
                                    f_min_hz=f_lo_hz,
                                    f_max_hz=f_hi_hz,
                                    rtbw_hz=active_svc.rtbw_hz,
                                    rbw_hz=active_svc.rbw_hz,
                                    ref_snr_db=active_svc.ref_snr_db,
                                    **spec_kw,
                                )
                                b_res = compute_budget(b_spec)
                                bb = next(iter(b_res.bands.values()))
                                parts_txt: list[str] = [f"{f_lo_hz / 1e6:g}–{f_hi_hz / 1e6:g} MHz"]
                                nf_ok = np.all(np.isfinite(bb.max_nf_db))
                                iip3_ok = np.all(np.isfinite(bb.min_iip3_dbm))
                                max_nf_val = float(np.min(bb.max_nf_db)) if nf_ok else None
                                min_iip3_val = float(np.max(bb.min_iip3_dbm)) if iip3_ok else None
                                if entry["mds_limits"]:
                                    parts_txt.append(f"Max NF {max_nf_val:.2f} dB" if max_nf_val is not None else "Max NF Infeasible")
                                if entry["sfdr3_limits"]:
                                    nf_basis = (
                                        f" (at Max NF {max_nf_val:.2f} dB)"
                                        if (entry["mds_limits"] and max_nf_val is not None)
                                        else (f" (at ref NF {max_nf_val:.2f} dB, no MDS target)" if max_nf_val is not None else "")
                                    )
                                    parts_txt.append(
                                        (f"Min IIP3 {min_iip3_val:.2f} dBm{nf_basis}" if min_iip3_val is not None else "Min IIP3 Infeasible")
                                    )
                                ui.label(" · ".join(parts_txt)).classes("text-xs text-slate-900")
                                for warning in b_res.warnings:
                                    ui.label(warning.message).classes("text-xs text-amber-800 whitespace-normal break-words")
                            except ValueError as exc:
                                ui.label(f"Budget preview unavailable: {exc}").classes("text-xs text-amber-800")

        # Sub-tab bar organizing System into Architecture & Routing, Planes & Interfaces, and Power & Evidence
        with ui.tabs(
            value=rendered["subtab"],
            on_change=lambda e: rendered.__setitem__("subtab", str(e.value)),
        ).props("dense inline-label align=left").classes(
            "w-full bg-slate-50 border border-slate-200 rounded mb-2"
        ) as sys_tabs:
            t_routing = ui.tab("routing", label="Architecture & Routing", icon="alt_route")
            t_planes = ui.tab("planes", label="Planes & Interfaces", icon="cable")
            t_evidence = ui.tab("evidence", label="Power & Evidence", icon="fact_check")
        rendered["sys_tabs"] = sys_tabs

        panels_ctx = ui.tab_panels(sys_tabs, value=rendered["subtab"], keep_alive=True).props("animated=false").classes("w-full p-0")
        panels_ctx.__enter__()

        # 2. Installed Inventory, Shared Resources, Planes & Chassis Owner Ledger (Planes & Interfaces sub-tab)
        planes_panel = ui.tab_panel(t_planes).classes("p-0")
        planes_panel.__enter__()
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
                            ui.label("Add Shared Hardware Resource (Ledger / Power Only)").classes("text-sm font-bold mb-1")
                            ui.label(
                                "Tracks chassis DC power ownership and topology mode/availability only (no cascaded RF/LO physics). "
                                "Model RF diplexer/switch loss inside each receiver chain; configure LO/Clock trees in Coherence & Array."
                            ).classes("text-[11px] text-slate-600 mb-2")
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
                        ui.label(def_obj.label).classes("text-xs font-bold text-slate-900").tooltip(f"Definition ID: {def_obj.definition_id}")
                        ui.label(f"Installed: {', '.join(i.label for i in insts) or 'none'}").classes("text-[11px] text-slate-600").tooltip(
                            f"Instance IDs: {', '.join(i.instance_id for i in insts) or 'none'}"
                        )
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
                ui.label("Chassis Owner Ledger & Interface Plane Mapping").props("data-suite-anchor=suite-plane-mapping tabindex=-1").classes("text-xs font-bold text-slate-700 mt-1")
                ui.label(
                    "Shared resources & interfaces here track chassis power ownership and physical RF plane equivalence (no cascaded RF/LO S-parameters). "
                    "Insert shared front-end switches/diplexers at the input of each receiver chain before checking Direct Plane Match; configure electrical LO/Clock trees in Coherence & Array."
                ).classes("text-[11px] text-slate-600 bg-slate-50 border border-slate-200 rounded px-2 py-1 mb-1.5")
                for inst in suite.instances:
                    with ui.row().classes("w-full items-center gap-2 border-b border-slate-100 py-1 flex-wrap"):
                        ui.label(inst.label).classes("text-xs font-semibold text-slate-800 w-72 truncate").tooltip(
                            f"Instance {inst.instance_id} (def={inst.definition_id}, native={inst.native_plane_id})"
                        )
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
                        ui.label(f"{res.label} · {res.kind}").classes("text-xs w-72 truncate").tooltip(f"Resource ID: {res.resource_id}")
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
                    with ui.row().classes("w-full items-center justify-between gap-2 border-b border-slate-100 py-1 flex-wrap"):
                        with ui.row().classes("items-center gap-2 flex-wrap flex-1 min-w-0"):
                            target = ", ".join(instance_labels[iid] for iid in sorted(ifc.connected_instances)) or "unattached"
                            if ifc.internal_attachment:
                                target += f" · {ifc.internal_attachment.stage_id}:{ifc.internal_attachment.port}"
                            ui.label(f"{ifc.label} ({ifc.role} → {target})").classes("text-xs min-w-52").tooltip(
                                f"Interface ID: {ifc.interface_id}"
                            )
                            rf_plane = ifc.role in ("rf_input", "rf_feed", "internal_tap")
                            if rf_plane:
                                ui.badge("DIRECT MATCH" if mapped else "UNMAPPED", color="positive" if mapped else "warning").props("dense")
                            driver = resources_by_id.get(ifc.driver_resource_id)
                            if driver is not None:
                                mode = configuration.resource_modes.get(driver.resource_id, "unresolved") if configuration else "unassigned"
                                ui.label(f"From {driver.label} · {mode}").classes("text-xs").tooltip(driver.resource_id)
                            if not rf_plane:
                                ui.label("Declared connection · see Coherence & Array for modeled distribution.").classes("text-xs text-slate-600")
                        with ui.row().classes("items-center gap-1.5 shrink-0 flex-nowrap"):
                            if rf_plane and nat_p and req_p:
                                req_p_lbl = plane_labels_by_id.get(req_p, req_p)
                                ui.checkbox(
                                    f"Direct match to {req_p_lbl}",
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
                                ).classes("text-xs").tooltip(f"Maps {nat_p} -> {req_p}").props.update({
                                    "data-suite-anchor": route_control_anchor("plane", ifc.interface_id),
                                    "aria-label": f"Confirm plane mapping for {ifc.label}",
                                })
                            ui.button("Edit", on_click=lambda if_obj=ifc: _open_iface_dialog(if_obj)).props(
                                "flat dense size=sm no-caps"
                            ).props.update({"aria-label": f"Edit interface {ifc.label}"})
        planes_panel.__exit__(None, None, None)

        # 3. Diagram-First System Architecture & Coverage + Configurations/Routes (Architecture & Routing sub-tab)
        routing_panel = ui.tab_panel(t_routing).classes("p-0")
        routing_panel.__enter__()
        route_actions: dict[str, Any] = {}

        @ui.refreshable
        def _coverage_panel() -> None:
            rec = s_slot.last_record
            with ui.card().classes("w-full p-3 mb-2"):
                ui.label("System Architecture · All Cases / Coverage · Selected Service").classes("text-sm font-bold text-slate-800 mb-1")
                if s_slot.is_evaluating:
                    message = "Evaluating changes. Coverage remains on the previous run." if rec else "Evaluating routes…"
                    ui.label(message).classes("text-xs text-amber-900")
                elif s_slot.result_stale and rec is not None:
                    ui.label("Coverage is from a previous run. Reevaluate to check the current routes.").classes("text-xs text-amber-900")
                if rec is not None:
                    ui.html(render_suite_svg(rec), sanitize=False).classes("w-full overflow-x-auto mb-2")
                    # Interactive Architecture Action Strip (direct click-through for unmapped planes, seams, and receivers)
                    if active_svc_id and active_svc_id in rec.routing_by_service:
                        rt_act = rec.routing_by_service[active_svc_id]
                        req_p_act = active_svc.required_plane_id if active_svc else None
                        req_p_lbl = plane_labels_by_id.get(req_p_act or "", req_p_act or "RF Reference Plane")
                        inst_by_id_act = {i.instance_id: i for i in suite.instances}
                        iface_by_id_act = {ifc.interface_id: ifc for ifc in suite.interfaces}
                        unmapped_insts: list[tuple[str, str]] = []
                        seen_unm: set[str] = set()
                        seen_defs: set[str] = set()
                        routed_defs: list[tuple[str, str]] = []
                        for sp in rt_act.selected_spans:
                            iid_sp = sp["instance_id"]
                            ifid_sp = sp["interface_id"]
                            inst_o = inst_by_id_act.get(iid_sp)
                            ifc_o = iface_by_id_act.get(ifid_sp)
                            if inst_o is not None:
                                if inst_o.definition_id not in seen_defs:
                                    seen_defs.add(inst_o.definition_id)
                                    routed_defs.append((inst_o.definition_id, inst_o.label))
                                mapped_sp = bool(
                                    req_p_act
                                    and ifc_o is not None
                                    and ifc_o.direct_plane_correspondence.get(inst_o.native_plane_id) == req_p_act
                                )
                                if not mapped_sp and iid_sp not in seen_unm:
                                    seen_unm.add(iid_sp)
                                    unmapped_insts.append((iid_sp, inst_o.label))
                        if unmapped_insts or rt_act.seams or routed_defs:
                            with ui.row().classes("w-full items-center gap-1.5 flex-wrap mb-2 px-2 py-1 bg-slate-50 border border-slate-200 rounded"):
                                ui.label("Quick Actions:").classes("text-[11px] font-semibold text-slate-600")
                                for _iid_u, ilbl_u in unmapped_insts:
                                    ui.button(
                                        f"Map {ilbl_u} → {req_p_lbl}",
                                        icon="cable",
                                        on_click=lambda: (
                                            _select_system_subtab("planes"),
                                            ctx.on_focus_suite_object("system", {"anchor": "suite-plane-mapping"}),
                                        ),
                                    ).props("unelevated dense size=xs no-caps color=amber-3 text-color=dark")
                                for sm_act in rt_act.seams:
                                    ui.button(
                                        f"Move {frequency_mhz(sm_act['seam_freq_hz'])} MHz Seam",
                                        icon="alt_route",
                                        on_click=lambda sm=sm_act: route_actions.get("open_crossover", lambda *_: None)(sm),
                                    ).props("outline dense size=xs no-caps color=indigo")
                                for did_r, dlbl_r in routed_defs:
                                    ui.button(
                                        f"Open {dlbl_r}",
                                        icon="open_in_new",
                                        on_click=lambda d_id=did_r: ctx.on_drill_into_suite_member(s_slot.slot_id, d_id),
                                    ).props("flat dense size=xs no-caps color=primary")
                        fig_cov = plot_suite_coverage_layers(rec, active_svc_id)
                        ui.plotly(fig_cov).classes("w-full h-72 mb-2")
                        rt_s = rec.routing_by_service[active_svc_id]
                        alloc_by_id = {allocation.allocation_id: allocation for allocation in suite.allocations}
                        governing_seams = {
                            row.parent_requirement_id for row in rec.governing_rows
                            if row.method == "static_handoff"
                        }

                        def _inspect_finding(row_id: str) -> None:
                            ctx.on_focus_suite_object("evaluate", {
                                "case_id": active_case_id, "service_id": active_svc_id,
                                "finding_id": row_id, "anchor": "suite-finding-inspector",
                            })

                        with ui.expansion("Routing intervals, spans & physical seam details", icon="list", value=False).classes("w-full border border-slate-200 rounded"):
                            with ui.column().classes("w-full gap-0 px-2 pb-2"):
                                ui.button(
                                    "Inspect allocation finding", icon="fact_check",
                                    on_click=lambda: _inspect_finding(f"builtin:{active_svc_id}:allocated_centers"),
                                ).props("flat dense size=sm no-caps")
                                for span in rt_s.selected_spans:
                                    with ui.row().classes("w-full items-center gap-2 flex-wrap border-b py-1"):
                                        ui.label(
                                            f"Selected · {route_span_label(span)} · "
                                            f"{instance_labels.get(span['instance_id'], span['instance_id'])}"
                                        ).classes("text-xs").tooltip(
                                            f"Interface: {interface_labels.get(span['interface_id'], span['interface_id'])}"
                                        )
                                        for allocation_id in span.get("allocation_ids", ()):
                                            if allocation := alloc_by_id.get(allocation_id):
                                                ui.button(
                                                    f"Edit {allocation_id}", icon="edit",
                                                    on_click=lambda item=allocation: route_actions.get("open_alloc", lambda *_: None)(item),
                                                ).props("flat dense size=sm no-caps")
                                for label, spans in (("Uncovered", rt_s.uncovered_spans), ("Unresolved", rt_s.unresolved_spans)):
                                    for span in spans:
                                        ui.label(
                                            f"{label} · {route_span_label(span)} · "
                                            f"{route_reason_label(span.get('reason'), {**instance_labels, **interface_labels}) or label.lower()}"
                                        ).classes("text-xs text-amber-900 py-1")
                                for seam in rt_s.seams:
                                    from_lbl = instance_labels.get(seam["from_instance_id"], seam["from_instance_id"])
                                    to_lbl = instance_labels.get(seam["to_instance_id"], seam["to_instance_id"])
                                    ui.label(
                                        f"Physical seam · {frequency_mhz(seam['seam_freq_hz'])} MHz · "
                                        f"{from_lbl} → {to_lbl}"
                                    ).classes("text-xs font-semibold mt-2")
                                    matches = [
                                        summary for summary in rec.seam_summaries
                                        if summary.service_id == active_svc_id and summary.seam_freq_hz == seam["seam_freq_hz"]
                                    ]
                                    for summary in matches:
                                        role = "Governing" if summary.requirement_id in governing_seams else "Supporting"
                                        ui.label(f"{role} · {suite_status_label(summary.status)} · {summary.reason}").tooltip(summary.requirement_id).classes("text-xs")
                                        ui.button(
                                            "Inspect handoff finding", icon="fact_check",
                                            on_click=lambda req_id=summary.requirement_id: _inspect_finding(req_id),
                                        ).props("flat dense size=sm no-caps")
                                    if not any(summary.requirement_id in governing_seams for summary in matches):
                                        ui.label("No governing seam verification is recorded at this crossover.").classes("text-xs text-amber-900")
                                        ui.button(
                                            "Add continuity requirement in Brief",
                                            on_click=lambda: ctx.on_focus_suite_object("brief", {"service_id": active_svc_id}),
                                        ).props("flat dense size=sm no-caps")
                    else:
                        ui.plotly(plot_empty_state("Coverage Layers", "Select a service to view coverage.")).classes("w-full h-64")

        _coverage_panel()
        rendered["refresh_coverage"] = _coverage_panel.refresh
        _render_budget_expansion()

        with ui.card().props("data-suite-anchor=suite-routes").classes("w-full p-3 mb-2 scroll-mt-16"):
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
                def _route_interfaces(instance_id: str) -> dict[str, str]:
                    return {
                        interface.interface_id: interface_labels[interface.interface_id] for interface in suite.interfaces
                        if interface.connected_instances == {instance_id}
                        and interface.role in ("rf_input", "rf_feed", "internal_tap")
                    }

                def _service_intervals(service_id: str) -> list[dict[str, float]]:
                    return [
                        {"f_lo": interval.f_min_hz / 1e6, "f_hi": interval.f_max_hz / 1e6}
                        for interval in services_by_id[service_id].required_intervals_hz
                    ]

                inst_ifaces = _route_interfaces(def_inst)
                def_if = existing_al.interface_id if existing_al else next(iter(inst_ifaces), None)
                if existing_al and def_if not in inst_ifaces:
                    inst_ifaces[def_if] = interface_labels[def_if]
                abox: dict[str, Any] = {
                    "aid": existing_al.allocation_id if existing_al else f"al_{len(suite.allocations) + 1}",
                    "svc_id": def_svc,
                    "iid": def_inst,
                    "ifid": def_if,
                    "intervals": (
                        [{"f_lo": iv.f_min_hz / 1e6, "f_hi": iv.f_max_hz / 1e6} for iv in existing_al.eligible_intervals_hz]
                        if existing_al
                        else _service_intervals(def_svc)
                    ),
                    "role": existing_al.role if existing_al else "primary",
                    "priority": existing_al.priority if existing_al else 1,
                }
                with ui.context.client.content, ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
                    ui.label("Add Service Route / Allocation" if existing_al is None else f"Edit Allocation: {existing_al.allocation_id}").classes("text-sm font-bold mb-2")
                    err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                    with ui.row().classes("w-full gap-2 mb-1.5"):
                        ui.input("Allocation ID", value=abox["aid"], on_change=lambda e: abox.__setitem__("aid", str(e.value or ""))).props("outlined dense" + (" readonly" if existing_al else "")).classes("flex-1")
                        def _select_service(value: str) -> None:
                            abox["svc_id"] = value
                            if existing_al is None:
                                abox["intervals"] = _service_intervals(value)
                                _intervals_ui.refresh()

                        ui.select(
                            {sid: f"{svc.label} ({sid})" for sid, svc in services_by_id.items()},
                            value=abox["svc_id"], label="Service", on_change=lambda e: _select_service(e.value),
                        ).props("outlined dense").classes("flex-1")
                    with ui.row().classes("w-full gap-2 mb-1.5"):
                        ui.select(options=instance_labels, value=abox["iid"], label="Instance", on_change=lambda e: (abox.__setitem__("iid", str(e.value)), _refresh_if_opts())).props("outlined dense").classes("flex-1")
                        if_sel = ui.select(options=inst_ifaces, value=abox["ifid"], label="Interface", on_change=lambda e: abox.__setitem__("ifid", e.value)).props("outlined dense").classes("flex-1")

                    def _refresh_if_opts() -> None:
                        opts = _route_interfaces(abox["iid"])
                        abox["ifid"] = next(iter(opts), None)
                        if_sel.set_options(opts, value=abox["ifid"])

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
                        if abox["ifid"] is None:
                            raise ValueError("Select a receiver with a connected RF interface.")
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
                            prev_lbl.set_text("\n".join(describe_route_preview(pr, suite=cand)))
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
                dlg.on("hide", dlg.delete)
                dlg.open()

            with ui.row().classes("w-full items-center justify-between mb-2 flex-wrap gap-2"):
                ui.label("Configurations, Case Assignments, Routes & Crossover Seams").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("gap-1.5 flex-wrap"):
                    ui.button("New Config", icon="settings", on_click=lambda: _open_config_dialog(None)).props("outline dense size=sm no-caps")
                    route_actions["open_alloc"] = _open_alloc_dialog
                    ui.button("Add Route / Allocation", icon="add_road", on_click=lambda: _open_alloc_dialog(None)).props("outline dense size=sm no-caps color=primary")
                    if active_svc is not None and len([a for a in suite.allocations if a.service_id == active_svc.service_id]) >= 2:
                        def _open_crossover_dialog(seam: dict[str, Any] | None = None) -> None:
                            svc_allocs = {a.allocation_id: a for a in suite.allocations if a.service_id == active_svc.service_id}
                            if seam is not None:
                                assigned = next((a.config_id for a in suite.case_assignments if a.case_id == active_svc.case_id), None)
                                config = next((c for c in suite.configurations if c.config_id == assigned), None)
                                routes = resolve_service_routing(
                                    active_svc, list(svc_allocs.values()), config,
                                    {interface.interface_id: interface for interface in suite.interfaces},
                                )
                                resolved = next((
                                    item for item in routes.seams
                                    if item.seam_freq_hz == seam["seam_freq_hz"]
                                    and item.from_interface_id == seam["from_interface_id"]
                                    and item.to_interface_id == seam["to_interface_id"]
                                ), None)
                                if resolved is None:
                                    ui.notify("This crossover no longer resolves at the recorded coordinate.", type="warning")
                                    return
                                lower = svc_allocs[resolved.from_allocation_id]
                                upper = svc_allocs[resolved.to_allocation_id]
                                seam_hz = resolved.seam_freq_hz
                            else:
                                handoff = next((item for item in suite.handoffs if item.service_id == active_svc.service_id), None)
                                lower, upper = (
                                    (svc_allocs[handoff.from_allocation_id], svc_allocs[handoff.to_allocation_id])
                                    if handoff else tuple(svc_allocs.values())[:2]
                                )
                                seam_hz = handoff.seam_freq_hz if handoff else lower.eligible_intervals_hz[-1].f_max_hz
                            box: dict[str, Any] = {
                                "from_id": lower.allocation_id,
                                "to_id": upper.allocation_id,
                                "seam_mhz": seam_hz / 1e6,
                                "from_pri": lower.priority,
                                "to_pri": upper.priority,
                            }
                            with ui.context.client.content, ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                                ui.label("Move Crossover Seam (Joint Edit)").classes("text-sm font-bold mb-2")
                                err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                                ui.select(options={a.allocation_id: f"{a.allocation_id} ({a.instance_id})" for a in svc_allocs.values()}, value=box["from_id"], label="From Allocation", on_change=lambda e: _edit_move("from_id", e.value)).props("outlined dense").classes("w-full mb-1.5")
                                ui.select(options={a.allocation_id: f"{a.allocation_id} ({a.instance_id})" for a in svc_allocs.values()}, value=box["to_id"], label="To Allocation", on_change=lambda e: _edit_move("to_id", e.value)).props("outlined dense").classes("w-full mb-1.5")
                                ui.number("New Seam Frequency (MHz)", value=box["seam_mhz"], min=0.001, step=50.0, on_change=lambda e: _edit_move("seam_mhz", e.value)).props("outlined dense").classes("w-full mb-1.5")
                                with ui.row().classes("w-full gap-2 mb-2"):
                                    ui.number("From Priority", value=box["from_pri"], step=1, on_change=lambda e: _edit_move("from_pri", e.value)).props("outlined dense").classes("flex-1")
                                    ui.number("To Priority", value=box["to_pri"], step=1, on_change=lambda e: _edit_move("to_pri", e.value)).props("outlined dense").classes("flex-1")

                                impact = ui.label("").classes("text-xs text-slate-700 whitespace-pre-line w-full")

                                def _move_args() -> dict[str, Any]:
                                    seam, seam_error = parse_required_float(box["seam_mhz"], "Seam Frequency (MHz)", gt=0.0)
                                    from_priority, from_error = parse_required_int(box["from_pri"], "From Priority")
                                    to_priority, to_error = parse_required_int(box["to_pri"], "To Priority")
                                    if seam_error or from_error or to_error or seam is None:
                                        raise ValueError(seam_error or from_error or to_error or "Enter a seam frequency.")
                                    return {
                                        "service_id": active_svc.service_id,
                                        "from_allocation_id": box["from_id"], "to_allocation_id": box["to_id"],
                                        "new_seam_freq_hz": seam * 1e6,
                                        "new_from_priority": from_priority, "new_to_priority": to_priority,
                                    }

                                def _preview_move() -> bool:
                                    err_lbl.classes(add="hidden")
                                    try:
                                        candidate = session.build_crossover_candidate(suite, **_move_args())
                                        preview = preview_routing_edit(suite, candidate, service_ids=[active_svc.service_id])
                                        changes = describe_route_preview(preview, suite=candidate)
                                        if preview.valid:
                                            route = preview.services[0]
                                            seams = {seam["seam_freq_hz"] for seam in route.after_seams}
                                            for req in suite.brief.requirements:
                                                if not isinstance(req, StaticHandoffRequirement) or req.service_id != active_svc.service_id:
                                                    continue
                                                if req.handoff_scope == "every_change":
                                                    text = "Follows physical crossovers. Evidence will be checked again."
                                                elif req.seam_freq_hz in seams:
                                                    text = "The fixed-frequency check still applies at its authored center."
                                                elif route.after_uncovered or route.after_unresolved:
                                                    text = "The fixed-frequency check stays at its authored center. Review coverage there."
                                                else:
                                                    text = "The fixed-frequency check stays at its authored center and becomes inapplicable there."
                                                changes.append(f"{req.label} · {text}")
                                        impact.set_text("\n".join(changes))
                                        return preview.valid
                                    except ValueError as exc:
                                        impact.set_text(str(exc))
                                        return False

                                def _apply_move() -> None:
                                    if not _preview_move():
                                        return
                                    try:
                                        session.apply_joint_crossover_move(s_slot.slot_id, **_move_args())
                                    except ValueError as exc:
                                        err_lbl.set_text(str(exc))
                                        err_lbl.classes(remove="hidden")
                                        return
                                    dlg.close()
                                    ctx.on_schedule_suite_eval(s_slot.slot_id)
                                    refresh_system()
                                    ui.notify("Moved crossover seam and updated handoff.", type="positive")

                                def _edit_move(key: str, value: Any) -> None:
                                    box[key] = value
                                    _preview_move()

                                with ui.row().classes("w-full justify-end gap-2"):
                                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                    ui.button("Apply Move", on_click=_apply_move).props("unelevated color=primary dense")
                                _preview_move()
                            dlg.on("hide", dlg.delete)
                            dlg.open()

                        route_actions["open_alloc"] = _open_alloc_dialog
                        route_actions["open_crossover"] = _open_crossover_dialog
                        ui.button("Move Crossover (Joint Edit)", icon="alt_route", on_click=_open_crossover_dialog).props("unelevated color=indigo dense size=sm no-caps")
                        rec = s_slot.last_record
                        route = rec.routing_by_service.get(active_svc.service_id) if rec and not s_slot.result_stale else None
                        for seam in route.seams if route else ():
                            ui.button(
                                f"Edit {frequency_mhz(seam['seam_freq_hz'])} MHz crossover", icon="edit",
                                on_click=lambda seam=seam: _open_crossover_dialog(seam),
                            ).props("flat dense size=sm no-caps").props.update({
                                "data-suite-anchor": crossover_control_anchor(active_svc.service_id, seam),
                            })

            # Active Case Configuration Assignment & Modes (never fall back to configurations[0]!)
            if active_case_id:
                ca = next((c for c in suite.case_assignments if c.case_id == active_case_id), None)
                assigned_cid = ca.config_id if ca else None
                cfg = next((c for c in suite.configurations if assigned_cid and c.config_id == assigned_cid), None)
                cfg_opts: dict[str, str] = {"__unassigned__": "Unassigned"}
                for c in suite.configurations:
                    cfg_opts[c.config_id] = c.label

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
                        label=f"Assigned Config ({active_case_label})",
                        on_change=lambda e: _assign_case_cfg(str(e.value)),
                    ).props("outlined dense").classes("w-64").tooltip(f"Case ID: {active_case_id}")
                    if cfg is None:
                        ui.badge("Unassigned", color="warning").props("dense")
                        ui.label(
                            f"Case '{active_case_id}' has no assigned configuration — select or create one."
                        ).classes("text-xs text-amber-900 font-medium")
                    else:
                        shared_case_ids = {x.case_id for x in suite.case_assignments if x.config_id == cfg.config_id}
                        shared_cases = [case.label for case in suite.brief.cases if case.case_id in shared_case_ids]
                        ui.button("Edit Config", icon="edit", on_click=lambda c_obj=cfg: _open_config_dialog(c_obj)).props("flat dense size=sm no-caps")
                        ui.label(f"Configuration used by {', '.join(shared_cases)}").classes("text-[11px] text-slate-700")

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
                        anchor = route_control_anchor(key, object_id)
                        ui.run_javascript(f"window.__coredeFocusSuite('{anchor}', false)")

                    config_interfaces = {iface.interface_id: iface for iface in suite.interfaces}
                    path_receivers: dict[str, set[str]] = {}
                    allocs_by_inst: dict[str, list[Allocation]] = {}
                    for allocation in suite.allocations:
                        if allocation.service_id == active_svc_id:
                            path_receivers.setdefault(allocation.interface_id, set()).add(allocation.instance_id)
                            allocs_by_inst.setdefault(allocation.instance_id, []).append(allocation)
                    config_labels = {
                        **{inst.instance_id: inst.label for inst in suite.instances},
                        **{resource.resource_id: resource.label for resource in suite.resources},
                        **{iface.interface_id: iface.label for iface in suite.interfaces},
                    }
                    req_plane_active = active_svc.required_plane_id if active_svc is not None else ""
                    ifaces_by_inst: dict[str, list[SystemInterface]] = {}
                    unattached_ifaces: list[SystemInterface] = []
                    for ifc in suite.interfaces:
                        if ifc.target_instance_id and any(i.instance_id == ifc.target_instance_id for i in suite.instances):
                            ifaces_by_inst.setdefault(ifc.target_instance_id, []).append(ifc)
                        else:
                            unattached_ifaces.append(ifc)

                    # Unified Receiver Routing & Configuration Table (scales cleanly to 3+ receivers without wrapping/truncation)
                    with ui.column().classes("w-full border border-slate-200 rounded mb-2 overflow-x-auto bg-white"):
                        with ui.row().classes("w-full items-center gap-2 px-2.5 py-1.5 bg-slate-50 border-b border-slate-200 text-[11px] font-bold text-slate-600 flex-nowrap min-w-[760px]"):
                            ui.label("Receiver Instance").classes("w-52 shrink-0")
                            ui.label("Mode").classes("w-36 shrink-0")
                            ui.label("RF Input & Availability").classes("flex-1 min-w-52")
                            ui.label("Plane").classes("w-28 shrink-0")
                            ui.label("Active Service Route").classes("w-44 shrink-0")
                        for inst in suite.instances:
                            inst_ifaces = ifaces_by_inst.get(inst.instance_id, [])
                            inst_allocs = allocs_by_inst.get(inst.instance_id, [])
                            span_summary = (
                                ", ".join(
                                    f"{iv.f_min_hz / 1e6:g}–{iv.f_max_hz / 1e6:g} MHz (P{al.priority})"
                                    for al in inst_allocs
                                    for iv in al.eligible_intervals_hz
                                )
                                if inst_allocs
                                else "Not allocated"
                            )
                            is_mapped = bool(
                                req_plane_active
                                and any(
                                    ifc.direct_plane_correspondence.get(inst.native_plane_id) == req_plane_active
                                    for ifc in inst_ifaces
                                )
                            )
                            with ui.row().classes("w-full items-center gap-2 px-2.5 py-1.5 border-b border-slate-100 flex-nowrap min-w-[760px]"):
                                with ui.column().classes("w-52 shrink-0 gap-0"):
                                    ui.label(inst.label).classes("text-xs font-semibold text-slate-900 truncate").tooltip(
                                        f"{inst.label} ({inst.instance_id})"
                                    )
                                    ui.label(inst.instance_id).classes("text-[10px] font-mono text-slate-400")
                                with ui.element("div").props(
                                    f"data-suite-anchor={route_control_anchor('instance_modes', inst.instance_id)}"
                                ).classes("w-36 shrink-0"):
                                    ui.select(
                                        _MODE_OPTIONS,
                                        value=cfg.instance_modes.get(inst.instance_id, "unresolved"),
                                        label=f"{inst.label} · mode",
                                        on_change=lambda e, oid=inst.instance_id: _declare("instance_modes", oid, e.value),
                                    ).props("outlined dense").classes("w-full").tooltip(inst.instance_id)
                                with ui.column().classes("flex-1 min-w-52 gap-1"):
                                    if not inst_ifaces:
                                        ui.label("No RF interface attached").classes("text-xs text-slate-400")
                                    for ifc in inst_ifaces:
                                        with ui.element("div").props(
                                            f"data-suite-anchor={route_control_anchor('interface_availability', ifc.interface_id)}"
                                        ).classes("w-full"):
                                            ui.select(
                                                _AVAILABILITY,
                                                value=cfg.interface_availability.get(ifc.interface_id, "unresolved"),
                                                label=f"{ifc.label} · configured availability",
                                                on_change=lambda e, oid=ifc.interface_id: _declare("interface_availability", oid, e.value),
                                            ).props("outlined dense").classes("w-full").tooltip(ifc.interface_id)
                                            receivers = sorted(path_receivers.get(ifc.interface_id, ()))
                                            if not receivers:
                                                ui.label("No allocation in the selected service").classes("text-[11px] text-slate-500")
                                            for instance_id in receivers:
                                                eligibility, reason = classify_route_eligibility(instance_id, ifc.interface_id, cfg, config_interfaces)
                                                scope = f" · {config_labels[instance_id]}" if len(receivers) > 1 else ""
                                                explanation = f" · {route_reason_label(reason, config_labels)}" if reason else " · before routing priority"
                                                ui.label(f"Effective path{scope} · {eligibility.title()}{explanation}").classes(
                                                    "text-[11px] text-emerald-800" if eligibility == "eligible" else "text-[11px] text-amber-900"
                                                )
                                with ui.element("div").classes("w-28 shrink-0"):
                                    if is_mapped:
                                        ui.badge("DIRECT MATCH", color="positive", text_color="white").props("dense")
                                    else:
                                        ui.button(
                                            "UNMAPPED",
                                            icon="cable",
                                            on_click=lambda: (
                                                _select_system_subtab("planes"),
                                                ctx.on_focus_suite_object("system", {"anchor": "suite-plane-mapping"}),
                                            ),
                                        ).props("unelevated dense size=xs no-caps color=amber-3 text-color=dark").tooltip(
                                            "Click to map this receiver's native plane to the RF reference plane in Planes & Interfaces."
                                        )
                                ui.label(span_summary).classes("w-44 shrink-0 text-xs text-slate-700")

                    if suite.resources or unattached_ifaces:
                        with ui.row().classes("w-full items-start gap-2 flex-wrap mb-2"):
                            for res in suite.resources:
                                with ui.element("div").props(f"data-suite-anchor={route_control_anchor('resource_modes', res.resource_id)}").classes("min-w-48 flex-1"):
                                    ui.select(
                                        _MODE_OPTIONS,
                                        value=cfg.resource_modes.get(res.resource_id, "unresolved"),
                                        label=f"{res.label} · mode",
                                        on_change=lambda e, oid=res.resource_id: _declare("resource_modes", oid, e.value),
                                    ).props("outlined dense").classes("w-full").tooltip(res.resource_id)
                            for ifc in unattached_ifaces:
                                with ui.element("div").props(f"data-suite-anchor={route_control_anchor('interface_availability', ifc.interface_id)}").classes("min-w-48 flex-1"):
                                    ui.select(
                                        _AVAILABILITY,
                                        value=cfg.interface_availability.get(ifc.interface_id, "unresolved"),
                                        label=f"{ifc.label} · configured availability",
                                        on_change=lambda e, oid=ifc.interface_id: _declare("interface_availability", oid, e.value),
                                    ).props("outlined dense").classes("w-full").tooltip(ifc.interface_id)

            # Visual Frequency Partition Bar for the active service
            rec_bar = s_slot.last_record
            rt_bar = rec_bar.routing_by_service.get(active_svc.service_id) if (active_svc and rec_bar and not s_slot.result_stale) else None
            if rt_bar is not None and rt_bar.selected_spans:
                span_min_hz = min(float(sp["f_lo_hz"]) for sp in rt_bar.selected_spans)
                span_max_hz = max(float(sp["f_hi_hz"]) for sp in rt_bar.selected_spans)
                total_w_hz = max(span_max_hz - span_min_hz, 1.0)
                bar_colors = ("bg-blue-600", "bg-teal-600", "bg-purple-600", "bg-amber-600")
                inst_color_map: dict[str, str] = {}
                with ui.column().classes("w-full gap-1 mb-2"):
                    ui.label(f"Frequency Partition · {active_svc.label}").classes("text-[11px] font-semibold text-slate-700")
                    with ui.row().classes("w-full h-7 rounded overflow-hidden border border-slate-300 gap-0 flex-nowrap"):
                        for sp in rt_bar.selected_spans:
                            iid_sp = sp["instance_id"]
                            if iid_sp not in inst_color_map:
                                inst_color_map[iid_sp] = bar_colors[len(inst_color_map) % len(bar_colors)]
                            pct = max(12.0, 100.0 * (float(sp["f_hi_hz"]) - float(sp["f_lo_hz"])) / total_w_hz)
                            lbl_sp = instance_labels.get(iid_sp, iid_sp)
                            f_txt = f"{float(sp['f_lo_hz'])/1e6:g}–{float(sp['f_hi_hz'])/1e6:g} MHz"
                            with ui.element("div").classes(
                                f"{inst_color_map[iid_sp]} text-white text-[11px] font-semibold flex items-center justify-center px-2 truncate border-r border-white/40"
                            ).style(f"flex: {pct:.2f} 1 0%").tooltip(f"{lbl_sp}: {f_txt}"):
                                ui.label(f"{lbl_sp} ({f_txt})").classes("truncate")

            # Allocation Table with Edit / Delete
            for al in suite.allocations:
                ivs_s = ", ".join(f"{iv.f_min_hz/1e6:g}–{iv.f_max_hz/1e6:g} MHz" for iv in al.eligible_intervals_hz)
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-0.5"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.label(
                            f"{services_by_id[al.service_id].label} → {instance_labels[al.instance_id]} "
                            f"· {ivs_s} · {al.role} · priority {al.priority}"
                        ).classes("text-xs text-slate-700").tooltip(
                            f"Interface {interface_labels[al.interface_id]} — higher priority number wins at shared crossover endpoints."
                        )
                        ui.label(f"Allocation {al.allocation_id}").classes("text-[10px] font-mono text-slate-400")
                    with ui.row().classes("gap-1"):
                        ui.button("Edit", on_click=lambda a_obj=al: _open_alloc_dialog(a_obj)).props(
                            "flat dense size=sm no-caps"
                        ).props.update({"aria-label": f"Edit route {al.allocation_id} for {services_by_id[al.service_id].label}"})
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
                        ).props("flat dense round size=xs").props.update({"aria-label": f"Remove route {al.allocation_id}"})

        routing_panel.__exit__(None, None, None)

        with ui.tab_panel(t_evidence).classes("p-0"):
            refresh_ev_fn, open_ev_fn = build_suite_evidence_panel(
                ctx,
                on_mutated=lambda sid: ctx.on_schedule_suite_eval(sid),
            )
            ctx.on_open_suite_evidence = open_ev_fn
            rendered["refresh_evidence"] = refresh_ev_fn
        panels_ctx.__exit__(None, None, None)

    def refresh_system() -> None:
        if rendered["pending"]:
            return
        slot = session.active_suite_slot
        context = (slot.slot_id, slot.active_case_id, slot.active_service_id) if slot else None
        if slot and context == rendered["context"] and slot.suite is rendered["suite"]:
            rendered["refresh_coverage"]()
            if "refresh_evidence" in rendered:
                rendered["refresh_evidence"]()
        else:
            rendered["pending"] = True
            _panel.refresh()

    _panel()
    return refresh_system
