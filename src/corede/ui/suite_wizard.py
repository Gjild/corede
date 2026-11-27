"""Guided 4-step New SystemSuite wizard for creating installed-system projects in the browser (UX-01).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import uuid

from nicegui import ui

from corede.designs.presets.elint_dual_superhet import get_elint_presets
from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import (
    Allocation,
    CaseAssignment,
    ChassisBoundary,
    ChassisPowerRequirement,
    DesignDocument,
    ExternalObligationRequirement,
    FreqGridRange,
    FreqIntervalHz,
    Handoff,
    OperatingCase,
    OperatingCondition,
    OperatingConfiguration,
    PhysicalRFPlane,
    ReceiverDefinition,
    ReceiverInstance,
    RequirementSpec,
    SampledTargetRequirement,
    SampleGridSpec,
    Service,
    SuiteBrief,
    SystemInterface,
    SystemSuite,
    import_design_into_suite,
    load_design_document,
    suggest_architectures,
)
from corede.ui.session import OpenSuiteSlot, WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager


@dataclass
class _WizardMemberEntry:
    definition_id: str
    label: str
    design: DesignDocument
    instance_id: str
    native_plane_id: str
    direct_map: bool = False
    chassis_membership: Literal["included", "excluded", "unresolved"] = "included"
    f_lo_mhz: float = 2000.0
    f_hi_mhz: float = 6000.0
    priority: int = 1
    unresolved_assets: list[Any] = field(default_factory=list)


def open_new_suite_wizard(
    session: WorkbenchSession,
    *,
    workspace_io: WorkspaceDirManager | None = None,
    on_created: Callable[[OpenSuiteSlot], None],
) -> None:
    """Open the guided New SystemSuite dialog supporting workspace files, uploads, open slots, presets & starters."""
    state: dict[str, Any] = {
        "step": 1,
        "suite_name": "New SystemSuite",
        "question": "Can the proposed partition satisfy the required service and leave enough evidence to proceed?",
        "source_revision": "Rev A",
        "plane_id": "p_ant",
        "plane_label": "Antenna Connector",
        "use_chassis": True,
        "boundary_id": "b_chassis",
        "boundary_label": "Main Chassis",
        "max_power_w": 50.0,
        "case_id": "c_main",
        "case_label": "Steady Acquisition",
        "case_role": "required",
        "acq_mode": "separate_dwells",
        "corners_txt": "25",
        "cond_id": "dwell_nom",
        "cond_label": "Nominal Steady Dwell",
        "svc_id": "svc_main",
        "svc_label": "Primary Acquisition Service",
        "f_min_mhz": 2000.0,
        "f_max_mhz": 8000.0,
        "rbw_khz": 1.0,
        "rtbw_mhz": 20.0,
        "snr_db": 10.0,
        "linearity": "coherent",
        "enable_mds": True,
        "mds_limit_dbm": -110.0,
        "enable_sfdr3": False,
        "sfdr3_limit_db": 70.0,
        "add_ext_obligation": False,
        "ext_label": "Phase Continuity Obligation",
        "ext_reason": "Pending cross-receiver phase continuity evidence.",
        "create_handoff": True,
        "seam_mhz": 6000.0,
        "members": [],
    }
    presets = {**get_presets(), **get_elint_presets()}

    def _build_suite_from_state() -> SystemSuite:
        p_id = str(state["plane_id"]).strip() or "p_ant"
        p_lbl = str(state["plane_label"]).strip() or p_id
        planes = [PhysicalRFPlane(plane_id=p_id, label=p_lbl)]
        members: list[_WizardMemberEntry] = list(state["members"])
        seen_planes = {p_id}
        for m in members:
            if m.native_plane_id not in seen_planes:
                planes.append(PhysicalRFPlane(plane_id=m.native_plane_id, label=f"{m.label} Native Plane"))
                seen_planes.add(m.native_plane_id)

        corners = [float(x.strip()) for x in str(state["corners_txt"]).split(",") if x.strip()] or [25.0]
        cond_id = str(state["cond_id"]).strip() or "dwell_nom"
        case_id = str(state["case_id"]).strip() or "c_main"
        svc_id = str(state["svc_id"]).strip() or "svc_main"
        f_lo = max(1e3, float(state["f_min_mhz"]) * 1e6)
        f_hi = max(f_lo + 1e3, float(state["f_max_mhz"]) * 1e6)

        reqs: list[Any] = []
        if state["enable_mds"]:
            reqs.append(
                SampledTargetRequirement(
                    requirement_id="req_mds",
                    label=f"{state['svc_label']} MDS",
                    service_id=svc_id,
                    metric="MDS",
                    limit=float(state["mds_limit_dbm"]),
                    admit_estimated=True,
                )
            )
        if state["enable_sfdr3"]:
            reqs.append(
                SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label=f"{state['svc_label']} SFDR3",
                    service_id=svc_id,
                    metric="SFDR3",
                    limit=float(state["sfdr3_limit_db"]),
                    admit_estimated=True,
                )
            )
        boundary = None
        if state["use_chassis"]:
            b_id = str(state["boundary_id"]).strip() or "b_chassis"
            boundary = ChassisBoundary(boundary_id=b_id, label=str(state["boundary_label"]).strip() or b_id)
            reqs.append(
                ChassisPowerRequirement(
                    requirement_id="req_power",
                    label=f"Chassis <= {float(state['max_power_w']):g} W",
                    boundary_id=b_id,
                    max_power_w=float(state["max_power_w"]),
                    case_condition_scopes={case_id: [cond_id]},
                )
            )
        if state["add_ext_obligation"]:
            reqs.append(
                ExternalObligationRequirement(
                    requirement_id="req_ext",
                    label=str(state["ext_label"]).strip() or "External Obligation",
                    scope_description=str(state["svc_label"]),
                    case_id=case_id,
                    service_id=svc_id,
                    reason=str(state["ext_reason"]).strip() or "Open external obligation.",
                )
            )

        defs: list[ReceiverDefinition] = []
        insts: list[ReceiverInstance] = []
        ifaces: list[SystemInterface] = []
        unres_assets: list[Any] = []
        inst_modes: dict[str, Any] = {}
        iface_avail: dict[str, Any] = {}
        allocs: list[Allocation] = []

        for idx, m in enumerate(members):
            defs.append(ReceiverDefinition(definition_id=m.definition_id, label=m.label, design=m.design))
            insts.append(
                ReceiverInstance(
                    instance_id=m.instance_id,
                    definition_id=m.definition_id,
                    label=m.label,
                    native_plane_id=m.native_plane_id,
                    chassis_membership=m.chassis_membership,
                )
            )
            if_id = f"if_{m.instance_id}"
            corr = {m.native_plane_id: p_id} if m.direct_map else {}
            ifaces.append(
                SystemInterface(
                    interface_id=if_id,
                    label=f"{m.label} Input",
                    target_instance_id=m.instance_id,
                    direct_plane_correspondence=corr,
                )
            )
            inst_modes[m.instance_id] = "active"
            iface_avail[if_id] = "available"
            unres_assets.extend(m.unresolved_assets)
            a_lo = max(1e3, float(m.f_lo_mhz) * 1e6)
            a_hi = max(a_lo + 1e3, float(m.f_hi_mhz) * 1e6)
            allocs.append(
                Allocation(
                    allocation_id=f"al_{idx + 1}_{m.instance_id}",
                    service_id=svc_id,
                    instance_id=m.instance_id,
                    interface_id=if_id,
                    eligible_intervals_hz=[FreqIntervalHz(f_min_hz=a_lo, f_max_hz=a_hi)],
                    priority=int(m.priority),
                )
            )

        handoffs: list[Handoff] = []
        if state["create_handoff"] and len(allocs) >= 2:
            handoffs.append(
                Handoff(
                    handoff_id="ho_1",
                    service_id=svc_id,
                    seam_freq_hz=float(state["seam_mhz"]) * 1e6,
                    from_allocation_id=allocs[0].allocation_id,
                    to_allocation_id=allocs[1].allocation_id,
                )
            )

        cfg = OperatingConfiguration(
            config_id="cfg_steady",
            label="Steady Configuration",
            instance_modes=inst_modes,
            interface_availability=iface_avail,
        )

        return SystemSuite(
            name=str(state["suite_name"]).strip() or "Untitled SystemSuite",
            brief=SuiteBrief(
                engineering_question=str(state["question"]).strip() or None,
                source_revision=str(state["source_revision"]).strip() or None,
                physical_planes=planes,
                chassis_boundary=boundary,
                cases=[
                    OperatingCase(
                        case_id=case_id,
                        label=str(state["case_label"]).strip() or case_id,
                        role=state["case_role"],
                        acquisition_mode=state["acq_mode"],
                        sampled_temp_corners_c=corners,
                        conditions=[
                            OperatingCondition(
                                condition_id=cond_id,
                                label=str(state["cond_label"]).strip() or cond_id,
                                temp_c=corners[0],
                            )
                        ],
                    )
                ],
                services=[
                    Service(
                        service_id=svc_id,
                        case_id=case_id,
                        label=str(state["svc_label"]).strip() or svc_id,
                        required_intervals_hz=[FreqIntervalHz(f_min_hz=f_lo, f_max_hz=f_hi)],
                        required_plane_id=p_id,
                        sample_grid=SampleGridSpec(
                            ranges=[FreqGridRange(f_min_hz=f_lo, f_max_hz=f_hi, n_points=11)]
                        ),
                        rbw_hz=float(state["rbw_khz"]) * 1e3,
                        rtbw_hz=float(state["rtbw_mhz"]) * 1e6,
                        ref_snr_db=float(state["snr_db"]),
                        linearity_mode=state["linearity"],
                    )
                ],
                requirements=reqs,
            ),
            designs=defs,
            instances=insts,
            interfaces=ifaces,
            configurations=[cfg],
            case_assignments=[CaseAssignment(case_id=case_id, config_id="cfg_steady")],
            allocations=allocs,
            handoffs=handoffs,
            unresolved_assets=unres_assets,
        )

    def _add_member_doc(doc: DesignDocument, *, label: str | None = None, unresolved: list[Any] | None = None) -> None:
        idx = len(state["members"]) + 1
        did = f"def_rx{idx}_{uuid.uuid4().hex[:4]}"
        iid = f"inst_rx{idx}"
        f_lo = float(state["f_min_mhz"])
        f_hi = float(state["f_max_mhz"])
        if idx == 1:
            hi_v = min(f_hi, float(state["seam_mhz"])) if f_lo < float(state["seam_mhz"]) < f_hi else f_hi
            lo_v = f_lo
        else:
            lo_v = max(f_lo, float(state["seam_mhz"])) if f_lo < float(state["seam_mhz"]) < f_hi else f_lo
            hi_v = f_hi
        state["members"].append(
            _WizardMemberEntry(
                definition_id=did,
                label=label or doc.name,
                design=doc.model_copy(deep=True),
                instance_id=iid,
                native_plane_id=str(state["plane_id"]).strip() or "p_ant",
                direct_map=False,
                f_lo_mhz=lo_v,
                f_hi_mhz=hi_v,
                priority=idx,
                unresolved_assets=list(unresolved or []),
            )
        )

    with ui.dialog() as dlg, ui.card().classes("w-full max-w-3xl p-4"):
        ui.label("New SystemSuite — Project Setup Wizard").classes("text-base font-bold text-slate-900 mb-2")

        @ui.refreshable
        def _wizard_body() -> None:
            step = int(state["step"])
            with ui.row().classes("w-full gap-2 mb-3"):
                for s_idx, s_lbl in (
                    (1, "1. Brief & Planes"),
                    (2, "2. Case & Service"),
                    (3, "3. Receivers"),
                    (4, "4. Planes & Routes"),
                ):
                    col = "primary" if step == s_idx else ("positive" if step > s_idx else "grey-5")
                    ui.badge(s_lbl, color=col).props("dense")

            if step == 1:
                ui.input("Suite Name", value=state["suite_name"], on_change=lambda e: state.__setitem__("suite_name", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                ui.input("Engineering Question", value=state["question"], on_change=lambda e: state.__setitem__("question", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.input("Source Revision", value=state["source_revision"], on_change=lambda e: state.__setitem__("source_revision", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.input("Required Plane ID", value=state["plane_id"], on_change=lambda e: state.__setitem__("plane_id", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.input("Required Plane Label", value=state["plane_label"], on_change=lambda e: state.__setitem__("plane_label", str(e.value or ""))).props("outlined dense").classes("flex-1")
                ui.checkbox("Include Chassis Power Boundary", value=state["use_chassis"], on_change=lambda e: state.__setitem__("use_chassis", bool(e.value))).classes("text-xs")
                if state["use_chassis"]:
                    with ui.row().classes("w-full gap-2 mt-1"):
                        ui.input("Boundary ID", value=state["boundary_id"], on_change=lambda e: state.__setitem__("boundary_id", str(e.value or ""))).props("outlined dense").classes("flex-1")
                        ui.input("Boundary Label", value=state["boundary_label"], on_change=lambda e: state.__setitem__("boundary_label", str(e.value or ""))).props("outlined dense").classes("flex-1")
                        ui.number("Max Power (W)", value=state["max_power_w"], min=0.0, step=1.0, on_change=lambda e: state.__setitem__("max_power_w", float(e.value or 0.0))).props("outlined dense").classes("w-36")

            elif step == 2:
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.input("Case Label", value=state["case_label"], on_change=lambda e: state.__setitem__("case_label", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.select({"separate_dwells": "Separate Dwells", "simultaneous_independent": "Simultaneous Independent"}, value=state["acq_mode"], label="Acquisition Mode", on_change=lambda e: state.__setitem__("acq_mode", str(e.value))).props("outlined dense").classes("w-52")
                    ui.input("Corners (°C)", value=state["corners_txt"], on_change=lambda e: state.__setitem__("corners_txt", str(e.value or ""))).props("outlined dense").classes("w-36")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.input("Service Label", value=state["svc_label"], on_change=lambda e: state.__setitem__("svc_label", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.number("f_min (MHz)", value=state["f_min_mhz"], min=0.001, step=100.0, on_change=lambda e: state.__setitem__("f_min_mhz", float(e.value or 100.0))).props("outlined dense").classes("w-32")
                    ui.number("f_max (MHz)", value=state["f_max_mhz"], min=0.001, step=100.0, on_change=lambda e: state.__setitem__("f_max_mhz", float(e.value or 1000.0))).props("outlined dense").classes("w-32")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.number("RBW (kHz)", value=state["rbw_khz"], min=0.001, step=0.5, on_change=lambda e: state.__setitem__("rbw_khz", float(e.value or 1.0))).props("outlined dense").classes("w-28")
                    ui.number("RTBW (MHz)", value=state["rtbw_mhz"], min=0.001, step=1.0, on_change=lambda e: state.__setitem__("rtbw_mhz", float(e.value or 20.0))).props("outlined dense").classes("w-28")
                    ui.number("Ref SNR (dB)", value=state["snr_db"], step=1.0, on_change=lambda e: state.__setitem__("snr_db", float(e.value or 10.0))).props("outlined dense").classes("w-28")
                    ui.select({"coherent": "Coherent IIP3", "incoherent": "Incoherent IIP3"}, value=state["linearity"], label="Linearity", on_change=lambda e: state.__setitem__("linearity", str(e.value))).props("outlined dense").classes("w-40")
                with ui.row().classes("w-full gap-3 items-center flex-wrap"):
                    ui.checkbox("Sampled MDS", value=state["enable_mds"], on_change=lambda e: state.__setitem__("enable_mds", bool(e.value))).classes("text-xs")
                    ui.number("MDS Max (dBm)", value=state["mds_limit_dbm"], step=1.0, on_change=lambda e: state.__setitem__("mds_limit_dbm", float(e.value or -110.0))).props("outlined dense").classes("w-32")
                    ui.checkbox("Sampled SFDR3", value=state["enable_sfdr3"], on_change=lambda e: state.__setitem__("enable_sfdr3", bool(e.value))).classes("text-xs")
                    ui.number("SFDR3 Min (dB)", value=state["sfdr3_limit_db"], step=1.0, on_change=lambda e: state.__setitem__("sfdr3_limit_db", float(e.value or 70.0))).props("outlined dense").classes("w-32")
                ui.checkbox("Track Open External Phase Continuity Obligation", value=state["add_ext_obligation"], on_change=lambda e: state.__setitem__("add_ext_obligation", bool(e.value))).classes("text-xs mt-1")

            elif step == 3:
                ui.label("Add Embedded Receivers (from Workspace, Upload, Open Slot, Preset, or Starter)").classes("text-xs font-bold text-slate-800 mb-1")
                with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
                    if workspace_io is not None:
                        design_files = [f for f in workspace_io.list_workspace_files() if f.kind == "design"]
                        if design_files:
                            sel_ws = {"path": design_files[0].rel_path}
                            ui.select(
                                options={f.rel_path: f.rel_path for f in design_files},
                                value=sel_ws["path"],
                                label="Workspace .corede.json",
                                on_change=lambda e: sel_ws.__setitem__("path", str(e.value)),
                            ).props("outlined dense").classes("w-64")

                            def _add_ws_design() -> None:
                                try:
                                    full_p = workspace_io.resolve_safe_path(sel_ws["path"])
                                    idx = len(state["members"]) + 1
                                    did = f"def_rx{idx}_{uuid.uuid4().hex[:4]}"
                                    def_obj, unres = import_design_into_suite(
                                        full_p,
                                        definition_id=did,
                                        workspace_root=workspace_io.root,
                                    )
                                    _add_member_doc(def_obj.design, label=def_obj.label, unresolved=unres)
                                    _wizard_body.refresh()
                                except Exception as exc:
                                    ui.notify(f"Import failed: {exc}", type="negative")

                            ui.button("Add from Workspace", icon="add", on_click=_add_ws_design).props("outline dense size=sm no-caps color=primary")

                    standalone_open = [sl for sl in session.slots.values() if not sl.parent_suite_slot_id]
                    if standalone_open:
                        sel_open = {"sid": standalone_open[0].slot_id}
                        ui.select(
                            options={sl.slot_id: sl.doc.name for sl in standalone_open},
                            value=sel_open["sid"],
                            label="Open Design",
                            on_change=lambda e: sel_open.__setitem__("sid", str(e.value)),
                        ).props("outlined dense").classes("w-48")
                        ui.button(
                            "Copy Open Design",
                            icon="content_copy",
                            on_click=lambda: (
                                _add_member_doc(session.slots[sel_open["sid"]].doc),
                                _wizard_body.refresh(),
                            ),
                        ).props("outline dense size=sm no-caps")

                    sel_pre = {"name": next(iter(presets))}
                    ui.select(
                        options=list(presets.keys()),
                        value=sel_pre["name"],
                        label="Preset",
                        on_change=lambda e: sel_pre.__setitem__("name", str(e.value)),
                    ).props("outlined dense").classes("w-44")
                    ui.button(
                        "Add Preset",
                        icon="library_books",
                        on_click=lambda: (
                            _add_member_doc(
                                DesignDocument(
                                    name=sel_pre["name"],
                                    chain=presets[sel_pre["name"]].model_copy(deep=True),
                                )
                            ),
                            _wizard_body.refresh(),
                        ),
                    ).props("outline dense size=sm no-caps")

                    def _add_starter() -> None:
                        f_lo = float(state["f_min_mhz"]) * 1e6
                        f_hi = float(state["f_max_mhz"]) * 1e6
                        spec = RequirementSpec(
                            name="Suite Starter",
                            f_min_hz=f_lo,
                            f_max_hz=f_hi,
                            rtbw_hz=float(state["rtbw_mhz"]) * 1e6,
                            rbw_hz=float(state["rbw_khz"]) * 1e3,
                            ref_snr_db=float(state["snr_db"]),
                        )
                        sugs = suggest_architectures(spec)
                        if sugs:
                            _add_member_doc(DesignDocument(name=f"Starter ({sugs[0].architecture_kind})", chain=sugs[0].chain))
                            _wizard_body.refresh()

                    ui.button("Add Estimated Starter", icon="auto_fix_high", on_click=_add_starter).props("outline dense size=sm no-caps")

                async def _on_upload_design(e: Any) -> None:
                    try:
                        raw = (await e.file.read()).decode("utf-8")
                        fname = getattr(e.file, "name", None) or "uploaded.corede.json"
                        idx = len(state["members"]) + 1
                        did = f"def_rx{idx}_{uuid.uuid4().hex[:4]}"
                        def_obj, unres = import_design_into_suite(raw, definition_id=did, label=Path(fname).stem)
                        _add_member_doc(def_obj.design, label=def_obj.label, unresolved=unres)
                        _wizard_body.refresh()
                    except Exception as exc:
                        ui.notify(f"Upload failed: {exc}", type="negative")

                ui.upload(label="Upload .corede.json", on_upload=_on_upload_design, auto_upload=True).props("accept=.json flat bordered").classes("w-full mb-2")

                if not state["members"]:
                    ui.label("No receivers added yet (you can still create an empty draft and add receivers later).").classes("text-xs text-slate-500")
                else:
                    for m_idx, m in enumerate(state["members"]):
                        with ui.row().classes("w-full items-center justify-between border border-slate-200 rounded p-1.5 mb-1"):
                            ui.label(f"{m.label} -> {m.instance_id} (native={m.native_plane_id})").classes("text-xs font-semibold")
                            ui.button(
                                icon="delete",
                                color="negative",
                                on_click=lambda k=m_idx: (state["members"].pop(k), _wizard_body.refresh()),
                            ).props("flat dense round size=xs")

            elif step == 4:
                ui.label("Confirm Physical Plane Correspondence & Initial Route Intervals").classes("text-xs font-bold text-slate-800 mb-2")
                if not state["members"]:
                    ui.label("No installed receivers added; suite will start as an editable brief draft.").classes("text-xs text-slate-500")
                for m in state["members"]:
                    with ui.card().classes("w-full p-2 border border-slate-200 mb-2"):
                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            ui.label(f"{m.label} ({m.instance_id})").classes("text-xs font-bold w-40")
                            ui.input("Native Plane", value=m.native_plane_id, on_change=lambda e, x=m: setattr(x, "native_plane_id", str(e.value or "p_ant"))).props("outlined dense").classes("w-32")
                            ui.checkbox("Direct same-plane match to required plane", value=m.direct_map, on_change=lambda e, x=m: setattr(x, "direct_map", bool(e.value))).classes("text-xs")
                            ui.number("f_lo (MHz)", value=m.f_lo_mhz, min=0.001, step=50.0, on_change=lambda e, x=m: setattr(x, "f_lo_mhz", float(e.value or 100.0))).props("outlined dense").classes("w-28")
                            ui.number("f_hi (MHz)", value=m.f_hi_mhz, min=0.001, step=50.0, on_change=lambda e, x=m: setattr(x, "f_hi_mhz", float(e.value or 1000.0))).props("outlined dense").classes("w-28")
                            ui.number("Priority", value=m.priority, step=1, on_change=lambda e, x=m: setattr(x, "priority", int(e.value or 1))).props("outlined dense").classes("w-24")
                if len(state["members"]) >= 2:
                    with ui.row().classes("w-full items-center gap-2 mt-1"):
                        ui.checkbox("Create Static Handoff", value=state["create_handoff"], on_change=lambda e: state.__setitem__("create_handoff", bool(e.value))).classes("text-xs")
                        ui.number("Seam (MHz)", value=state["seam_mhz"], min=0.001, step=50.0, on_change=lambda e: state.__setitem__("seam_mhz", float(e.value or 6000.0))).props("outlined dense").classes("w-32")

            def _create(evaluate_now: bool) -> None:
                try:
                    suite_obj = _build_suite_from_state()
                    ssl = session.create_new_suite(suite_obj, evaluate=evaluate_now)
                    dlg.close()
                    on_created(ssl)
                    ui.notify(f"Created SystemSuite '{ssl.suite.name}'.", type="positive")
                except Exception as exc:
                    ui.notify(f"Suite creation error: {exc}", type="negative", timeout=8000)

            with ui.row().classes("w-full justify-between items-center mt-4 pt-2 border-t border-slate-200"):
                with ui.row().classes("gap-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Create Draft Now", icon="save_as", on_click=lambda: _create(False)).props("outline dense color=indigo no-caps")
                with ui.row().classes("gap-2"):
                    if step > 1:
                        ui.button("Back", on_click=lambda: (state.__setitem__("step", step - 1), _wizard_body.refresh())).props("flat dense")
                    if step < 4:
                        ui.button("Next", icon="arrow_forward", on_click=lambda: (state.__setitem__("step", step + 1), _wizard_body.refresh())).props("unelevated color=primary dense")
                    else:
                        ui.button("Create & Evaluate Suite", icon="check", on_click=lambda: _create(True)).props("unelevated color=positive dense")

        _wizard_body()
    dlg.open()
