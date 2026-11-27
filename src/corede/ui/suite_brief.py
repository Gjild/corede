"""SystemSuite Brief Workspace — Source traceability, Cases, Conditions, Services, Requirements & Clause Import (Workflow §1).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import uuid

from nicegui import ui

from corede.engine import (
    BriefClauseDraft,
    ChassisBoundary,
    ChassisPowerRequirement,
    DerivedAllocationRef,
    ExternalObligationRequirement,
    FreqGridRange,
    FreqIntervalHz,
    OperatingCase,
    OperatingCondition,
    PhysicalRFPlane,
    SampledTargetRequirement,
    SampleGridSpec,
    Service,
    SourceDocumentRef,
    StaticHandoffRequirement,
    WindowSpec,
)
from corede.ui.form_parsing import (
    parse_required_float,
    parse_temp_corners,
    validate_freq_interval_mhz,
)
from corede.ui.toolbar import WorkbenchUIContext


def build_suite_brief_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Brief workspace and return its refresh callable."""
    session = ctx.session

    def _mutate(slot_id: str, updater: Callable[[Any], Any]) -> None:
        session.update_suite(slot_id, updater)
        ctx.on_schedule_suite_eval(slot_id)

    @ui.refreshable
    def _panel() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            ui.label("No SystemSuite open.").classes("text-sm text-slate-500 p-4")
            return
        suite = s_slot.suite
        brief = suite.brief
        plane_ids = [p.plane_id for p in brief.physical_planes]
        case_ids = [c.case_id for c in brief.cases]
        svc_ids = [s.service_id for s in brief.services]

        # 1. Project Header & Source Documents
        with ui.card().classes("w-full p-3 mb-2"):
            ui.label("Project Brief & Source Traceability").classes("text-sm font-bold text-slate-800 mb-2")
            q_in = ui.input("Engineering Question", value=brief.engineering_question or "").props("outlined dense").classes("w-full mb-2")
            with ui.row().classes("w-full gap-2 items-end flex-wrap"):
                rev_in = ui.input("Source Revision", value=brief.source_revision or "").props("outlined dense").classes("w-48")
                ui.button(
                    "Save Brief Header",
                    icon="check",
                    on_click=lambda: _mutate(
                        s_slot.slot_id,
                        lambda s: s.model_copy(
                            update={
                                "brief": s.brief.model_copy(
                                    update={
                                        "engineering_question": str(q_in.value or "").strip() or None,
                                        "source_revision": str(rev_in.value or "").strip() or None,
                                    }
                                )
                            }
                        ),
                    ),
                ).props("unelevated color=primary dense size=sm no-caps")

            # Source Docs
            with ui.row().classes("w-full items-center justify-between mt-2"):
                ui.label(f"Source Documents ({len(brief.source_documents)})").classes("text-xs font-bold text-slate-700")

                def _add_src_doc() -> None:
                    box = {"label": "", "ref": "", "rev": ""}
                    with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                        ui.label("Add Source Document Reference").classes("text-sm font-bold mb-2")
                        ui.input("Label", on_change=lambda e: box.__setitem__("label", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                        ui.input("Reference / Path / URL", on_change=lambda e: box.__setitem__("ref", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                        ui.input("Revision", on_change=lambda e: box.__setitem__("rev", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")

                        def _commit() -> None:
                            doc_ref = SourceDocumentRef(
                                doc_id=f"doc_{uuid.uuid4().hex[:6]}",
                                label=box["label"].strip() or "Source Doc",
                                ref=box["ref"].strip() or "unspecified",
                                revision=box["rev"].strip() or None,
                            )
                            _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={"brief": s.brief.model_copy(update={"source_documents": [*s.brief.source_documents, doc_ref]})}
                                ),
                            )
                            dlg.close()

                        with ui.row().classes("w-full justify-end gap-2"):
                            ui.button("Cancel", on_click=dlg.close).props("flat dense")
                            ui.button("Add", on_click=_commit).props("unelevated color=primary dense")
                    dlg.open()

                ui.button("Add Source Doc", icon="add", on_click=_add_src_doc).props("outline dense size=sm no-caps")
            for sd in brief.source_documents:
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-0.5"):
                    ui.label(f"{sd.label} — {sd.ref}" + (f" ({sd.revision})" if sd.revision else "")).classes("text-xs text-slate-700")
                    ui.button(
                        icon="delete",
                        color="negative",
                        on_click=lambda did=sd.doc_id: _mutate(
                            s_slot.slot_id,
                            lambda s: s.model_copy(
                                update={
                                    "brief": s.brief.model_copy(
                                        update={"source_documents": [x for x in s.brief.source_documents if x.doc_id != did]}
                                    )
                                }
                            ),
                        ),
                    ).props("flat dense round size=xs")

        # 2. Physical Planes & Chassis Boundary
        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label("Physical RF Reference Planes & Chassis Boundary").classes("text-sm font-bold text-slate-800")

                def _add_plane() -> None:
                    box = {"pid": f"p_{len(brief.physical_planes) + 1}", "lbl": ""}
                    with ui.dialog() as dlg, ui.card().classes("w-80 p-4"):
                        ui.label("Add Physical RF Plane").classes("text-sm font-bold mb-2")
                        ui.input("Plane ID", value=box["pid"], on_change=lambda e: box.__setitem__("pid", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                        ui.input("Label", on_change=lambda e: box.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")

                        def _commit() -> None:
                            pl = PhysicalRFPlane(plane_id=box["pid"].strip(), label=box["lbl"].strip() or box["pid"].strip())
                            _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={"brief": s.brief.model_copy(update={"physical_planes": [*s.brief.physical_planes, pl]})}
                                ),
                            )
                            dlg.close()

                        with ui.row().classes("w-full justify-end gap-2"):
                            ui.button("Cancel", on_click=dlg.close).props("flat dense")
                            ui.button("Add", on_click=_commit).props("unelevated color=primary dense")
                    dlg.open()

                ui.button("Add Plane", icon="add", on_click=_add_plane).props("outline dense size=sm no-caps")
            with ui.row().classes("gap-1.5 flex-wrap mb-1"):
                for p in brief.physical_planes:
                    ui.badge(f"{p.plane_id}: {p.label}", color="indigo").props("outline dense")
            if brief.chassis_boundary is not None:
                ui.label(f"Chassis Boundary: {brief.chassis_boundary.boundary_id} ({brief.chassis_boundary.label})").classes("text-xs text-slate-700")
            else:
                ui.button(
                    "Enable Chassis Boundary",
                    icon="bolt",
                    on_click=lambda: _mutate(
                        s_slot.slot_id,
                        lambda s: s.model_copy(
                            update={
                                "brief": s.brief.model_copy(
                                    update={"chassis_boundary": ChassisBoundary(boundary_id="b_chassis", label="Main Chassis")}
                                )
                            }
                        ),
                    ),
                ).props("outline dense size=sm no-caps")

        # 3. Operating Cases & Services
        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label(f"Operating Cases ({len(brief.cases)}) & Services ({len(brief.services)})").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("gap-1.5"):
                    def _add_case() -> None:
                        box = {
                            "cid": f"case_{len(brief.cases) + 1}",
                            "lbl": "New Operating Case",
                            "role": "required",
                            "acq": "separate_dwells",
                            "corners": "25",
                            "cond_id": "dwell_nom",
                            "cond_lbl": "Nominal Dwell",
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label("Add Operating Case").classes("text-sm font-bold mb-2")
                            ui.input("Case ID", value=box["cid"], on_change=lambda e: box.__setitem__("cid", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Label", value=box["lbl"], on_change=lambda e: box.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select({"required": "Required", "exploratory": "Exploratory"}, value="required", label="Role", on_change=lambda e: box.__setitem__("role", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select({"separate_dwells": "Separate Dwells", "simultaneous_independent": "Simultaneous Independent"}, value="separate_dwells", label="Acquisition", on_change=lambda e: box.__setitem__("acq", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Temp Corners (°C)", value=box["corners"], on_change=lambda e: box.__setitem__("corners", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Condition ID", value=box["cond_id"], on_change=lambda e: box.__setitem__("cond_id", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")

                            def _commit() -> None:
                                try:
                                    tcs, err_tc = parse_temp_corners(box["corners"])
                                    if err_tc or not tcs:
                                        raise ValueError(err_tc or "Invalid temperature corners.")
                                    oc = OperatingCase(
                                        case_id=box["cid"].strip(),
                                        label=box["lbl"].strip() or box["cid"].strip(),
                                        role=box["role"],  # type: ignore[arg-type]
                                        acquisition_mode=box["acq"],  # type: ignore[arg-type]
                                        sampled_temp_corners_c=tcs,
                                        conditions=[
                                            OperatingCondition(
                                                condition_id=box["cond_id"].strip(),
                                                label=box["cond_lbl"],
                                                temp_c=tcs[0],
                                            )
                                        ],
                                    )
                                    _mutate(
                                        s_slot.slot_id,
                                        lambda s: s.model_copy(update={"brief": s.brief.model_copy(update={"cases": [*s.brief.cases, oc]})}),
                                    )
                                    dlg.close()
                                except Exception as exc:
                                    ui.notify(str(exc), type="negative")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Add Case", on_click=_commit).props("unelevated color=primary dense")
                        dlg.open()

                    def _add_service() -> None:
                        if not case_ids or not plane_ids:
                            ui.notify("Create at least one Case and one Physical Plane first.", type="warning")
                            return
                        box: dict[str, Any] = {
                            "sid": f"svc_{len(brief.services) + 1}",
                            "cid": case_ids[0],
                            "lbl": "New Service",
                            "plane": plane_ids[0],
                            "f_lo": 2000.0,
                            "f_hi": 6000.0,
                            "rbw_khz": 1.0,
                            "rtbw_mhz": 20.0,
                            "snr": 10.0,
                            "win_mhz": 0.0,
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label("Add Required Service").classes("text-sm font-bold mb-2")
                            ui.input("Service ID", value=box["sid"], on_change=lambda e: box.__setitem__("sid", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Label", value=box["lbl"], on_change=lambda e: box.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select(options=case_ids, value=box["cid"], label="Case", on_change=lambda e: box.__setitem__("cid", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select(options=plane_ids, value=box["plane"], label="Required Plane", on_change=lambda e: box.__setitem__("plane", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            with ui.row().classes("w-full gap-2 mb-1.5"):
                                ui.number("f_min (MHz)", value=box["f_lo"], on_change=lambda e: box.__setitem__("f_lo", e.value)).props("outlined dense").classes("flex-1")
                                ui.number("f_max (MHz)", value=box["f_hi"], on_change=lambda e: box.__setitem__("f_hi", e.value)).props("outlined dense").classes("flex-1")
                            with ui.row().classes("w-full gap-2 mb-1.5"):
                                ui.number("RBW (kHz)", value=box["rbw_khz"], on_change=lambda e: box.__setitem__("rbw_khz", e.value)).props("outlined dense").classes("flex-1")
                                ui.number("RTBW (MHz)", value=box["rtbw_mhz"], on_change=lambda e: box.__setitem__("rtbw_mhz", e.value)).props("outlined dense").classes("flex-1")
                                ui.number("SNR (dB)", value=box["snr"], on_change=lambda e: box.__setitem__("snr", e.value)).props("outlined dense").classes("w-24")
                            ui.number("Centered Window (MHz, 0=none)", value=box["win_mhz"], min=0.0, on_change=lambda e: box.__setitem__("win_mhz", e.value)).props("outlined dense").classes("w-full mb-2")

                            def _commit() -> None:
                                try:
                                    iv_pair, err_iv = validate_freq_interval_mhz(box["f_lo"], box["f_hi"], "Service Band")
                                    if err_iv or iv_pair is None:
                                        raise ValueError(err_iv or "Invalid frequency range.")
                                    rbw_v, err_rbw = parse_required_float(box["rbw_khz"], "RBW (kHz)", gt=0.0)
                                    rtbw_v, err_rtbw = parse_required_float(box["rtbw_mhz"], "RTBW (MHz)", gt=0.0)
                                    snr_v, err_snr = parse_required_float(box["snr"], "SNR (dB)")
                                    win_v, err_win = parse_required_float(box["win_mhz"], "Window (MHz)", ge=0.0)
                                    for em in (err_rbw, err_rtbw, err_snr, err_win):
                                        if em:
                                            raise ValueError(em)
                                    assert rbw_v is not None and rtbw_v is not None and snr_v is not None and win_v is not None
                                    f_lo = iv_pair[0] * 1e6
                                    f_hi = iv_pair[1] * 1e6
                                    c_obj = next(c for c in brief.cases if c.case_id == box["cid"])
                                    w_spec = None
                                    if win_v > 0.0:
                                        w_spec = WindowSpec(
                                            occupied_width_hz=win_v * 1e6,
                                            acceptance_criterion="centered_flatness",
                                            required_condition_ids=[cd.condition_id for cd in c_obj.conditions[:1]],
                                        )
                                    svc = Service(
                                        service_id=box["sid"].strip(),
                                        case_id=box["cid"],
                                        label=box["lbl"].strip() or box["sid"].strip(),
                                        required_intervals_hz=[FreqIntervalHz(f_min_hz=f_lo, f_max_hz=f_hi)],
                                        required_plane_id=box["plane"],
                                        sample_grid=SampleGridSpec(ranges=[FreqGridRange(f_min_hz=f_lo, f_max_hz=f_hi, n_points=11)]),
                                        rbw_hz=rbw_v * 1e3,
                                        rtbw_hz=rtbw_v * 1e6,
                                        ref_snr_db=snr_v,
                                        window_spec=w_spec,
                                    )
                                    _mutate(
                                        s_slot.slot_id,
                                        lambda s: s.model_copy(update={"brief": s.brief.model_copy(update={"services": [*s.brief.services, svc]})}),
                                    )
                                    dlg.close()
                                except Exception as exc:
                                    ui.notify(str(exc), type="negative")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Add Service", on_click=_commit).props("unelevated color=primary dense")
                        dlg.open()

                    ui.button("Add Case", icon="add", on_click=_add_case).props("outline dense size=sm no-caps")
                    ui.button("Add Service", icon="add", on_click=_add_service).props("outline dense size=sm no-caps color=primary")

            for c in brief.cases:
                ui.label(
                    f"Case {c.case_id}: {c.label} · {c.role} · {c.acquisition_mode} · Corners={c.sampled_temp_corners_c}°C · Conditions={[cd.condition_id for cd in c.conditions]}"
                ).classes("text-xs text-slate-700")
            for sv in brief.services:
                ivs = ", ".join(f"{iv.f_min_hz/1e6:g}–{iv.f_max_hz/1e6:g} MHz" for iv in sv.required_intervals_hz)
                ui.label(
                    f"Service {sv.service_id} (Case {sv.case_id}): {sv.label} · {ivs} · plane={sv.required_plane_id} · "
                    f"RBW={sv.rbw_hz/1e3 if sv.rbw_hz else '?'}kHz · RTBW={sv.rtbw_hz/1e6 if sv.rtbw_hz else '?'}MHz"
                ).classes("text-xs text-slate-600 ml-2")

        # 4. Requirements & Paste CSV/TSV Clause Importer
        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label(f"Requirements & Obligations ({len(brief.requirements)})").classes("text-sm font-bold text-slate-800")
                with ui.row().classes("gap-1.5"):
                    def _open_req_dialog(
                        existing_req: Any | None = None,
                        *,
                        prefill_clause: BriefClauseDraft | None = None,
                    ) -> None:
                        all_scope_keys: dict[str, str] = {}
                        for c in brief.cases:
                            for cd in c.conditions:
                                all_scope_keys[f"{c.case_id}|{cd.condition_id}"] = f"{c.case_id} : {cd.condition_id}"

                        init_scopes: list[str] = []
                        if existing_req is not None and getattr(existing_req, "method", None) == "chassis_power":
                            for ck, cids in existing_req.case_condition_scopes.items():
                                for cid in cids:
                                    init_scopes.append(f"{ck}|{cid}")
                        elif all_scope_keys:
                            init_scopes = list(all_scope_keys.keys())

                        box: dict[str, Any] = {
                            "rid": (
                                existing_req.requirement_id
                                if existing_req is not None
                                else (
                                    f"req_{prefill_clause.clause_id}"
                                    if prefill_clause is not None
                                    else f"req_{len(brief.requirements) + 1}"
                                )
                            ),
                            "lbl": (
                                existing_req.label
                                if existing_req is not None
                                else (prefill_clause.raw_text[:60] if prefill_clause is not None else "New Requirement")
                            ),
                            "method": existing_req.method if existing_req is not None else "sampled_target",
                            "svc_id": (
                                getattr(existing_req, "service_id", None)
                                or (prefill_clause.proposed_service_id if prefill_clause else None)
                                or (svc_ids[0] if svc_ids else "")
                            ),
                            "case_id": getattr(existing_req, "case_id", None) or (case_ids[0] if case_ids else ""),
                            "metric": getattr(existing_req, "metric", "MDS"),
                            "limit": (
                                getattr(existing_req, "limit", None)
                                if getattr(existing_req, "limit", None) is not None
                                else (
                                    getattr(existing_req, "max_abs_step", None)
                                    if getattr(existing_req, "max_abs_step", None) is not None
                                    else (
                                        getattr(existing_req, "max_power_w", -110.0)
                                        if existing_req is not None
                                        else -110.0
                                    )
                                )
                            ),
                            "handoff_scope": getattr(existing_req, "handoff_scope", "every_change"),
                            "seam_mhz": (
                                existing_req.seam_freq_hz / 1e6
                                if getattr(existing_req, "seam_freq_hz", None) is not None
                                else 6000.0
                            ),
                            "power_scopes": init_scopes,
                            "measured_only": bool(getattr(existing_req, "measured_only", False)),
                            "admit_estimated": bool(getattr(existing_req, "admit_estimated", False)),
                            "role": existing_req.role if existing_req is not None else "governing",
                            "src_ref": (
                                existing_req.source_ref or ""
                                if existing_req is not None
                                else (prefill_clause.source_ref or "" if prefill_clause is not None else "")
                            ),
                            "src_txt": (
                                existing_req.source_text or ""
                                if existing_req is not None
                                else (prefill_clause.raw_text if prefill_clause is not None else "")
                            ),
                            "reason": (
                                getattr(existing_req, "reason", None)
                                or (prefill_clause.ambiguity_note if prefill_clause else None)
                                or "Open obligation pending verification."
                            ),
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
                            ui.label(
                                f"Edit Requirement: {existing_req.requirement_id}"
                                if existing_req is not None
                                else "Add Requirement"
                            ).classes("text-sm font-bold mb-2")
                            err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                            ui.input("Requirement ID", value=box["rid"], on_change=lambda e: box.__setitem__("rid", str(e.value or ""))).props("outlined dense" + (" readonly" if existing_req else "")).classes("w-full mb-1.5")
                            ui.input("Label", value=box["lbl"], on_change=lambda e: box.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")

                            @ui.refreshable
                            def _method_fields() -> None:
                                m = box["method"]
                                if m in ("sampled_target", "static_handoff"):
                                    if svc_ids:
                                        ui.select(options=svc_ids, value=box["svc_id"] if box["svc_id"] in svc_ids else svc_ids[0], label="Service", on_change=lambda e: box.__setitem__("svc_id", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                                    with ui.row().classes("w-full gap-2 mb-1.5"):
                                        ui.select(options={"MDS": "MDS (dBm)", "SFDR3": "SFDR3 (dB)"}, value=box["metric"], label="Metric", on_change=lambda e: box.__setitem__("metric", str(e.value))).props("outlined dense").classes("flex-1")
                                        ui.number("Limit / Max Step", value=box["limit"], step=1.0, on_change=lambda e: box.__setitem__("limit", e.value)).props("outlined dense").classes("flex-1")
                                    if m == "static_handoff":
                                        with ui.row().classes("w-full gap-2 mb-1.5"):
                                            ui.select(options={"every_change": "Every Change", "exact_center": "Exact Center"}, value=box["handoff_scope"], label="Handoff Scope", on_change=lambda e: (box.__setitem__("handoff_scope", str(e.value)), _method_fields.refresh())).props("outlined dense").classes("flex-1")
                                            if box["handoff_scope"] == "exact_center":
                                                ui.number("Seam (MHz)", value=box["seam_mhz"], min=0.001, step=50.0, on_change=lambda e: box.__setitem__("seam_mhz", e.value)).props("outlined dense").classes("flex-1")
                                    ui.checkbox("Admit estimated inputs", value=box["admit_estimated"], on_change=lambda e: box.__setitem__("admit_estimated", bool(e.value))).classes("text-xs mb-1")
                                elif m == "chassis_power":
                                    ui.number("Max Power (W)", value=box["limit"], min=0.0, step=1.0, on_change=lambda e: box.__setitem__("limit", e.value)).props("outlined dense").classes("w-full mb-1.5")
                                    if all_scope_keys:
                                        ui.select(options=all_scope_keys, value=box["power_scopes"], multiple=True, label="Required Case : Condition Scopes", on_change=lambda e: box.__setitem__("power_scopes", list(e.value or []))).props("outlined dense").classes("w-full mb-1.5")
                                    ui.checkbox("Measured only", value=box["measured_only"], on_change=lambda e: box.__setitem__("measured_only", bool(e.value))).classes("text-xs mb-1")
                                else:
                                    with ui.row().classes("w-full gap-2 mb-1.5"):
                                        if case_ids:
                                            ui.select(options={"": "(any/system)", **{c: c for c in case_ids}}, value=box["case_id"], label="Case", on_change=lambda e: box.__setitem__("case_id", str(e.value or ""))).props("outlined dense").classes("flex-1")
                                        if svc_ids:
                                            ui.select(options={"": "(any/system)", **{s: s for s in svc_ids}}, value=box["svc_id"], label="Service", on_change=lambda e: box.__setitem__("svc_id", str(e.value or ""))).props("outlined dense").classes("flex-1")
                                    ui.input("Open Reason", value=box["reason"], on_change=lambda e: box.__setitem__("reason", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")

                            ui.select(
                                options={
                                    "sampled_target": "Sampled MDS / SFDR3",
                                    "static_handoff": "Static Handoff",
                                    "chassis_power": "Chassis Power",
                                    "external_obligation": "External Obligation",
                                },
                                value=box["method"],
                                label="Method",
                                on_change=lambda e: (box.__setitem__("method", str(e.value)), _method_fields.refresh()),
                            ).props("outlined dense").classes("w-full mb-1.5")
                            _method_fields()
                            ui.select({"governing": "Governing", "diagnostic": "Diagnostic"}, value=box["role"], label="Role", on_change=lambda e: box.__setitem__("role", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Source Reference", value=box["src_ref"], on_change=lambda e: box.__setitem__("src_ref", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.textarea("Original Spec Text (verbatim)", value=box["src_txt"], on_change=lambda e: box.__setitem__("src_txt", str(e.value or ""))).props("outlined rows=2").classes("w-full mb-2")

                            def _commit() -> None:
                                err_lbl.classes(add="hidden")
                                try:
                                    rid = box["rid"].strip()
                                    if not rid:
                                        raise ValueError("Requirement ID is required.")
                                    if existing_req is None and any(r.requirement_id == rid for r in brief.requirements):
                                        raise ValueError(f"Requirement ID '{rid}' already exists.")
                                    m = box["method"]
                                    if m == "sampled_target":
                                        lim_v, err_l = parse_required_float(box["limit"], "Limit")
                                        if err_l or lim_v is None:
                                            raise ValueError(err_l or "Limit is required.")
                                        req: Any = SampledTargetRequirement(
                                            requirement_id=rid,
                                            label=box["lbl"].strip() or rid,
                                            service_id=box["svc_id"],
                                            metric=box["metric"],
                                            limit=lim_v,
                                            role=box["role"],
                                            admit_estimated=bool(box["admit_estimated"]),
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    elif m == "static_handoff":
                                        lim_v, err_l = parse_required_float(box["limit"], "Max Abs Step", ge=0.0)
                                        if err_l or lim_v is None:
                                            raise ValueError(err_l or "Max Abs Step is required.")
                                        seam_hz = None
                                        if box["handoff_scope"] == "exact_center":
                                            sm_v, err_sm = parse_required_float(box["seam_mhz"], "Seam (MHz)", gt=0.0)
                                            if err_sm or sm_v is None:
                                                raise ValueError(err_sm or "Seam frequency is required.")
                                            seam_hz = sm_v * 1e6
                                        req = StaticHandoffRequirement(
                                            requirement_id=rid,
                                            label=box["lbl"].strip() or rid,
                                            service_id=box["svc_id"],
                                            handoff_scope=box["handoff_scope"],
                                            seam_freq_hz=seam_hz,
                                            check_kind="metric_step",
                                            metric=box["metric"],
                                            max_abs_step=lim_v,
                                            role=box["role"],
                                            admit_estimated=bool(box["admit_estimated"]),
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    elif m == "chassis_power":
                                        if brief.chassis_boundary is None:
                                            raise ValueError("Chassis boundary is required.")
                                        lim_v, err_l = parse_required_float(box["limit"], "Max Power (W)", ge=0.0)
                                        if err_l or lim_v is None:
                                            raise ValueError(err_l or "Max Power is required.")
                                        cc_scopes: dict[str, list[str]] = {}
                                        for sk in box["power_scopes"]:
                                            if "|" in sk:
                                                ck, cid = sk.split("|", 1)
                                                cc_scopes.setdefault(ck, []).append(cid)
                                        if not cc_scopes:
                                            raise ValueError("Select at least one Case : Condition scope for chassis power.")
                                        req = ChassisPowerRequirement(
                                            requirement_id=rid,
                                            label=box["lbl"].strip() or rid,
                                            boundary_id=brief.chassis_boundary.boundary_id,
                                            max_power_w=lim_v,
                                            case_condition_scopes=cc_scopes,
                                            measured_only=bool(box["measured_only"]),
                                            role=box["role"],
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    else:
                                        req = ExternalObligationRequirement(
                                            requirement_id=rid,
                                            label=box["lbl"].strip() or rid,
                                            scope_description=box["src_txt"].strip() or box["lbl"].strip() or rid,
                                            case_id=box["case_id"] or None,
                                            service_id=box["svc_id"] or None,
                                            reason=box["reason"].strip() or "Open external obligation.",
                                            role=box["role"],
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    _mutate(
                                        s_slot.slot_id,
                                        lambda s: s.model_copy(
                                            update={
                                                "brief": s.brief.model_copy(
                                                    update={
                                                        "requirements": (
                                                            [req if r.requirement_id == rid else r for r in s.brief.requirements]
                                                            if existing_req is not None
                                                            else [*s.brief.requirements, req]
                                                        ),
                                                        "unmapped_clauses": (
                                                            [c for c in s.brief.unmapped_clauses if c.clause_id != prefill_clause.clause_id]
                                                            if prefill_clause is not None
                                                            else s.brief.unmapped_clauses
                                                        ),
                                                    }
                                                )
                                            }
                                        ),
                                    )
                                    dlg.close()
                                except Exception as exc:
                                    err_lbl.set_text(str(exc))
                                    err_lbl.classes(remove="hidden")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Save Requirement", on_click=_commit).props("unelevated color=primary dense")
                        dlg.open()

                    def _import_table() -> None:
                        imp_state: dict[str, Any] = {
                            "raw": "label,metric,limit,service,source_ref,raw_text\nWideband MDS,MDS,-110,svc_1,SPEC-1,Wideband MDS <= -110 dBm\nPhase Continuity,PHASE_CONT,4 deg at +70 C,svc_1,SPEC-2,4 deg max phase continuity at +70 C",
                            "preview": [],
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-full max-w-3xl p-4"):
                            ui.label("Import Spec Table (CSV / TSV) — Preview & Confirm").classes("text-sm font-bold mb-1")
                            ui.label(
                                "Parsed clauses are previewed before governing. Unconfirmed or ambiguous rows are preserved verbatim as Unmapped Clauses."
                            ).classes("text-xs text-slate-600 mb-2")
                            ui.textarea("Paste CSV or TSV rows", value=imp_state["raw"], on_change=lambda e: imp_state.__setitem__("raw", str(e.value or ""))).props("outlined rows=4").classes("w-full mb-2")

                            @ui.refreshable
                            def _preview_list() -> None:
                                items = imp_state["preview"]
                                if not items:
                                    ui.label("Click 'Parse & Preview' to inspect clauses before importing.").classes("text-xs text-slate-500")
                                    return
                                for idx, item in enumerate(items):
                                    with ui.card().classes("w-full p-2 border border-slate-200 bg-slate-50 mb-1.5"):
                                        ui.label(
                                            f"Row {idx + 1}: {item['raw_text']}"
                                            + (f" (src={item['source_ref']})" if item["source_ref"] else "")
                                        ).classes("text-xs font-semibold text-slate-900")
                                        with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1"):
                                            ui.select(
                                                options={
                                                    "unmapped": "Keep as Unmapped Clause",
                                                    "sampled_target": "Sampled Target",
                                                    "external_obligation": "External Obligation",
                                                },
                                                value=item["target_kind"],
                                                label="Target",
                                                on_change=lambda e, it=item: it.__setitem__("target_kind", str(e.value)),
                                            ).props("outlined dense").classes("w-44")
                                            if svc_ids:
                                                ui.select(
                                                    options=svc_ids,
                                                    value=item["service_id"] if item["service_id"] in svc_ids else svc_ids[0],
                                                    label="Service",
                                                    on_change=lambda e, it=item: it.__setitem__("service_id", str(e.value)),
                                                ).props("outlined dense").classes("w-36")
                                            ui.select(
                                                options={"governing": "Governing", "diagnostic": "Diagnostic"},
                                                value=item["role"],
                                                label="Role",
                                                on_change=lambda e, it=item: it.__setitem__("role", str(e.value)),
                                            ).props("outlined dense").classes("w-32")
                                            ui.checkbox(
                                                "Admit estimated",
                                                value=item["admit_estimated"],
                                                on_change=lambda e, it=item: it.__setitem__("admit_estimated", bool(e.value)),
                                            ).classes("text-xs")
                                            ui.checkbox(
                                                "Confirm to Govern",
                                                value=item["confirmed"],
                                                on_change=lambda e, it=item: it.__setitem__("confirmed", bool(e.value)),
                                            ).classes("text-xs font-semibold")

                            def _parse_preview() -> None:
                                rows = session.parse_brief_table_rows(imp_state["raw"])
                                pre: list[dict[str, Any]] = []
                                for r_idx, row in enumerate(rows):
                                    clean_row = {str(k): str(v) for k, v in row.items() if k is not None and v is not None}
                                    lbl = clean_row.get("label") or clean_row.get("requirement") or f"Clause {r_idx + 1}"
                                    met = (clean_row.get("metric") or "").strip().upper()
                                    lim_s = (clean_row.get("limit") or "").strip()
                                    sref = (clean_row.get("source_ref") or clean_row.get("source") or "").strip() or None
                                    svc_hint = (clean_row.get("service") or clean_row.get("service_id") or "").strip() or None
                                    raw_txt = (clean_row.get("raw_text") or "").strip() or " | ".join(
                                        f"{k}={v}" for k, v in clean_row.items() if v != ""
                                    )
                                    can_sample = False
                                    lim_val = None
                                    if met in ("MDS", "SFDR3") and lim_s:
                                        lv, err_lv = parse_required_float(lim_s, "limit")
                                        if err_lv is None and lv is not None:
                                            can_sample = True
                                            lim_val = lv
                                    pre.append(
                                        {
                                            "label": lbl,
                                            "metric": met,
                                            "limit_val": lim_val,
                                            "limit_str": lim_s,
                                            "source_ref": sref,
                                            "service_id": svc_hint if svc_hint in svc_ids else (svc_ids[0] if svc_ids else ""),
                                            "proposed_service_id": svc_hint,
                                            "raw_text": raw_txt or lbl,
                                            "raw_fields": clean_row,
                                            "target_kind": "sampled_target" if can_sample else "unmapped",
                                            "role": "governing",
                                            "admit_estimated": False,
                                            "confirmed": False,
                                        }
                                    )
                                imp_state["preview"] = pre
                                _preview_list.refresh()

                            _parse_preview()
                            _preview_list()

                            def _commit_import() -> None:
                                new_reqs: list[Any] = []
                                new_clauses: list[BriefClauseDraft] = []
                                for item in imp_state["preview"]:
                                    if item["confirmed"] and item["target_kind"] == "sampled_target" and item["limit_val"] is not None and item["service_id"]:
                                        new_reqs.append(
                                            SampledTargetRequirement(
                                                requirement_id=f"req_imp_{uuid.uuid4().hex[:6]}",
                                                label=item["label"],
                                                service_id=item["service_id"],
                                                metric=item["metric"],  # type: ignore[arg-type]
                                                limit=float(item["limit_val"]),
                                                role=item["role"],
                                                admit_estimated=bool(item["admit_estimated"]),
                                                source_ref=item["source_ref"],
                                                source_text=item["raw_text"],
                                            )
                                        )
                                    elif item["confirmed"] and item["target_kind"] == "external_obligation":
                                        new_reqs.append(
                                            ExternalObligationRequirement(
                                                requirement_id=f"req_imp_{uuid.uuid4().hex[:6]}",
                                                label=item["label"][:80],
                                                scope_description=item["raw_text"],
                                                service_id=item["service_id"] or None,
                                                role=item["role"],
                                                reason="Imported external obligation.",
                                                source_ref=item["source_ref"],
                                                source_text=item["raw_text"],
                                            )
                                        )
                                    else:
                                        new_clauses.append(
                                            BriefClauseDraft(
                                                clause_id=f"cl_{uuid.uuid4().hex[:6]}",
                                                source_ref=item["source_ref"],
                                                raw_text=item["raw_text"],
                                                proposed_method=item["metric"] or None,
                                                proposed_service_id=item["proposed_service_id"] or item["service_id"] or None,
                                                ambiguity_note="Requires unit, method, scope, or engineer confirmation.",
                                                status="needs_confirmation",
                                                raw_fields=item["raw_fields"],
                                            )
                                        )
                                _mutate(
                                    s_slot.slot_id,
                                    lambda s: s.model_copy(
                                        update={
                                            "brief": s.brief.model_copy(
                                                update={
                                                    "requirements": [*s.brief.requirements, *new_reqs],
                                                    "unmapped_clauses": [*s.brief.unmapped_clauses, *new_clauses],
                                                }
                                            )
                                        }
                                    ),
                                )
                                dlg.close()
                                ui.notify(f"Imported {len(new_reqs)} confirmed requirement(s) and {len(new_clauses)} unmapped clause(s).", type="info")

                            with ui.row().classes("w-full justify-between items-center mt-2"):
                                ui.button("Parse & Preview", icon="preview", on_click=_parse_preview).props("outline dense size=sm no-caps")
                                with ui.row().classes("gap-2"):
                                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                    ui.button("Import Rows", on_click=_commit_import).props("unelevated color=primary dense")
                        dlg.open()

                    ui.button("Import Spec Table", icon="table_chart", on_click=_import_table).props("outline dense size=sm no-caps")
                    ui.button("Add Requirement", icon="add", on_click=lambda: _open_req_dialog(None)).props("outline dense size=sm no-caps color=primary")

            for req in brief.requirements:
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1"):
                    ui.label(
                        f"{req.requirement_id}: {req.label} [{req.method}, {req.role}]"
                        + (f" · src={req.source_ref}" if req.source_ref else "")
                    ).classes("text-xs text-slate-800")
                    with ui.row().classes("gap-1"):
                        ui.button("Edit", on_click=lambda r_obj=req: _open_req_dialog(r_obj)).props("flat dense size=sm no-caps")
                        ui.button(
                            icon="delete",
                            color="negative",
                            on_click=lambda rid=req.requirement_id: _mutate(
                                s_slot.slot_id,
                                lambda s: s.model_copy(
                                    update={
                                        "brief": s.brief.model_copy(
                                            update={"requirements": [x for x in s.brief.requirements if x.requirement_id != rid]}
                                        )
                                    }
                                ),
                            ),
                        ).props("flat dense round size=xs")

            if brief.unmapped_clauses:
                ui.label(f"Unmapped / Ambiguous Clauses ({len(brief.unmapped_clauses)})").classes("text-xs font-bold text-amber-900 mt-2")
                for cl in brief.unmapped_clauses:
                    with ui.row().classes("w-full items-center justify-between border-b border-amber-100 py-1 flex-wrap gap-2"):
                        ui.label(
                            f"{cl.clause_id}: {cl.raw_text}"
                            + (f" [svc={cl.proposed_service_id}]" if cl.proposed_service_id else "")
                            + (f" [src={cl.source_ref}]" if cl.source_ref else "")
                            + f" ({cl.ambiguity_note or cl.status})"
                        ).classes("text-xs text-amber-900")
                        with ui.row().classes("gap-1"):
                            ui.button(
                                "Promote...",
                                on_click=lambda c_obj=cl: _open_req_dialog(None, prefill_clause=c_obj),
                            ).props("flat dense size=sm no-caps color=primary")
                            ui.button(
                                "Convert to External Obligation",
                                on_click=lambda c_obj=cl: _mutate(
                                    s_slot.slot_id,
                                    lambda s: s.model_copy(
                                        update={
                                            "brief": s.brief.model_copy(
                                                update={
                                                    "requirements": [
                                                        *s.brief.requirements,
                                                        ExternalObligationRequirement(
                                                            requirement_id=f"req_{c_obj.clause_id}",
                                                            label=c_obj.raw_text[:80],
                                                            scope_description=c_obj.raw_text,
                                                            service_id=c_obj.proposed_service_id if c_obj.proposed_service_id in svc_ids else None,
                                                            reason=c_obj.ambiguity_note or "Converted from unmapped brief clause.",
                                                            source_ref=c_obj.source_ref,
                                                            source_text=c_obj.raw_text,
                                                        ),
                                                    ],
                                                    "unmapped_clauses": [x for x in s.brief.unmapped_clauses if x.clause_id != c_obj.clause_id],
                                                }
                                            )
                                        }
                                    ),
                                ),
                            ).props("flat dense size=sm no-caps color=primary")
                            ui.button(
                                icon="delete",
                                color="negative",
                                on_click=lambda cid=cl.clause_id: _mutate(
                                    s_slot.slot_id,
                                    lambda s: s.model_copy(
                                        update={
                                            "brief": s.brief.model_copy(
                                                update={"unmapped_clauses": [x for x in s.brief.unmapped_clauses if x.clause_id != cid]}
                                            )
                                        }
                                    ),
                                ),
                            ).props("flat dense round size=xs")

        # 5. Derived Engineering Allocations
        with ui.card().classes("w-full p-3"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label(f"Derived Receiver Allocations ({len(brief.derived_allocations)})").classes("text-sm font-bold text-slate-800")
                if brief.requirements:
                    def _add_derived() -> None:
                        req0 = brief.requirements[0]
                        da = DerivedAllocationRef(
                            allocation_ref_id=f"da_{uuid.uuid4().hex[:6]}",
                            parent_requirement_id=req0.requirement_id,
                            target_definition_id=suite.designs[0].definition_id if suite.designs else None,
                            target_metric="NF_IEEE",
                            allocated_limit=5.0,
                            unit="dB",
                            rationale="Derived front-end noise figure allocation.",
                        )
                        _mutate(
                            s_slot.slot_id,
                            lambda s: s.model_copy(
                                update={"brief": s.brief.model_copy(update={"derived_allocations": [*s.brief.derived_allocations, da]})}
                            ),
                        )

                    ui.button("Add Derived Allocation", icon="add", on_click=_add_derived).props("outline dense size=sm no-caps")
            for da in brief.derived_allocations:
                ui.label(
                    f"{da.allocation_ref_id}: {da.target_metric} ({da.allocated_limit} {da.unit or ''}) -> parent {da.parent_requirement_id}"
                ).classes("text-xs text-slate-700")

    _panel()
    return _panel.refresh
