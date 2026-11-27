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
                                    tcs = [float(x.strip()) for x in box["corners"].split(",") if x.strip()]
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
                                                temp_c=tcs[0] if tcs else None,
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
                                ui.number("f_min (MHz)", value=box["f_lo"], on_change=lambda e: box.__setitem__("f_lo", float(e.value or 100.0))).props("outlined dense").classes("flex-1")
                                ui.number("f_max (MHz)", value=box["f_hi"], on_change=lambda e: box.__setitem__("f_hi", float(e.value or 1000.0))).props("outlined dense").classes("flex-1")
                            with ui.row().classes("w-full gap-2 mb-1.5"):
                                ui.number("RBW (kHz)", value=box["rbw_khz"], on_change=lambda e: box.__setitem__("rbw_khz", float(e.value or 1.0))).props("outlined dense").classes("flex-1")
                                ui.number("RTBW (MHz)", value=box["rtbw_mhz"], on_change=lambda e: box.__setitem__("rtbw_mhz", float(e.value or 20.0))).props("outlined dense").classes("flex-1")
                                ui.number("SNR (dB)", value=box["snr"], on_change=lambda e: box.__setitem__("snr", float(e.value or 10.0))).props("outlined dense").classes("w-24")
                            ui.number("Centered Window (MHz, 0=none)", value=box["win_mhz"], min=0.0, on_change=lambda e: box.__setitem__("win_mhz", float(e.value or 0.0))).props("outlined dense").classes("w-full mb-2")

                            def _commit() -> None:
                                try:
                                    f_lo = float(box["f_lo"]) * 1e6
                                    f_hi = float(box["f_hi"]) * 1e6
                                    c_obj = next(c for c in brief.cases if c.case_id == box["cid"])
                                    w_spec = None
                                    if float(box["win_mhz"]) > 0.0:
                                        w_spec = WindowSpec(
                                            occupied_width_hz=float(box["win_mhz"]) * 1e6,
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
                                        rbw_hz=float(box["rbw_khz"]) * 1e3,
                                        rtbw_hz=float(box["rtbw_mhz"]) * 1e6,
                                        ref_snr_db=float(box["snr"]),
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
                    def _add_req() -> None:
                        box: dict[str, Any] = {
                            "rid": f"req_{len(brief.requirements) + 1}",
                            "lbl": "New Requirement",
                            "method": "sampled_target",
                            "svc_id": svc_ids[0] if svc_ids else "",
                            "metric": "MDS",
                            "limit": -110.0,
                            "role": "governing",
                            "src_ref": "",
                            "src_txt": "",
                            "reason": "Open obligation pending verification.",
                        }
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label("Add Requirement").classes("text-sm font-bold mb-2")
                            ui.input("Requirement ID", value=box["rid"], on_change=lambda e: box.__setitem__("rid", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Label", value=box["lbl"], on_change=lambda e: box.__setitem__("lbl", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.select({"sampled_target": "Sampled MDS / SFDR3", "static_handoff": "Static Handoff", "chassis_power": "Chassis Power", "external_obligation": "External Obligation"}, value="sampled_target", label="Method", on_change=lambda e: box.__setitem__("method", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            if svc_ids:
                                ui.select(options=svc_ids, value=box["svc_id"], label="Service", on_change=lambda e: box.__setitem__("svc_id", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            with ui.row().classes("w-full gap-2 mb-1.5"):
                                ui.select({"MDS": "MDS (dBm)", "SFDR3": "SFDR3 (dB)"}, value="MDS", label="Metric", on_change=lambda e: box.__setitem__("metric", str(e.value))).props("outlined dense").classes("flex-1")
                                ui.number("Limit", value=-110.0, step=1.0, on_change=lambda e: box.__setitem__("limit", float(e.value or 0.0))).props("outlined dense").classes("flex-1")
                            ui.select({"governing": "Governing", "diagnostic": "Diagnostic"}, value="governing", label="Role", on_change=lambda e: box.__setitem__("role", str(e.value))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Source Reference", on_change=lambda e: box.__setitem__("src_ref", str(e.value or ""))).props("outlined dense").classes("w-full mb-1.5")
                            ui.input("Original Spec Text", on_change=lambda e: box.__setitem__("src_txt", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")

                            def _commit() -> None:
                                try:
                                    m = box["method"]
                                    if m == "sampled_target":
                                        req: Any = SampledTargetRequirement(
                                            requirement_id=box["rid"].strip(),
                                            label=box["lbl"].strip(),
                                            service_id=box["svc_id"],
                                            metric=box["metric"],
                                            limit=float(box["limit"]),
                                            role=box["role"],
                                            admit_estimated=True,
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    elif m == "static_handoff":
                                        req = StaticHandoffRequirement(
                                            requirement_id=box["rid"].strip(),
                                            label=box["lbl"].strip(),
                                            service_id=box["svc_id"],
                                            handoff_scope="every_change",
                                            check_kind="metric_step",
                                            metric=box["metric"],
                                            max_abs_step=abs(float(box["limit"])),
                                            role=box["role"],
                                            admit_estimated=True,
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    elif m == "chassis_power":
                                        if brief.chassis_boundary is None or not brief.cases or not brief.cases[0].conditions:
                                            raise ValueError("Chassis boundary and a case condition are required.")
                                        req = ChassisPowerRequirement(
                                            requirement_id=box["rid"].strip(),
                                            label=box["lbl"].strip(),
                                            boundary_id=brief.chassis_boundary.boundary_id,
                                            max_power_w=max(0.0, float(box["limit"])),
                                            case_condition_scopes={brief.cases[0].case_id: [brief.cases[0].conditions[0].condition_id]},
                                            role=box["role"],
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    else:
                                        req = ExternalObligationRequirement(
                                            requirement_id=box["rid"].strip(),
                                            label=box["lbl"].strip(),
                                            scope_description=box["lbl"].strip(),
                                            case_id=case_ids[0] if case_ids else None,
                                            service_id=svc_ids[0] if svc_ids else None,
                                            reason=box["reason"],
                                            role=box["role"],
                                            source_ref=box["src_ref"].strip() or None,
                                            source_text=box["src_txt"].strip() or None,
                                        )
                                    _mutate(
                                        s_slot.slot_id,
                                        lambda s: s.model_copy(update={"brief": s.brief.model_copy(update={"requirements": [*s.brief.requirements, req]})}),
                                    )
                                    dlg.close()
                                except Exception as exc:
                                    ui.notify(str(exc), type="negative")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Add", on_click=_commit).props("unelevated color=primary dense")
                        dlg.open()

                    def _import_table() -> None:
                        txt_box = {"raw": "label,metric,limit,source_ref\nWideband MDS,MDS,-110,SPEC-1\nPhase Continuity,UNKNOWN,,SPEC-2"}
                        with ui.dialog() as dlg, ui.card().classes("w-full max-w-xl p-4"):
                            ui.label("Import Spec Table (CSV / TSV)").classes("text-sm font-bold mb-1")
                            ui.label("Unambiguous MDS/SFDR3 rows map to SampledTargetRequirement; ambiguous rows stay visible as unmapped clauses.").classes("text-xs text-slate-600 mb-2")
                            ui.textarea("Paste CSV or TSV rows", value=txt_box["raw"], on_change=lambda e: txt_box.__setitem__("raw", str(e.value or ""))).props("outlined").classes("w-full mb-2")

                            def _commit_import() -> None:
                                rows = session.parse_brief_table_rows(txt_box["raw"])
                                new_reqs: list[Any] = []
                                new_clauses: list[BriefClauseDraft] = []
                                for r_idx, row in enumerate(rows):
                                    lbl = row.get("label") or f"Clause {r_idx + 1}"
                                    met = (row.get("metric") or "").upper()
                                    lim_s = row.get("limit") or ""
                                    sref = row.get("source_ref") or None
                                    if met in ("MDS", "SFDR3") and lim_s and svc_ids:
                                        try:
                                            new_reqs.append(
                                                SampledTargetRequirement(
                                                    requirement_id=f"req_imp_{uuid.uuid4().hex[:6]}",
                                                    label=lbl,
                                                    service_id=svc_ids[0],
                                                    metric=met,  # type: ignore[arg-type]
                                                    limit=float(lim_s),
                                                    admit_estimated=True,
                                                    source_ref=sref,
                                                    source_text=str(row),
                                                )
                                            )
                                            continue
                                        except Exception:
                                            pass
                                    new_clauses.append(
                                        BriefClauseDraft(
                                            clause_id=f"cl_{uuid.uuid4().hex[:6]}",
                                            source_ref=sref,
                                            raw_text=f"{lbl} ({met or 'unspecified'} {lim_s})".strip(),
                                            ambiguity_note="Requires unit, method, or scope confirmation.",
                                            status="needs_confirmation",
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
                                ui.notify(f"Imported {len(new_reqs)} requirement(s) and {len(new_clauses)} unmapped clause(s).", type="info")

                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button("Import Rows", on_click=_commit_import).props("unelevated color=primary dense")
                        dlg.open()

                    ui.button("Import Spec Table", icon="table_chart", on_click=_import_table).props("outline dense size=sm no-caps")
                    ui.button("Add Requirement", icon="add", on_click=_add_req).props("outline dense size=sm no-caps color=primary")

            for req in brief.requirements:
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1"):
                    ui.label(
                        f"{req.requirement_id}: {req.label} [{req.method}, {req.role}]"
                        + (f" · src={req.source_ref}" if req.source_ref else "")
                    ).classes("text-xs text-slate-800")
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
                    with ui.row().classes("w-full items-center justify-between border-b border-amber-100 py-1"):
                        ui.label(f"{cl.clause_id}: {cl.raw_text} ({cl.ambiguity_note or cl.status})").classes("text-xs text-amber-900")
                        with ui.row().classes("gap-1"):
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
