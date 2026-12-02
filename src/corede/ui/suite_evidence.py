"""SystemSuite Evidence & Repair Editors (Power entries, Window observations, Joint acquisitions, Assets, Attachments) (UX-08).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.engine``.
Every new observation starts unasserted (no fabricated values, origins, or citations);
incomplete drafts may be saved for repair but never govern until completed with provenance.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
import uuid

from nicegui import ui

from corede.engine import (
    ChassisPowerEntry,
    FreqIntervalHz,
    JointAcquisitionDeclaration,
    SharedResource,
    WindowObservation,
    SuiteComplianceRow,
    compute_joint_acquisition_basis_revision,
    compute_power_basis_revision,
    compute_window_basis_revision,
)
from corede.engine.suite_eval import centered_window_support, power_entry_bounds
from corede.render.suite_presentation import frequency_mhz, window_interval_label
from corede.ui.suite_brief_editors import format_mhz_intervals, parse_mhz_intervals
from corede.ui.suite_route_ui import route_control_anchor
from corede.ui.form_parsing import parse_optional_float, validate_freq_interval_mhz
from corede.ui.toolbar import WorkbenchUIContext

_ORIGIN_OPTIONS: dict[str, str] = {
    "unknown": "Unknown / Unset (incomplete)",
    "measured": "Measured",
    "modeled": "Modeled",
    "engineering_judgment": "Engineering Judgment",
    "synthetic": "Synthetic (test-only)",
}


@dataclass(frozen=True)
class WindowEvidenceTask:
    instance_id: str
    interface_id: str
    condition_id: str
    center_hz: float
    side: str


def _resolve_edit_basis(
    existing: Any | None,
    *,
    is_complete: bool,
    resubmit_new: bool,
    missing: Sequence[str],
) -> tuple[str | None, str | None, str | None, bool]:
    """Return (basis_revision, revalidation_note, recorded_at, auto_compute_basis) for evidence edits."""
    has_prior = existing is not None and getattr(existing, "basis_revision", None) is not None
    if has_prior and not resubmit_new:
        return (
            existing.basis_revision,
            existing.revalidation_note,
            existing.recorded_at,
            False,
        )
    if has_prior and resubmit_new:
        if not is_complete:
            raise ValueError(
                f"Cannot submit as a new observation while required fields are missing: {', '.join(missing)}."
            )
        return None, None, None, True
    return None, None, None, is_complete


def build_suite_evidence_panel(
    ctx: WorkbenchUIContext,
    *,
    on_mutated: Callable[[str], None],
) -> tuple[Callable[[], None], Callable[[SuiteComplianceRow, WindowEvidenceTask | None], None]]:
    """Build evidence editors with direct entry points for findings."""
    session = ctx.session
    editors: dict[str, Callable[[SuiteComplianceRow], None]] = {}
    scoped_window_editor: Callable[[SuiteComplianceRow, WindowEvidenceTask], None] | None = None

    def open_for_finding(row: SuiteComplianceRow, task: WindowEvidenceTask | None = None) -> None:
        if task is not None and scoped_window_editor is not None:
            scoped_window_editor(row, task)
            return
        editor = editors.get(row.method)
        if editor:
            editor(row)


    @ui.refreshable
    def _panel() -> None:
        nonlocal scoped_window_editor
        editors.clear()
        scoped_window_editor = None
        s_slot = session.active_suite_slot
        if s_slot is None:
            return
        suite = s_slot.suite
        boundary_id = suite.brief.chassis_boundary.boundary_id if suite.brief.chassis_boundary else "b_chassis"
        cfg_ids = [c.config_id for c in suite.configurations]
        cond_ids = [cd.condition_id for c in suite.brief.cases for cd in c.conditions]
        cases = {case.case_id: case for case in suite.brief.cases}
        assigned = {assignment.case_id: assignment.config_id for assignment in suite.case_assignments}
        ledger = {
            entry["id"]: entry for entry in s_slot.last_record.observation_ledger
        } if s_slot.last_record and not s_slot.result_stale else {}

        def _show_admission(entry_id: str, origin: str) -> None:
            entry = ledger.get(entry_id, {})
            if reason := entry.get("rejection_reason"):
                ui.label(f"No governing credit · {reason}").classes("text-xs text-amber-900")
            elif origin in ("synthetic", "unknown"):
                ui.label(f"No governing credit · {origin} origin").classes("text-xs text-amber-900")
            elif entry.get("used_by_rows"):
                ui.label("Referenced in current evaluation").classes("text-xs text-slate-600")

        def _condition_options(case_id: str | None) -> dict[str, str]:
            if case_id not in cases:
                return {cid: f"{cid} (legacy label)" for cid in cond_ids}
            return {
                condition.condition_id: (
                    f"{condition.label} ({condition.condition_id})"
                    + (f" · {condition.temp_c:g} °C" if condition.temp_c is not None else "")
                    + (f" · {condition.supply_v:g} V" if condition.supply_v is not None else "")
                )
                for condition in cases[case_id].conditions
            }

        def _scope_label(case_id: str | None, config_id: str, condition_ids: list[str]) -> str:
            case_label = cases[case_id].label if case_id in cases else "Legacy case scope"
            options = _condition_options(case_id)
            conditions = ", ".join(options.get(cid, cid) for cid in condition_ids) or "No conditions"
            return f"{case_label} · {config_id} · {conditions}"

        def _evidence_conditions(box: dict[str, Any], label: str, *, editing: bool) -> None:
            if not cases:
                return
            opts = {cid: f"{case.label} ({cid}) · {assigned.get(cid) or 'unassigned'}" for cid, case in cases.items()}

            def _change_case(event: Any) -> None:
                box["case_id"] = event.value
                values = _condition_options(event.value)
                box["condition_ids"] = []
                selection.set_options(values, value=[])

            ui.select(
                options={**({"": "Legacy scope · choose a case to qualify"} if editing and not box["case_id"] else {}), **opts},
                value=box["case_id"], label="Evidence Case", on_change=_change_case,
            ).props("outlined dense").classes("w-full")
            options = _condition_options(box["case_id"])
            options.update({cid: cid for cid in box["condition_ids"] if cid not in options})
            selection = ui.select(
                options=options, value=box["condition_ids"], multiple=True, label=label,
                on_change=lambda e: box.__setitem__("condition_ids", list(e.value or [])),
            ).props("outlined dense").classes("w-full mb-2")

        owner_ids = sorted(
            [i.instance_id for i in suite.instances] + [r.resource_id for r in suite.resources]
        )
        inst_ids = [i.instance_id for i in suite.instances]
        interfaces = {interface.interface_id: interface for interface in suite.interfaces}
        instance_labels = {instance.instance_id: f"{instance.label} ({instance.instance_id})" for instance in suite.instances}
        plane_labels = {plane.plane_id: f"{plane.label} ({plane.plane_id})" for plane in suite.brief.physical_planes}
        owner_labels = {
            **instance_labels,
            **{resource.resource_id: f"{resource.label} ({resource.resource_id})" for resource in suite.resources},
        }
        boundary_owners = {
            owner_id for owner_id, membership in (
                [(item.instance_id, item.chassis_membership) for item in suite.instances]
                + [(item.resource_id, item.chassis_membership) for item in suite.resources]
            ) if membership == "included"
        }

        def connected_interfaces(instance_id: str) -> dict[str, str]:
            return {
                interface.interface_id: f"{interface.label} ({interface.interface_id})"
                for interface in interfaces.values() if interface.connected_instances == {instance_id}
            }

        def describe_window_observation(observation: WindowObservation) -> str:
            frequencies = [window_interval_label(iv.f_min_hz, iv.f_max_hz) for iv in observation.intervals_hz]
            frequencies.extend(f"{frequency_mhz(center)} MHz point" for center in observation.centers_hz)
            return " · ".join((
                ", ".join(frequencies) or "No frequency scope",
                f"{frequency_mhz(observation.observed_window_hz)} MHz window" if observation.observed_window_hz else "Width unset",
                observation.criterion or "Criterion unset",
                observation.source_ref or "No citation",
            ))
        plane_ids = [p.plane_id for p in suite.brief.physical_planes]
        res_ids = [r.resource_id for r in suite.resources]

        def _open_revalidate_dialog(
            *,
            kind_label: str,
            entry_id: str,
            scope_summary: str,
            old_rev: str | None,
            new_rev: str,
            on_confirm: Callable[[str], None],
            evidence_summary: str,
            subject_summary: str,
        ) -> None:
            r_box = {"note": ""}
            with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-md p-4"):
                ui.label(f"Revalidate {kind_label}: {entry_id}").classes("text-sm font-bold text-slate-900 mb-1")
                ui.label(f"Scope: {scope_summary}").classes("text-xs text-slate-700 mb-1")
                ui.label(f"Current subject · {subject_summary}").classes("text-xs text-slate-700")
                ui.label(f"Evidence on file · {evidence_summary}").classes("text-xs text-slate-700")
                ui.label(
                    "The prior basis stores a revision hash. Check the current subject, operating conditions, "
                    "and evidence coverage against the cited source before confirming."
                ).classes("text-xs text-slate-600")
                with ui.expansion("Revision hashes").classes("w-full"):
                    ui.label(f"Prior {old_rev or 'none'} · Current {new_rev}").classes("text-xs font-mono break-all")
                err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                ui.textarea(
                    "Applicability Justification (required)",
                    placeholder="Explain why this prior evidence still applies after the hardware/scope edit...",
                    on_change=lambda e: r_box.__setitem__("note", str(e.value or "")),
                ).props("outlined rows=3").classes("w-full mb-2")

                def _confirm() -> None:
                    note = r_box["note"].strip()
                    if not note:
                        err_lbl.set_text("An explicit applicability justification is required to revalidate stale evidence.")
                        err_lbl.classes(remove="hidden")
                        return
                    try:
                        on_confirm(note)
                    except ValueError as exc:
                        err_lbl.set_text(str(exc))
                        err_lbl.classes(remove="hidden")
                        return
                    dlg.close()
                    on_mutated(s_slot.slot_id)
                    ui.notify(f"Revalidated {entry_id}.", type="positive")

                with ui.row().classes("w-full justify-end gap-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Confirm Revalidation", icon="verified", on_click=_confirm).props(
                        "unelevated color=primary dense no-caps"
                    )
            dlg.open()

        # ------------------------------------------------------------------
        # 1. Unresolved Assets & Broken Attachments Repair Queue
        # ------------------------------------------------------------------
        broken_ifaces = [ifc for ifc in suite.interfaces if ifc.unresolved_attachment is not None]
        if suite.unresolved_assets or broken_ifaces:
            with ui.card().classes("w-full p-3 border border-amber-300 bg-amber-50/50 mb-2"):
                ui.label(
                    f"Repair Queue ({len(suite.unresolved_assets)} unresolved asset(s), {len(broken_ifaces)} broken attachment(s))"
                ).classes("text-sm font-bold text-amber-900 mb-1")
                for ua in suite.unresolved_assets:
                    orig_box = {"origin": "unknown"}
                    with ui.row().classes("w-full items-center justify-between border-b border-amber-200 py-1 flex-wrap gap-2"):
                        ui.label(
                            f"Asset: {ua.definition_id}.{ua.stage_id}.{ua.field_name}"
                            + (f"[{ua.state_key}]" if ua.state_key else "")
                            + f" ({ua.locator} — {ua.reason})"
                        ).classes("text-xs text-slate-800")
                        with ui.row().classes("items-center gap-1.5"):
                            ui.select(
                                options=["measured", "modeled", "synthetic", "engineering_judgment", "unknown"],
                                value="unknown",
                                label="Origin",
                                on_change=lambda e, b=orig_box: b.__setitem__("origin", str(e.value)),
                            ).props("outlined dense").classes("w-36")

                            async def _upload_asset(e: Any, u=ua, ob=orig_box) -> None:
                                try:
                                    raw = await e.file.read()
                                    fname = getattr(e.file, "name", None) or "asset.s2p"
                                    session.attach_asset_to_suite_slot(
                                        s_slot.slot_id,
                                        u.definition_id,
                                        u.stage_id,
                                        u.field_name,
                                        raw,
                                        fname,
                                        state_key=u.state_key,
                                        evidence_origin=ob["origin"],
                                    )
                                    on_mutated(s_slot.slot_id)
                                    ui.notify(f"Attached {fname} to {u.stage_id}.", type="positive")
                                except Exception as exc:
                                    ui.notify(f"Attachment error: {exc}", type="negative")

                            ui.upload(label="Attach File", on_upload=_upload_asset, auto_upload=True).props("flat dense").classes("w-44")

                for ifc in broken_ifaces:
                    uatt = ifc.unresolved_attachment
                    assert uatt is not None
                    inst = next((i for i in suite.instances if i.instance_id == uatt.instance_id), None)
                    def_obj = next((d for d in suite.designs if inst and d.definition_id == inst.definition_id), None)
                    stage_opts = [st.id for st in def_obj.design.chain.stages] if def_obj else []
                    rep_box = {"stage_id": stage_opts[0] if stage_opts else "", "port": "in"}
                    with ui.row().classes("w-full items-center justify-between border-b border-amber-200 py-1 flex-wrap gap-2"):
                        ui.label(
                            f"Interface '{ifc.interface_id}' ({uatt.instance_id}): prior stage '{uatt.prior_stage_id}' — {uatt.reason}"
                        ).classes("text-xs text-slate-800")
                        with ui.row().classes("items-center gap-1.5"):
                            if stage_opts:
                                ui.select(
                                    options=stage_opts,
                                    value=rep_box["stage_id"],
                                    label="Replacement Stage",
                                    on_change=lambda e, b=rep_box: b.__setitem__("stage_id", str(e.value)),
                                ).props("outlined dense").classes("w-36")
                                ui.select(
                                    options=["in", "out", "lo", "clk", "aux"],
                                    value="in",
                                    label="Port",
                                    on_change=lambda e, b=rep_box: b.__setitem__("port", str(e.value)),
                                ).props("outlined dense").classes("w-20")
                                ui.button(
                                    "Repair Attachment",
                                    icon="build",
                                    on_click=lambda ifid=ifc.interface_id, iid=uatt.instance_id, b=rep_box: (
                                        session.repair_suite_interface_attachment(
                                            s_slot.slot_id,
                                            ifid,
                                            instance_id=iid,
                                            stage_id=b["stage_id"],
                                            port=b["port"],  # type: ignore[arg-type]
                                        ),
                                        on_mutated(s_slot.slot_id),
                                        ui.notify(f"Repaired attachment on '{ifid}'.", type="positive"),
                                    ),
                                ).props("unelevated color=primary dense size=sm no-caps")

        # ------------------------------------------------------------------
        # 2. Chassis Power Entries CRUD & Revalidation
        # ------------------------------------------------------------------
        def _open_power_dialog(
            existing: ChassisPowerEntry | None = None, *, finding: SuiteComplianceRow | None = None,
        ) -> None:
            case_id = (finding.case_id if finding else None) or s_slot.active_case_id or next(iter(cases), "")
            record = s_slot.last_record
            power_scope = next((
                scope for scope in record.power_summaries
                if finding and scope.requirement_id == finding.parent_requirement_id and scope.case_id == case_id
                and (finding.limiting_condition_id is None or scope.condition_id == finding.limiting_condition_id)
            ), None) if record else None
            has_prior_basis = existing is not None and existing.basis_revision is not None
            prior_exp_rev = (
                compute_power_basis_revision(
                    suite,
                    boundary_id=existing.boundary_id,
                    config_id=existing.config_id,
                    scope_kind=existing.scope_kind,
                    owner_id=existing.owner_id,
                    covered_owner_ids=existing.covered_owner_ids,
                    condition_ids=existing.condition_ids,
                    case_id=existing.case_id,
                )
                if existing is not None
                else None
            )
            prior_is_stale = has_prior_basis and (existing.basis_revision != prior_exp_rev)
            p_box: dict[str, Any] = {
                "entry_id": existing.entry_id if existing else f"pe_{uuid.uuid4().hex[:6]}",
                "scope_kind": existing.scope_kind if existing else "owner",
                "owner_id": existing.owner_id if existing else (
                    power_scope.missing_upper_owners[0] if power_scope and power_scope.missing_upper_owners
                    else next(iter(sorted(boundary_owners)), owner_ids[0] if owner_ids else "")
                ),
                "covered_owner_ids": list(existing.covered_owner_ids) if existing else sorted(boundary_owners),
                "config_id": existing.config_id if existing else (
                    assigned.get(case_id) or (cfg_ids[0] if cfg_ids else "")
                ),
                "case_id": (existing.case_id or "") if existing else case_id,
                "condition_ids": list(existing.condition_ids) if existing else ([power_scope.condition_id] if power_scope else []),
                "bound_kind": existing.bound_kind if existing else "unasserted",
                "power_w": existing.power_w if existing else None,
                "lower_w": existing.lower_w if existing else None,
                "upper_w": existing.upper_w if existing else None,
                "uncertainty_w": existing.uncertainty_plus_minus_w if existing else None,
                "unc_admissible": bool(existing.uncertainty_admissible_as_bound) if existing else False,
                "exact_admitted": bool(existing.exact_admitted) if existing else False,
                "zero_draw": bool(existing.is_zero_draw_declaration) if existing else False,
                "applies_env": bool(existing.applies_to_envelope) if existing else False,
                "origin": existing.origin if existing else "unknown",
                "source_ref": existing.source_ref if existing else "",
                "resubmit_new": False,
            }
            with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-lg p-4"):
                ui.label("Chassis Power Entry" if existing is None else f"Edit Power Entry: {existing.entry_id}").classes(
                    "text-sm font-bold mb-1"
                )
                if finding:
                    ui.label(finding.scope_label).classes("text-xs font-semibold")
                ui.label(
                    "New entries start unasserted. Governing admission requires an asserted bound, condition(s), origin, and source citation."
                ).classes("text-[11px] text-slate-600 mb-2")
                if prior_is_stale and existing is not None:
                    ui.label(
                        f"This entry is Stale (prior basis {existing.basis_revision}). "
                        "Ordinary Save preserves the prior basis; use Revalidate to record an applicability statement "
                        "or check 'Submit as new observation' below."
                    ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2")
                err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.input("Entry ID", value=p_box["entry_id"], on_change=lambda e: p_box.__setitem__("entry_id", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.select({"owner": "Owner", "whole_boundary": "Whole Boundary"}, value=p_box["scope_kind"], label="Scope", on_change=lambda e: (p_box.__setitem__("scope_kind", str(e.value)), _owner_fields.refresh(), _refresh_power_preview())).props("outlined dense").classes("w-40")
                @ui.refreshable
                def _owner_fields() -> None:
                    if p_box["scope_kind"] == "owner":
                        ui.select(owner_labels, value=p_box["owner_id"] or None, label="Owner ID (owner scope)",
                                  on_change=lambda e: (p_box.__setitem__("owner_id", e.value), _refresh_power_preview()),
                                  ).props("outlined dense").classes("w-full")
                    else:
                        ui.select(owner_labels, value=p_box["covered_owner_ids"], multiple=True, label="Covered Owners (whole)",
                                  on_change=lambda e: (p_box.__setitem__("covered_owner_ids", list(e.value or [])), _refresh_power_preview()),
                                  ).props("outlined dense").classes("w-full")

                _owner_fields()
                if cfg_ids:
                    ui.select(options=cfg_ids, value=p_box["config_id"], label="Config",
                              on_change=lambda e: p_box.__setitem__("config_id", e.value)).props("outlined dense").classes("w-full")
                _evidence_conditions(p_box, "Conditions (required for governing use)", editing=existing is not None)
                with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                    bound_kind_sel = ui.select(
                        options={
                            "unasserted": "Unasserted (draft)", "upper": "Upper", "lower": "Lower",
                            "interval": "Interval", "nominal": "Nominal", "exact": "Exact",
                        },
                        value=p_box["bound_kind"],
                        label="Bound Kind",
                        on_change=lambda e: (p_box.__setitem__("bound_kind", str(e.value)), _bound_fields.refresh(), _refresh_power_preview()),
                    ).props("outlined dense").classes("w-40")
                    origin_sel = ui.select(
                        options=_ORIGIN_OPTIONS,
                        value=p_box["origin"],
                        label="Origin",
                        on_change=lambda e: (p_box.__setitem__("origin", str(e.value)), _refresh_power_preview()),
                    ).props("outlined dense").classes("min-w-44 flex-1")

                with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                    @ui.refreshable
                    def _bound_fields() -> None:
                        kind = p_box["bound_kind"]
                        fields = {
                            "upper": [("power_w", "Upper bound (W)")],
                            "lower": [("power_w", "Lower bound (W)")],
                            "interval": [("lower_w", "Lower bound (W)"), ("upper_w", "Upper bound (W)")],
                            "nominal": [("power_w", "Nominal power (W)")],
                            "exact": [("power_w", "Exact power (W)")],
                        }
                        for key, label in fields.get(kind, []):
                            ui.number(
                                label, value=p_box[key], min=0.0, step=0.1,
                                on_change=lambda e, name=key: (p_box.__setitem__(name, e.value), _refresh_power_preview()),
                            ).props("outlined dense clearable").classes("w-36")

                        if kind in ("nominal", "upper", "lower"):
                            ui.number("Uncertainty ± (W)", value=p_box["uncertainty_w"], min=0, step=0.1,
                                      on_change=lambda e: (p_box.__setitem__("uncertainty_w", e.value), _refresh_power_preview()),
                                      ).props("outlined dense clearable").classes("w-36")
                            ui.checkbox("Uncertainty admissible as bound", value=p_box["unc_admissible"],
                                        on_change=lambda e: (p_box.__setitem__("unc_admissible", bool(e.value)), _refresh_power_preview()),
                                        ).classes("text-xs")
                        if kind == "exact":
                            ui.checkbox("Exact admitted", value=p_box["exact_admitted"],
                                        on_change=lambda e: (p_box.__setitem__("exact_admitted", bool(e.value)), _refresh_power_preview()),
                                        ).classes("text-xs")

                    _bound_fields()
                source_ref_in = ui.input("Source Citation / Ref", value=p_box["source_ref"], on_change=lambda e: p_box.__setitem__("source_ref", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    ui.checkbox("Zero-draw declaration", value=p_box["zero_draw"], on_change=lambda e: p_box.__setitem__("zero_draw", bool(e.value))).classes("text-xs")
                    ui.checkbox("Applies to envelope", value=p_box["applies_env"], on_change=lambda e: p_box.__setitem__("applies_env", bool(e.value))).classes("text-xs")
                power_preview = ui.label("").classes("text-xs text-slate-700")
                modeled_hint = ui.label("").classes(
                    "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded px-2 py-1 hidden"
                )

                # Helper: pre-fill modeled DC power directly from embedded receiver chain rollup
                def _fill_member_dc_power() -> None:
                    oid = p_box.get("owner_id")
                    inst = next((i for i in suite.instances if i.instance_id == oid), None)
                    if inst is None:
                        ui.notify("Select a receiver instance owner to copy modeled DC power.", type="warning")
                        return
                    d_obj = next((d for d in suite.designs if d.definition_id == inst.definition_id), None)
                    if d_obj is None:
                        return
                    ch = d_obj.design.chain
                    dc_single = sum(
                        float(getattr(st, "dc_power_w", 0.0) or 0.0)
                        for st in ch.stages
                        if not getattr(st, "bypassed", False)
                    ) + (float(getattr(ch.adc, "dc_power_w", 0.0) or 0.0) if ch.adc is not None else 0.0)
                    n_ch = max(1, int(getattr(d_obj.design.coherence, "n_channels", 1) or 1))
                    dc_tot = round(dc_single * n_ch, 3)
                    p_box["bound_kind"] = "nominal"
                    p_box["power_w"] = dc_tot
                    p_box["origin"] = "modeled"
                    p_box["unc_admissible"] = False
                    bound_kind_sel.set_value("nominal")
                    origin_sel.set_value("modeled")
                    if not str(p_box.get("source_ref") or "").strip():
                        p_box["source_ref"] = f"Receiver model rollup ({d_obj.label}, {n_ch} ch)"
                        source_ref_in.set_value(p_box["source_ref"])
                    _bound_fields.refresh()
                    _refresh_power_preview()
                    ui.notify(
                        f"Filled modeled DC power: {dc_tot:g} W (Modeled · Nominal — contributes to Provisional Nominal Estimate).",
                        type="info",
                    )

                if any(i.instance_id in boundary_owners for i in suite.instances):
                    ui.button(
                        "Fill from receiver modeled DC power (Modeled · Nominal)",
                        icon="bolt",
                        on_click=_fill_member_dc_power,
                    ).props("flat dense size=sm color=indigo no-caps").classes("mb-1")

                def _refresh_power_preview() -> None:
                    selected = set(p_box["covered_owner_ids"]) if p_box["scope_kind"] == "whole_boundary" else {p_box["owner_id"]}
                    remaining = ", ".join(owner_labels[oid] for oid in sorted(boundary_owners - selected))
                    kind = p_box["bound_kind"]
                    origin_val = str(p_box.get("origin") or "unknown")
                    description = "No bound asserted"
                    lo = hi = nominal = None
                    if kind != "unasserted":
                        try:
                            entry = ChassisPowerEntry(
                                entry_id=p_box["entry_id"], boundary_id=boundary_id,
                                scope_kind=p_box["scope_kind"], owner_id=p_box["owner_id"],
                                config_id=p_box["config_id"], bound_kind=kind,
                                power_w=p_box["power_w"], lower_w=p_box["lower_w"], upper_w=p_box["upper_w"],
                                uncertainty_plus_minus_w=p_box["uncertainty_w"] if kind in ("upper", "lower", "nominal") else None,
                                uncertainty_admissible_as_bound=p_box["unc_admissible"],
                                exact_admitted=p_box["exact_admitted"],
                            )
                        except ValueError:
                            description = "Complete the selected power bound"
                        else:
                            lo, hi, nominal = power_entry_bounds(entry)
                            description = " · ".join(
                                f"{label} {value:g} W" for label, value in (
                                    ("Lower", lo), ("Upper", hi), ("Nominal", nominal)
                                ) if value is not None
                            )
                    if origin_val == "modeled" and kind != "unasserted" and nominal is None:
                        modeled_hint.set_text(
                            "Modeled entries cannot establish hard upper/lower bounds. "
                            "Select 'Nominal' bound to contribute to a Provisional Nominal Estimate, "
                            "or supply Measured / Engineering Judgment evidence for a hard bound."
                        )
                        modeled_hint.classes(remove="hidden")
                    else:
                        modeled_hint.classes(add="hidden")
                    power_preview.set_text(f"{description} · Owners outside this entry: {remaining or 'none'}.")

                _refresh_power_preview()
                if has_prior_basis:
                    ui.checkbox(
                        "Submit as new observation on current hardware/scope (resets basis)",
                        value=False,
                        on_change=lambda e: p_box.__setitem__("resubmit_new", bool(e.value)),
                    ).classes("text-xs font-medium text-amber-900 mt-1")

                def _save_power() -> None:
                    err_lbl.classes(add="hidden")
                    bk = str(p_box["bound_kind"])
                    single = bk in ("upper", "lower", "nominal", "exact")
                    pwr_v, err_p = parse_optional_float(p_box["power_w"] if single else None, "Power (W)")
                    lo_v, err_lo = parse_optional_float(p_box["lower_w"] if bk == "interval" else None, "Lower bound (W)")
                    hi_v, err_hi = parse_optional_float(p_box["upper_w"] if bk == "interval" else None, "Upper bound (W)")
                    unc_v, err_u = parse_optional_float(p_box["uncertainty_w"] if bk in ("upper", "lower", "nominal") else None, "Uncertainty ± (W)")
                    for err_msg in (err_p, err_lo, err_hi, err_u):
                        if err_msg:
                            err_lbl.set_text(err_msg)
                            err_lbl.classes(remove="hidden")
                            return
                    if any(v is not None and v < 0.0 for v in (pwr_v, lo_v, hi_v, unc_v)):
                        err_lbl.set_text("Power and uncertainty values must be >= 0 W.")
                        err_lbl.classes(remove="hidden")
                        return
                    if lo_v is not None and hi_v is not None and lo_v > hi_v:
                        err_lbl.set_text(f"Lower ({lo_v:g} W) cannot exceed Upper ({hi_v:g} W).")
                        err_lbl.classes(remove="hidden")
                        return

                    src = str(p_box["source_ref"]).strip()
                    orig = str(p_box["origin"])
                    cids = list(p_box["condition_ids"])
                    cov_owners = list(p_box["covered_owner_ids"]) if p_box["scope_kind"] == "whole_boundary" else []

                    missing: list[str] = []
                    if bk == "unasserted":
                        missing.append("bound_kind")
                    elif (bk == "interval" and (lo_v is None or hi_v is None)) or (single and pwr_v is None):
                        err_lbl.set_text("Enter the watts for the selected bound, or choose Unasserted (draft).")
                        err_lbl.classes(remove="hidden")
                        return
                    if bk == "exact" and not p_box["exact_admitted"]:
                        err_lbl.set_text("Confirm Exact admitted to save an exact value.")
                        err_lbl.classes(remove="hidden")
                        return
                    if not cids:
                        missing.append("condition(s)")
                    if orig == "unknown":
                        missing.append("origin")
                    if not src:
                        missing.append("source citation")
                    if p_box["scope_kind"] == "whole_boundary" and not cov_owners:
                        missing.append("covered owners")

                    is_complete = len(missing) == 0
                    try:
                        save_basis, save_reval, save_rec_at, auto_basis = _resolve_edit_basis(
                            existing,
                            is_complete=is_complete,
                            resubmit_new=bool(p_box["resubmit_new"]),
                            missing=missing,
                        )
                        power_update = {
                            "entry_id": str(p_box["entry_id"]).strip(),
                            "scope_kind": p_box["scope_kind"],
                            "boundary_id": existing.boundary_id if existing is not None else boundary_id,
                            "owner_id": p_box["owner_id"] if p_box["scope_kind"] == "owner" else None,
                            "covered_owner_ids": cov_owners,
                            "config_id": p_box["config_id"],
                            "case_id": p_box["case_id"] or None,
                            "condition_ids": cids,
                            "applies_to_envelope": bool(p_box["applies_env"]),
                            "bound_kind": bk,
                            "power_w": (pwr_v if bk in ("upper", "lower", "nominal", "exact") else None),
                            "lower_w": (lo_v if bk == "interval" else None),
                            "upper_w": (hi_v if bk == "interval" else None),
                            "uncertainty_plus_minus_w": (unc_v if unc_v is not None and unc_v > 0.0 else None),
                            "uncertainty_admissible_as_bound": bool(p_box["unc_admissible"]),
                            "exact_admitted": bool(p_box["exact_admitted"]),
                            "is_zero_draw_declaration": bool(p_box["zero_draw"]),
                            "origin": orig,
                            "source_ref": src,
                            "basis_revision": save_basis,
                            "revalidation_note": save_reval,
                            "recorded_at": save_rec_at,
                        }
                        if existing is not None:
                            entry = ChassisPowerEntry.model_validate(
                                {**existing.model_dump(mode="python"), **power_update}
                            )
                        else:
                            entry = ChassisPowerEntry(**power_update)
                        session.upsert_suite_power_entry(s_slot.slot_id, entry, auto_compute_basis=auto_basis)
                        dlg.close()
                        on_mutated(s_slot.slot_id)
                        if not is_complete:
                            ui.notify(
                                f"Saved '{entry.entry_id}' as incomplete draft (missing: {', '.join(missing)}). It will not govern.",
                                type="warning",
                            )
                    except Exception as exc:
                        err_lbl.set_text(f"Invalid power entry: {exc}")
                        err_lbl.classes(remove="hidden")

                with ui.row().classes("w-full justify-end gap-2 mt-3"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Save Power Entry", on_click=_save_power).props("unelevated color=primary dense")
            dlg.open()

        editors["chassis_power"] = lambda row: _open_power_dialog(finding=row)

        with ui.card().props("data-suite-anchor=suite-power-evidence").classes("w-full p-3 mb-2 scroll-mt-16"):
            with ui.row().classes("w-full items-center justify-between mb-1 flex-wrap gap-2"):
                ui.label("Chassis Power Entries & Owner Bounds").classes("text-sm font-bold text-slate-800")
                ui.button("Add Power Entry", icon="add", on_click=lambda: _open_power_dialog(None)).props("outline dense size=sm no-caps color=primary")

            # Inline Quick Chassis Power Budget Worktable for the active case/config/condition
            act_case = next((c for c in suite.brief.cases if c.case_id == s_slot.active_case_id), suite.brief.cases[0] if suite.brief.cases else None)
            act_ca = next((ca for ca in suite.case_assignments if act_case and ca.case_id == act_case.case_id), None)
            act_cfg_id = act_ca.config_id if act_ca else (suite.configurations[0].config_id if suite.configurations else None)
            act_cond_id = act_case.conditions[0].condition_id if (act_case and act_case.conditions) else None
            if suite.brief.chassis_boundary is not None and act_case is not None and act_cfg_id and act_cond_id:
                b_id_q = suite.brief.chassis_boundary.boundary_id
                designs_by_id_q = {d.definition_id: d for d in suite.designs}
                inst_modeled_dc: dict[str, float] = {}
                for inst_q in suite.instances:
                    d_q = designs_by_id_q.get(inst_q.definition_id)
                    if d_q is None:
                        continue
                    ch_q = d_q.design.chain
                    dc_1 = sum(
                        float(getattr(st, "dc_power_w", 0.0) or 0.0)
                        for st in ch_q.stages
                        if not getattr(st, "bypassed", False)
                    ) + (float(getattr(ch_q.adc, "dc_power_w", 0.0) or 0.0) if ch_q.adc is not None else 0.0)
                    n_ch_q = max(1, int(getattr(d_q.design.coherence, "n_channels", 1) or 1))
                    inst_modeled_dc[inst_q.instance_id] = round(dc_1 * n_ch_q, 2)

                included_owners_q: list[tuple[str, str, float | None]] = [
                    (i.instance_id, i.label, inst_modeled_dc.get(i.instance_id))
                    for i in suite.instances
                    if i.chassis_membership == "included"
                ] + [
                    (r.resource_id, r.label, None)
                    for r in suite.resources
                    if r.chassis_membership == "included"
                ]
                with ui.column().classes("w-full bg-slate-50 border border-slate-200 rounded p-2 mb-2 gap-1.5").props("data-suite-anchor=suite-power-inline-table"):
                    ui.label(
                        f"Quick Power Budget ({act_case.label} · {act_case.conditions[0].label}) — edit owner bounds inline or use Advanced Scope"
                    ).classes("text-[11px] font-semibold text-slate-700")
                    ui.label(
                        "Modeled DC provides a nominal estimate only. Switch Origin to Eng. Judgment or Measured to assert a hard Upper (W) bound "
                        "(infers symmetric ±delta around Nominal unless customized in Advanced)."
                    ).classes("text-[11px] text-slate-600")
                    stale_map = {
                        e.owner_id: (e, dc)
                        for e, dc in session.stale_unchanged_power_entries(
                            s_slot.slot_id,
                            boundary_id=b_id_q,
                            case_id=act_case.case_id,
                            condition_id=act_cond_id,
                        )
                    }
                    for oid_q, olbl_q, mod_dc_q in included_owners_q:
                        existing_pe = next(
                            (
                                pe for pe in suite.verification_inputs.chassis_power_entries
                                if pe.scope_kind == "owner"
                                and pe.owner_id == oid_q
                                and pe.boundary_id == b_id_q
                                and pe.config_id == act_cfg_id
                                and (pe.case_id is None or pe.case_id == act_case.case_id)
                                and act_cond_id in pe.condition_ids
                            ),
                            None,
                        )
                        init_lo, init_hi, init_nom = power_entry_bounds(existing_pe) if existing_pe else (None, None, None)
                        q_row = {
                            "nom": init_nom if init_nom is not None else mod_dc_q,
                            "upper": init_hi,
                            "origin": existing_pe.origin if existing_pe else ("engineering_judgment" if mod_dc_q is None else "modeled"),
                            "ref": existing_pe.source_ref if existing_pe else (f"Receiver model rollup ({olbl_q})" if mod_dc_q is not None else "Chassis subsystem allocation"),
                        }

                        def _save_inline_row(
                            _oid: str = oid_q,
                            _olbl: str = olbl_q,
                            _ex: ChassisPowerEntry | None = existing_pe,
                            _qr: dict[str, Any] = q_row,
                        ) -> None:
                            nom_v, err_n = parse_optional_float(_qr["nom"], "Nominal (W)")
                            up_v, err_u = parse_optional_float(_qr["upper"], "Upper (W)")
                            if err_n or err_u:
                                ui.notify(err_n or err_u or "Invalid power value.", type="warning")
                                return
                            if nom_v is None and up_v is None:
                                ui.notify(f"Enter Nominal or Upper Bound (W) for {_olbl}.", type="warning")
                                return
                            if (nom_v is not None and nom_v < 0) or (up_v is not None and up_v < 0):
                                ui.notify("Power values must be >= 0 W.", type="warning")
                                return
                            if nom_v is not None and up_v is not None and up_v < nom_v:
                                ui.notify("Upper Bound (W) must be >= Nominal (W).", type="warning")
                                return
                            orig_v = str(_qr["origin"] or "engineering_judgment")
                            if up_v is not None and orig_v not in ("measured", "engineering_judgment"):
                                ui.notify(
                                    f"Modeled origin for {_olbl} cannot assert a hard Upper Bound (W). "
                                    "Switch Origin to Eng. Judgment or Measured to record an admissible upper bound.",
                                    type="warning",
                                )
                                return
                            if nom_v is not None and up_v is not None:
                                bk_q = "nominal"
                                pwr_q = nom_v
                                unc_q = round(up_v - nom_v, 6)
                                unc_adm = orig_v in ("measured", "engineering_judgment") and unc_q >= 0.0
                            elif up_v is not None:
                                bk_q = "upper"
                                pwr_q = up_v
                                unc_q = None
                                unc_adm = False
                            else:
                                bk_q = "nominal"
                                pwr_q = nom_v
                                unc_q = None
                                unc_adm = False
                            src_q = str(_qr["ref"] or "").strip() or f"Inline power budget ({_olbl})"
                            eid_q = _ex.entry_id if _ex is not None else f"pe_{uuid.uuid4().hex[:6]}"
                            entry_q = ChassisPowerEntry(
                                entry_id=eid_q,
                                boundary_id=b_id_q,
                                scope_kind="owner",
                                owner_id=_oid,
                                config_id=act_cfg_id,
                                case_id=act_case.case_id,
                                condition_ids=[act_cond_id],
                                bound_kind=bk_q,
                                power_w=pwr_q,
                                uncertainty_plus_minus_w=unc_q if (unc_q is not None and unc_q > 0.0) else None,
                                uncertainty_admissible_as_bound=unc_adm,
                                origin=orig_v,
                                source_ref=src_q,
                            )
                            session.upsert_suite_power_entry(s_slot.slot_id, entry_q, auto_compute_basis=True)
                            on_mutated(s_slot.slot_id)
                            ui.notify(f"Saved power entry for {_olbl}.", type="positive")

                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap bg-white border border-slate-200 rounded px-2 py-1"):
                            with ui.column().classes("min-w-[180px] max-w-[220px] gap-0 overflow-hidden"):
                                ui.label(olbl_q).classes("w-full text-xs font-semibold text-slate-900 truncate").tooltip(olbl_q)
                                if mod_dc_q is not None:
                                    ui.label(f"Modeled DC: {mod_dc_q:g} W").classes("text-[10px] text-indigo-700")
                                else:
                                    ui.label("Shared subsystem").classes("text-[10px] text-slate-500")
                                if init_lo is not None and init_hi is not None:
                                    ui.label(f"Inferred interval: {init_lo:g}–{init_hi:g} W").classes("text-[10px] text-slate-500")
                            ui.number(
                                "Nom (W)",
                                value=q_row["nom"],
                                min=0.0,
                                step=0.5,
                                on_change=lambda e, qr=q_row: qr.__setitem__("nom", e.value),
                            ).props("outlined dense").classes("w-24")
                            upper_in = ui.number(
                                "Upper (W)",
                                value=q_row["upper"],
                                min=0.0,
                                step=0.5,
                                placeholder="Set Origin →" if q_row["origin"] == "modeled" else "",
                                on_change=lambda e, qr=q_row: qr.__setitem__("upper", e.value),
                            ).props("outlined dense").classes("w-28")
                            upper_in.tooltip(
                                "Modeled power establishes a nominal estimate only. "
                                "Switch Origin to Eng. Judgment or Measured to assert a hard upper bound."
                            )
                            origin_sel = ui.select(
                                options={
                                    "measured": "Measured",
                                    "engineering_judgment": "Eng. Judgment",
                                    "modeled": "Modeled",
                                },
                                value=q_row["origin"] if q_row["origin"] in ("measured", "engineering_judgment", "modeled") else "engineering_judgment",
                                label="Origin",
                                on_change=lambda e, qr=q_row, u_el=upper_in: (
                                    qr.__setitem__("origin", str(e.value)),
                                    qr.__setitem__("upper", None) if str(e.value) == "modeled" else None,
                                    u_el.set_value(None) if str(e.value) == "modeled" else None,
                                ),
                            ).props("outlined dense").classes("w-40")
                            upper_in.bind_enabled_from(origin_sel, "value", lambda val: val in ("measured", "engineering_judgment"))
                            ui.input(
                                "Citation",
                                value=q_row["ref"],
                                on_change=lambda e, qr=q_row: qr.__setitem__("ref", str(e.value or "")),
                            ).props("outlined dense").classes("flex-1 min-w-[140px]")
                            if oid_q in stale_map:
                                st_pe, st_dc = stale_map[oid_q]
                                ui.badge("Stale", color="amber-3", text_color="dark").props("dense").tooltip(
                                    f"Receiver changed since power entry was saved, but modeled DC is still {st_dc:g} W."
                                )
                                ui.button(
                                    "Re-confirm",
                                    icon="verified",
                                    on_click=lambda eid=st_pe.entry_id, lbl=olbl_q: (
                                        session.reconfirm_unchanged_suite_power_entries(s_slot.slot_id, entry_ids=[eid]),
                                        on_mutated(s_slot.slot_id),
                                        ui.notify(f"Re-confirmed unchanged DC power for {lbl}.", type="positive"),
                                    ),
                                ).props("unelevated color=teal dense size=sm no-caps")
                            ui.button("Save", icon="check", on_click=_save_inline_row).props("unelevated color=primary dense size=sm no-caps")
                            if existing_pe is not None:
                                ui.button("Advanced", on_click=lambda e_obj=existing_pe: _open_power_dialog(e_obj)).props("flat dense size=xs no-caps")

                    # Quick + Add Subsystem row (creates SharedResource + ChassisPowerEntry in one step)
                    sub_draft: dict[str, Any] = {"label": "", "kind": "clk_dist", "nom": None, "upper": None}

                    def _quick_add_subsystem() -> None:
                        lbl = str(sub_draft["label"] or "").strip()
                        if not lbl:
                            ui.notify("Enter a subsystem name (e.g. Clock & Backplane).", type="warning")
                            return
                        nom_v, err_n = parse_optional_float(sub_draft["nom"], "Nominal (W)")
                        up_v, err_u = parse_optional_float(sub_draft["upper"], "Upper (W)")
                        if err_n or err_u:
                            ui.notify(err_n or err_u or "Invalid power value.", type="warning")
                            return
                        rid = f"res_{uuid.uuid4().hex[:6]}"
                        res_obj = SharedResource(
                            resource_id=rid,
                            label=lbl,
                            kind=str(sub_draft["kind"] or "other"),
                            chassis_membership="included",
                        )
                        session.update_suite(
                            s_slot.slot_id,
                            lambda s: s.model_copy(update={"resources": [*s.resources, res_obj]}),
                        )
                        if nom_v is not None or up_v is not None:
                            if nom_v is not None and up_v is not None and up_v >= nom_v:
                                bk_s, pwr_s, unc_s, adm_s = "nominal", nom_v, round(up_v - nom_v, 6), True
                            elif up_v is not None:
                                bk_s, pwr_s, unc_s, adm_s = "upper", up_v, None, False
                            else:
                                bk_s, pwr_s, unc_s, adm_s = "nominal", nom_v, None, False
                            pe_s = ChassisPowerEntry(
                                entry_id=f"pe_{uuid.uuid4().hex[:6]}",
                                boundary_id=b_id_q,
                                scope_kind="owner",
                                owner_id=rid,
                                config_id=act_cfg_id,
                                case_id=act_case.case_id,
                                condition_ids=[act_cond_id],
                                bound_kind=bk_s,
                                power_w=pwr_s,
                                uncertainty_plus_minus_w=unc_s if (unc_s is not None and unc_s > 0.0) else None,
                                uncertainty_admissible_as_bound=adm_s,
                                origin="engineering_judgment",
                                source_ref=f"Subsystem budget allocation ({lbl})",
                            )
                            session.upsert_suite_power_entry(s_slot.slot_id, pe_s, auto_compute_basis=True)
                        on_mutated(s_slot.slot_id)
                        ui.notify(f"Added subsystem '{lbl}' to chassis budget.", type="positive")

                    with ui.row().classes("w-full items-center gap-1.5 flex-wrap pt-1 border-t border-slate-200"):
                        ui.input(
                            "New Subsystem (e.g. Clock & Backplane)",
                            value="",
                            on_change=lambda e: sub_draft.__setitem__("label", str(e.value or "")),
                        ).props("outlined dense").classes("flex-1 min-w-[180px] bg-white")
                        ui.select(
                            options={"clk_dist": "Clock / Sync", "lo_dist": "LO Dist", "psu": "PSU / Backplane", "cal_dist": "Cal Dist", "other": "Other"},
                            value="clk_dist",
                            label="Kind",
                            on_change=lambda e: sub_draft.__setitem__("kind", str(e.value)),
                        ).props("outlined dense").classes("w-36 bg-white")
                        ui.number("Nom (W)", value=None, min=0.0, step=0.5, on_change=lambda e: sub_draft.__setitem__("nom", e.value)).props("outlined dense").classes("w-24 bg-white")
                        ui.number("Upper (W)", value=None, min=0.0, step=0.5, on_change=lambda e: sub_draft.__setitem__("upper", e.value)).props("outlined dense").classes("w-24 bg-white")
                        ui.button("Add Subsystem", icon="add", on_click=_quick_add_subsystem).props("outline color=indigo dense size=sm no-caps")

            if not suite.verification_inputs.chassis_power_entries:
                ui.label("No chassis power entries authored.").classes("text-xs text-slate-500")
            for pe in suite.verification_inputs.chassis_power_entries:
                exp_rev = compute_power_basis_revision(
                    suite,
                    boundary_id=pe.boundary_id,
                    config_id=pe.config_id,
                    scope_kind=pe.scope_kind,
                    owner_id=pe.owner_id,
                    covered_owner_ids=pe.covered_owner_ids,
                    condition_ids=pe.condition_ids,
                    case_id=pe.case_id,
                )
                is_incomplete = pe.bound_kind == "unasserted" or pe.basis_revision is None
                missing_citation = not pe.source_ref.strip()
                is_stale = (pe.basis_revision is not None) and (pe.basis_revision != exp_rev)
                if pe.bound_kind == "unasserted":
                    val_txt = "unasserted"
                elif pe.bound_kind == "interval":
                    val_txt = f"{pe.lower_w:g}–{pe.upper_w:g} W"
                else:
                    val_txt = f"{pe.power_w:g} W"
                if pe.uncertainty_plus_minus_w:
                    val_txt += f" ± {pe.uncertainty_plus_minus_w:g} W"
                if is_stale and is_incomplete:
                    badge_lbl, badge_col = "Stale · Incomplete", "orange"
                elif is_stale and missing_citation:
                    badge_lbl, badge_col = "Stale · Needs Citation", "orange"
                elif is_incomplete:
                    badge_lbl, badge_col = "Incomplete Draft", "grey"
                elif is_stale:
                    badge_lbl, badge_col = "Stale", "orange"
                elif missing_citation:
                    badge_lbl, badge_col = "Needs Citation", "warning"
                else:
                    badge_lbl, badge_col = "Basis current", "blue-grey"
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.badge(badge_lbl, color=badge_col).props("dense")
                        ui.label(
                            f"{owner_labels.get(pe.owner_id, pe.owner_id) if pe.owner_id else 'Whole Chassis'} · {pe.bound_kind} {val_txt} · {pe.origin.replace('_', ' ')}"
                        ).classes("text-xs font-medium text-slate-800")
                        ui.label(pe.entry_id).classes("text-[10px] font-mono text-slate-400")
                        ui.label(_scope_label(pe.case_id, pe.config_id, pe.condition_ids)).classes("text-[11px] text-slate-600")
                        if pe.source_ref:
                            ui.label(f"· {pe.source_ref}").classes("text-[11px] text-slate-500")
                        elif not is_incomplete:
                            ui.label("(cannot govern without source citation)").classes("text-[11px] text-amber-800")
                        _show_admission(pe.entry_id, pe.origin)
                    with ui.row().classes("items-center gap-1"):
                        if (not is_incomplete) and is_stale and (not missing_citation):
                            ui.button(
                                "Revalidate",
                                on_click=lambda e_obj=pe, er=exp_rev: _open_revalidate_dialog(
                                    kind_label="Power Entry",
                                    entry_id=e_obj.entry_id,
                                    scope_summary=_scope_label(e_obj.case_id, e_obj.config_id, e_obj.condition_ids),
                                    evidence_summary=f"{e_obj.bound_kind} · {e_obj.origin} · {e_obj.source_ref}",
                                    subject_summary=(
                                        owner_labels.get(e_obj.owner_id, e_obj.owner_id)
                                        if e_obj.owner_id else "Chassis: " + ", ".join(
                                            owner_labels.get(oid, oid) for oid in e_obj.covered_owner_ids
                                        )
                                    ),
                                    old_rev=e_obj.basis_revision,
                                    new_rev=er,
                                    on_confirm=lambda note, eid=e_obj.entry_id: session.revalidate_suite_power_entry(
                                        s_slot.slot_id, eid, note=note
                                    ),
                                ),
                            ).props("flat dense size=sm no-caps color=warning")
                        ui.button("Edit", on_click=lambda e_obj=pe: _open_power_dialog(e_obj)).props("flat dense size=sm no-caps").props.update({
                            "aria-label": f"Edit power entry {pe.entry_id}", "data-suite-anchor": route_control_anchor("evidence", pe.entry_id),
                        })
                        ui.button(
                            icon="delete",
                            color="negative",
                            on_click=lambda eid=pe.entry_id: (
                                session.delete_suite_power_entry(s_slot.slot_id, eid),
                                on_mutated(s_slot.slot_id),
                            ),
                        ).props("flat dense round size=xs")

        # ------------------------------------------------------------------
        # 3. Window Observations CRUD & Revalidation
        # ------------------------------------------------------------------
        def _open_window_dialog(
            existing: WindowObservation | None = None, *, finding: SuiteComplianceRow | None = None,
            task: WindowEvidenceTask | None = None,
        ) -> None:
            target_svc_id = (finding.service_id if finding else None) or s_slot.active_service_id
            service = next((svc for svc in suite.brief.services if target_svc_id and svc.service_id == target_svc_id), None)
            if service is None:
                service = next((svc for svc in suite.brief.services if svc.window_spec is not None), None)
            window = service.window_spec if service else None
            case_id = (finding.case_id if finding else None) or s_slot.active_case_id or next(iter(cases), "")
            record = s_slot.last_record
            routing = record.routing_by_service.get(service.service_id) if record and service else None
            coverage_by_condition = (finding.details.get("per_condition") or {}) if finding else {}
            affected = {"pending", "excluded", "disputed"}
            pending = [
                (lo, hi) for coverage in coverage_by_condition.values()
                for key in ("pending", "excluded", "disputed") for lo, hi in coverage.get(key, ())
            ]
            spans = routing.selected_spans if routing else []
            selected_path = next((
                path for coverage in coverage_by_condition.values() for path in coverage.get("paths", ())
                if any(segment["status"] in affected for segment in path["segments"])
            ), None)
            if selected_path is None and finding and finding.method == "static_handoff" and record:
                seam = next((item for item in record.seam_summaries if (
                    item.requirement_id == finding.parent_requirement_id
                    and (finding.limiting_freq_hz is None or item.seam_freq_hz == finding.limiting_freq_hz)
                )), None)
                if seam:
                    selected_path = {"instance_id": seam.from_instance_id, "interface_id": seam.from_interface_id}
            if task is not None:
                selected_path = {"instance_id": task.instance_id, "interface_id": task.interface_id}
                if task.interface_id not in connected_interfaces(task.instance_id) or window is None:
                    ui.notify("This finding's path or window scope changed. Re-evaluate before adding scoped evidence.", type="warning")
                    return
            selected_path = selected_path or (spans[0] if spans else {})
            instance_id = existing.instance_id if existing else selected_path.get("instance_id", inst_ids[0] if inst_ids else "")
            paths = connected_interfaces(instance_id)
            if not existing and not paths:
                instance_id = next((iid for iid in inst_ids if connected_interfaces(iid)), instance_id)
                paths = connected_interfaces(instance_id)
            has_prior_basis = existing is not None and existing.basis_revision is not None
            prior_exp_rev = (
                compute_window_basis_revision(
                    suite,
                    instance_id=existing.instance_id,
                    interface_id=existing.interface_id,
                    config_id=existing.config_id,
                    plane_id=existing.plane_id,
                    criterion=existing.criterion,
                    acquisition_setting=existing.acquisition_setting,
                    condition_ids=existing.condition_ids,
                    case_id=existing.case_id,
                )
                if existing is not None
                else None
            )
            prior_is_stale = has_prior_basis and (existing.basis_revision != prior_exp_rev)
            w_box: dict[str, Any] = {
                "observation_id": existing.observation_id if existing else f"wo_{uuid.uuid4().hex[:6]}",
                "instance_id": instance_id,
                "interface_id": existing.interface_id if existing else selected_path.get("interface_id", next(iter(paths), None)),
                "config_id": existing.config_id if existing else assigned.get(case_id) or (cfg_ids[0] if cfg_ids else ""),
                "plane_id": existing.plane_id if existing else (service.required_plane_id if service else (plane_ids[0] if plane_ids else "")),
                "case_id": (existing.case_id or "") if existing else case_id,
                "condition_ids": list(existing.condition_ids) if existing else ([task.condition_id] if task else list(window.required_condition_ids) if window else []),
                "criterion": existing.criterion if existing else (window.acceptance_criterion if window else ""),
                "support_mode": existing.support_mode if existing else "verified_centers" if task else "usable_rf_intervals",
                "f_lo_mhz": (existing.intervals_hz[0].f_min_hz / 1e6) if existing and existing.intervals_hz else None,
                "f_hi_mhz": (existing.intervals_hz[0].f_max_hz / 1e6) if existing and existing.intervals_hz else None,
                "extra_ivs": format_mhz_intervals(existing.intervals_hz[1:]) if existing else "",
                "centers": ", ".join(frequency_mhz(center) for center in existing.centers_hz) if existing else "",
                "obs_win_mhz": (
                    existing.observed_window_hz / 1e6 if existing and existing.observed_window_hz is not None
                    else window.required_window_hz / 1e6 if window and existing is None else None
                ),
                "origin": existing.origin if existing else "unknown",
                "source_ref": existing.source_ref if existing else "",
                "acquisition_setting": existing.acquisition_setting if existing else "default",
                "jointly_usable_group": (existing.jointly_usable_group or "") if existing else "",
                "covers_full_path": bool(existing.covers_full_path) if existing is not None else False,
                "resubmit_new": False,
            }
            with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-lg p-4"):
                ui.label("Window Observation" if existing is None else f"Edit Window Observation: {existing.observation_id}").classes(
                    "text-sm font-bold mb-1"
                )
                initial_scope = w_box.copy()
                if finding:
                    ui.label(finding.scope_label).classes("text-xs font-semibold")
                    ui.label("Confirm the evidence scope. The suggested case, path, and width come from the selected finding.").classes("text-xs")
                    if pending:
                        ui.label("Affected centers · " + ", ".join(
                            window_interval_label(lo, hi) for lo, hi in sorted(set(pending))
                        )).classes("text-xs")
                if task:
                    condition = next((c.label for c in cases[case_id].conditions if c.condition_id == task.condition_id), task.condition_id) if case_id in cases else task.condition_id
                    ui.label(
                        f"{frequency_mhz(task.center_hz)} MHz crossover · {task.side} side · {condition}"
                    ).classes("text-xs font-semibold text-indigo-900")
                    ui.label("Enter the centers or ranges actually verified. The required center is a measurement prompt.").classes("text-xs text-slate-600")
                ui.label(
                    "New observations start unasserted. Governing admission requires criterion, interval, window width, condition(s), origin, and citation."
                ).classes("text-[11px] text-slate-600 mb-2")
                if prior_is_stale and existing is not None:
                    ui.label(
                        f"This observation is Stale (prior basis {existing.basis_revision}). "
                        "Ordinary Save preserves the prior basis; use Revalidate to record an applicability statement "
                        "or check 'Submit as new observation' below."
                    ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2")
                err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                ui.input("Observation ID", value=w_box["observation_id"], on_change=lambda e: w_box.__setitem__("observation_id", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                def _select_instance(value: str) -> None:
                    w_box["instance_id"] = value
                    options = connected_interfaces(value)
                    w_box["interface_id"] = next(iter(options), None)
                    interface_select.set_options(options, value=w_box["interface_id"])

                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.select(instance_labels, value=w_box["instance_id"] or None, label="Instance",
                              on_change=lambda e: _select_instance(e.value)).props("outlined dense").classes("flex-1")
                    if w_box["interface_id"] not in paths:
                        if existing:
                            ui.label("The saved interface is disconnected. Select a connected path to repair it.").classes("text-xs text-red-700")
                        w_box["interface_id"] = None
                    interface_select = ui.select(
                        paths, value=w_box["interface_id"], label="Interface",
                        on_change=lambda e: w_box.__setitem__("interface_id", e.value),
                    ).props("outlined dense").classes("flex-1")
                    if plane_ids:
                        ui.select(plane_labels, value=w_box["plane_id"], label="Plane",
                                  on_change=lambda e: w_box.__setitem__("plane_id", e.value),
                                  ).props("outlined dense").classes("flex-1")
                with ui.row().classes("w-full gap-2 mb-2"):
                    if cfg_ids:
                        ui.select(options=cfg_ids, value=w_box["config_id"], label="Config", on_change=lambda e: w_box.__setitem__("config_id", str(e.value))).props("outlined dense").classes("flex-1")
                _evidence_conditions(w_box, "Conditions", editing=existing is not None)
                with ui.row().classes("w-full gap-2 mb-2"):
                    modes = {
                        "usable_rf_intervals": "Usable RF intervals",
                        "verified_centers": "Verified tuning centers",
                        "explicit_exclusion": "Excluded tuning centers",
                        "exhaustive_support_bound": "Exhaustive usable RF bound",
                    }
                    ui.select(modes, value=w_box["support_mode"], label="Support Mode",
                              on_change=lambda e: (w_box.__setitem__("support_mode", e.value), _window_scope_fields.refresh()),
                              ).props("outlined dense").classes("flex-1")
                    ui.input("Criterion", value=w_box["criterion"], placeholder="e.g. centered_flatness", on_change=lambda e: w_box.__setitem__("criterion", str(e.value or ""))).props("outlined dense").classes("flex-1")

                @ui.refreshable
                def _window_scope_fields() -> None:
                    rf_edges = w_box["support_mode"] in ("usable_rf_intervals", "exhaustive_support_bound")
                    ui.label(
                        "Enter RF edges. The evaluator moves each edge inward by half the required width."
                        if rf_edges else "Enter tuning center ranges, individual exact centers, or both."
                    ).classes("text-xs text-slate-700")
                    def _edit_frequency(key: str, value: Any) -> None:
                        w_box[key] = value
                        _update_support_preview()

                    def _update_support_preview() -> None:
                        lo, hi = w_box["f_lo_mhz"], w_box["f_hi_mhz"]
                        width = window.required_window_hz if window else (w_box["obs_win_mhz"] or 0) * 1e6
                        if not rf_edges or lo is None or hi is None or hi <= lo or width <= 0:
                            support_preview.set_text("")
                            return
                        support = centered_window_support(lo * 1e6, hi * 1e6, width)
                        support_preview.set_text(
                            f"First interval · {window_interval_label(*support)} for a {frequency_mhz(width)} MHz window"
                            if support is not None else "First interval is too narrow for the complete window."
                        )

                    with ui.row().classes("w-full gap-2 mb-2"):
                        ui.number("f_lo (MHz)", value=w_box["f_lo_mhz"], min=0.001, step=50.0, on_change=lambda e: _edit_frequency("f_lo_mhz", e.value)).props("outlined dense clearable").classes("flex-1")
                        ui.number("f_hi (MHz)", value=w_box["f_hi_mhz"], min=0.001, step=50.0, on_change=lambda e: _edit_frequency("f_hi_mhz", e.value)).props("outlined dense clearable").classes("flex-1")
                        ui.number("Window (MHz)", value=w_box["obs_win_mhz"], min=0.001, step=1.0, on_change=lambda e: _edit_frequency("obs_win_mhz", e.value)).props("outlined dense clearable").classes("w-32")
                    if window is not None:
                        ui.label(
                            f"Service window requirement · {frequency_mhz(window.required_window_hz)} MHz "
                            f"({frequency_mhz(window.occupied_width_hz)} MHz occupied + 2 × {frequency_mhz(window.edge_guard_hz)} MHz guard). "
                            "Leaving Window (MHz) blank saves an incomplete draft."
                        ).classes("text-[11px] text-slate-600")
                    support_preview = ui.label("").classes("text-xs text-slate-700")
                    _update_support_preview()
                    ui.textarea("Additional ranges (MHz, min,max per line)", value=w_box["extra_ivs"],
                                on_change=lambda e: w_box.__setitem__("extra_ivs", e.value or ""),
                                ).props("outlined dense rows=2").classes("w-full")
                    if not rf_edges:
                        ui.input("Exact centers (MHz, comma-separated)", value=w_box["centers"],
                                 on_change=lambda e: w_box.__setitem__("centers", e.value or ""),
                                 ).props("outlined dense").classes("w-full")

                _window_scope_fields()
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.select(options=_ORIGIN_OPTIONS, value=w_box["origin"], label="Origin", on_change=lambda e: w_box.__setitem__("origin", str(e.value))).props("outlined dense").classes("w-48")
                    ui.input("Source Citation", value=w_box["source_ref"], on_change=lambda e: w_box.__setitem__("source_ref", str(e.value or ""))).props("outlined dense").classes("flex-1")
                with ui.row().classes("w-full gap-2 mb-2 items-center flex-wrap"):
                    ui.input("Acquisition Setting", value=w_box["acquisition_setting"], on_change=lambda e: w_box.__setitem__("acquisition_setting", str(e.value or "default"))).props("outlined dense").classes("flex-1")
                    ui.input("Jointly Usable Group (optional)", value=w_box["jointly_usable_group"], on_change=lambda e: w_box.__setitem__("jointly_usable_group", str(e.value or ""))).props("outlined dense").classes("flex-1")
                ui.checkbox(
                    "Covers full acquisition path (required for governing window credit)",
                    value=w_box["covers_full_path"],
                    on_change=lambda e: w_box.__setitem__("covers_full_path", bool(e.value)),
                ).classes("text-xs mb-1")
                if existing is not None and existing.condition_match:
                    ui.label(f"Preserved condition_match: {existing.condition_match}").classes("text-[11px] text-slate-600 mb-1")
                if has_prior_basis:
                    ui.checkbox(
                        "Submit as new observation on current hardware/scope (resets basis)",
                        value=False,
                        on_change=lambda e: w_box.__setitem__("resubmit_new", bool(e.value)),
                    ).classes("text-xs font-medium text-amber-900 mt-1")

                def _save_win() -> None:
                    err_lbl.classes(add="hidden")
                    if w_box["interface_id"] not in connected_interfaces(w_box["instance_id"]):
                        err_lbl.set_text("Choose an interface connected to the selected receiver.")
                        err_lbl.classes(remove="hidden")
                        return
                    lo_v, err_lo = parse_optional_float(w_box["f_lo_mhz"], "f_lo (MHz)")
                    hi_v, err_hi = parse_optional_float(w_box["f_hi_mhz"], "f_hi (MHz)")
                    win_v, err_w = parse_optional_float(w_box["obs_win_mhz"], "Window (MHz)")
                    for err_msg in (err_lo, err_hi, err_w):
                        if err_msg:
                            err_lbl.set_text(err_msg)
                            err_lbl.classes(remove="hidden")
                            return
                    try:
                        extra_intervals = (
                            list(existing.intervals_hz[1:]) if existing and w_box["extra_ivs"] == initial_scope["extra_ivs"]
                            else parse_mhz_intervals(w_box["extra_ivs"], "Additional ranges")
                        )
                        if w_box["support_mode"] in ("verified_centers", "explicit_exclusion"):
                            centers = (
                                list(existing.centers_hz) if existing and w_box["centers"] == initial_scope["centers"]
                                else [float(value.strip()) * 1e6 for value in w_box["centers"].split(",") if value.strip()]
                            )
                        else:
                            centers = []
                    except ValueError as exc:
                        err_lbl.set_text(f"Invalid observation frequency: {exc}")
                        err_lbl.classes(remove="hidden")
                        return
                    ivs: list[FreqIntervalHz] = []
                    if lo_v is not None or hi_v is not None:
                        original_interval = existing.intervals_hz[0] if existing and existing.intervals_hz else None
                        if original_interval and (lo_v, hi_v) == (initial_scope["f_lo_mhz"], initial_scope["f_hi_mhz"]):
                            ivs = [original_interval, *extra_intervals]
                        else:
                            pair, err_iv = validate_freq_interval_mhz(lo_v, hi_v, "Window interval")
                            if err_iv or pair is None:
                                err_lbl.set_text(err_iv or "Invalid interval. Enter a single center in Exact centers.")
                                err_lbl.classes(remove="hidden")
                                return
                            ivs = [FreqIntervalHz(f_min_hz=pair[0] * 1e6, f_max_hz=pair[1] * 1e6), *extra_intervals]
                    else:
                        ivs = extra_intervals
                    if win_v is not None and win_v <= 0.0:
                        err_lbl.set_text("Window (MHz) must be > 0.")
                        err_lbl.classes(remove="hidden")
                        return

                    crit = str(w_box["criterion"]).strip()
                    src = str(w_box["source_ref"]).strip()
                    orig = str(w_box["origin"])
                    cids = list(w_box["condition_ids"])
                    missing: list[str] = []
                    if not crit:
                        missing.append("criterion")
                    if not ivs and not centers:
                        missing.append("frequency interval/centers")
                    if win_v is None and (w_box["support_mode"] == "verified_centers" or existing is None):
                        missing.append("window width")
                    if not cids:
                        missing.append("condition(s)")
                    if orig == "unknown":
                        missing.append("origin")
                    if not src:
                        missing.append("source citation")
                    is_complete = len(missing) == 0

                    broadened = (
                        existing is not None
                        and (not existing.covers_full_path)
                        and bool(w_box["covers_full_path"])
                    )
                    if broadened and (not w_box["resubmit_new"] or not src):
                        err_lbl.set_text(
                            "Broadening a partial-path observation to full-path requires checking "
                            "'Submit as new observation on current hardware/scope' and citing full-path evidence."
                        )
                        err_lbl.classes(remove="hidden")
                        return

                    try:
                        save_basis, save_reval, save_rec_at, auto_basis = _resolve_edit_basis(
                            existing,
                            is_complete=is_complete,
                            resubmit_new=bool(w_box["resubmit_new"]),
                            missing=missing,
                        )
                        win_update = {
                            "observation_id": str(w_box["observation_id"]).strip(),
                            "instance_id": w_box["instance_id"],
                            "interface_id": w_box["interface_id"],
                            "config_id": w_box["config_id"],
                            "plane_id": w_box["plane_id"],
                            "case_id": w_box["case_id"] or None,
                            "condition_ids": cids,
                            "acquisition_setting": str(w_box["acquisition_setting"]).strip() or "default",
                            "criterion": crit,
                            "observed_window_hz": (win_v * 1e6 if win_v is not None else None),
                            "support_mode": w_box["support_mode"],
                            "intervals_hz": ivs,
                            "centers_hz": centers,
                            "jointly_usable_group": str(w_box["jointly_usable_group"]).strip() or None,
                            "covers_full_path": bool(w_box["covers_full_path"]),
                            "origin": orig,
                            "source_ref": src,
                            "basis_revision": save_basis,
                            "revalidation_note": save_reval,
                            "recorded_at": save_rec_at,
                        }
                        if existing is not None:
                            obs = WindowObservation.model_validate(
                                {**existing.model_dump(mode="python"), **win_update}
                            )
                        else:
                            obs = WindowObservation(**win_update)
                        session.upsert_suite_window_observation(s_slot.slot_id, obs, auto_compute_basis=auto_basis)
                    except Exception as exc:
                        err_lbl.set_text(f"Invalid window observation: {exc}")
                        err_lbl.classes(remove="hidden")
                        return
                    if not is_complete:
                        ui.notify(
                            f"Saved '{obs.observation_id}' as incomplete draft (missing: {', '.join(missing)}). It will not govern.",
                            type="warning",
                        )
                    dlg.delete()
                    on_mutated(s_slot.slot_id)

                with ui.row().classes("w-full justify-end gap-2 mt-2"):
                    ui.button("Cancel", on_click=dlg.delete).props("flat dense")
                    ui.button("Save Observation", on_click=_save_win).props("unelevated color=primary dense")
            dlg.open()

        editors["instantaneous_window"] = lambda row: _open_window_dialog(finding=row)
        editors["static_handoff"] = editors["instantaneous_window"]
        scoped_window_editor = lambda row, task: _open_window_dialog(finding=row, task=task)

        with ui.card().props("data-suite-anchor=suite-window-evidence").classes("w-full p-3 mb-2 scroll-mt-16"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label("Instantaneous Window Observations").classes("text-sm font-bold text-slate-800")
                ui.button("Add Window Observation", icon="add", on_click=lambda: _open_window_dialog(None)).props("outline dense size=sm no-caps color=primary")
            if not suite.verification_inputs.window_observations:
                ui.label("No window observations authored.").classes("text-xs text-slate-500")
            for wo in suite.verification_inputs.window_observations:
                exp_rev = compute_window_basis_revision(
                    suite,
                    instance_id=wo.instance_id,
                    interface_id=wo.interface_id,
                    config_id=wo.config_id,
                    plane_id=wo.plane_id,
                    criterion=wo.criterion,
                    acquisition_setting=wo.acquisition_setting,
                    condition_ids=wo.condition_ids,
                    case_id=wo.case_id,
                )
                is_incomplete = wo.basis_revision is None or not wo.criterion.strip() or (not wo.intervals_hz and not wo.centers_hz)
                missing_citation = not wo.source_ref.strip()
                is_stale = (wo.basis_revision is not None) and (wo.basis_revision != exp_rev)
                disconnected = wo.interface_id not in connected_interfaces(wo.instance_id)
                if disconnected:
                    badge_lbl, badge_col = "Disconnected path", "negative"
                elif is_stale and is_incomplete:
                    badge_lbl, badge_col = "Stale · Incomplete", "orange"
                elif is_stale and missing_citation:
                    badge_lbl, badge_col = "Stale · Needs Citation", "orange"
                elif is_incomplete:
                    badge_lbl, badge_col = "Incomplete Draft", "grey"
                elif is_stale:
                    badge_lbl, badge_col = "Stale", "orange"
                elif missing_citation:
                    badge_lbl, badge_col = "Needs Citation", "warning"
                else:
                    badge_lbl, badge_col = "Basis current", "blue-grey"
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.badge(badge_lbl, color=badge_col).props("dense")
                        if not wo.covers_full_path:
                            ui.badge("Partial Path", color="warning").props("outline dense")
                        ui.label(
                            f"{wo.observation_id} · {wo.instance_id}/{wo.interface_id} ({wo.support_mode}, "
                            f"{'full-path' if wo.covers_full_path else 'partial-path'}, setting={wo.acquisition_setting}, {wo.origin})"
                        ).classes("text-xs text-slate-800")
                        ui.label(_scope_label(wo.case_id, wo.config_id, wo.condition_ids)).classes("text-[11px] text-slate-600")
                        ui.label(describe_window_observation(wo)).classes("text-xs text-slate-700")
                        _show_admission(wo.observation_id, wo.origin)
                        if not is_incomplete and missing_citation:
                            ui.label("(cannot govern without source citation)").classes("text-[11px] text-amber-800")
                    with ui.row().classes("items-center gap-1"):
                        if not (disconnected or is_incomplete or missing_citation) and is_stale:
                            ui.button(
                                "Revalidate",
                                on_click=lambda w_obj=wo, er=exp_rev: _open_revalidate_dialog(
                                    kind_label="Window Observation",
                                    entry_id=w_obj.observation_id,
                                    scope_summary=_scope_label(w_obj.case_id, w_obj.config_id, w_obj.condition_ids),
                                    evidence_summary=describe_window_observation(w_obj),
                                    subject_summary=f"{instance_labels.get(w_obj.instance_id, w_obj.instance_id)} / {w_obj.interface_id} · {w_obj.plane_id} · {w_obj.acquisition_setting}",
                                    old_rev=w_obj.basis_revision,
                                    new_rev=er,
                                    on_confirm=lambda note, oid=w_obj.observation_id: session.revalidate_suite_window_observation(
                                        s_slot.slot_id, oid, note=note
                                    ),
                                ),
                            ).props("flat dense size=sm no-caps color=warning")
                        ui.button("Edit", on_click=lambda w_obj=wo: _open_window_dialog(w_obj)).props("flat dense size=sm no-caps").props.update({
                            "aria-label": f"Edit window observation {wo.observation_id}", "data-suite-anchor": route_control_anchor("evidence", wo.observation_id),
                        })
                        ui.button(
                            icon="delete",
                            color="negative",
                            on_click=lambda oid=wo.observation_id: (
                                session.delete_suite_window_observation(s_slot.slot_id, oid),
                                on_mutated(s_slot.slot_id),
                            ),
                        ).props("flat dense round size=xs")

        # ------------------------------------------------------------------
        # 4. Joint Acquisition Declarations (Explicit Intake Dialog + Revalidation)
        # ------------------------------------------------------------------
        sim_cases = [c for c in suite.brief.cases if c.acquisition_mode == "simultaneous_independent"]
        avail_path_pairs: list[tuple[str, str]] = []
        for ifc in suite.interfaces:
            if ifc.target_instance_id:
                avail_path_pairs.append((ifc.target_instance_id, ifc.interface_id))
        path_pair_opts = {f"{iid}|{ifid}": f"{iid} / {ifid}" for iid, ifid in avail_path_pairs}

        def _open_joint_dialog(
            existing: JointAcquisitionDeclaration | None = None, *, finding: SuiteComplianceRow | None = None,
        ) -> None:
            has_prior_basis = existing is not None and existing.basis_revision is not None
            prior_exp_rev = (
                compute_joint_acquisition_basis_revision(
                    suite,
                    case_id=existing.case_id,
                    config_id=existing.config_id,
                    path_pairs=existing.path_pairs,
                    shared_resource_ids=existing.shared_resource_ids,
                    condition_ids=existing.condition_ids,
                )
                if existing is not None
                else None
            )
            prior_is_stale = has_prior_basis and (existing.basis_revision != prior_exp_rev)
            case_opts = {c.case_id: f"{c.case_id}: {c.label}" for c in sim_cases} or {
                c.case_id: f"{c.case_id}: {c.label}" for c in suite.brief.cases
            }
            def_cid = existing.case_id if existing else (
                (finding.case_id if finding else None)
                or (s_slot.active_case_id if s_slot.active_case_id in case_opts else next(iter(case_opts), ""))
            )
            required_conditions = sorted({
                cid for service in suite.brief.services if service.case_id == def_cid
                for cid in service.joint_acquisition_condition_ids
            })
            rec = s_slot.last_record
            selected_paths = sorted({
                f"{span['instance_id']}|{span['interface_id']}" for route in rec.routing_by_service.values()
                if route.case_id == def_cid for span in route.selected_spans
            }) if rec and finding else []
            def_ca = next((ca.config_id for ca in suite.case_assignments if ca.case_id == def_cid), None)
            def_cfg = existing.config_id if existing else (def_ca or (cfg_ids[0] if cfg_ids else ""))
            j_box: dict[str, Any] = {
                "declaration_id": existing.declaration_id if existing else f"ja_{uuid.uuid4().hex[:6]}",
                "case_id": def_cid,
                "config_id": def_cfg,
                "condition_ids": list(existing.condition_ids) if existing else (required_conditions if finding else []),
                "path_keys": [f"{a}|{b}" for a, b in existing.path_pairs] if existing else selected_paths,
                "shared_resource_ids": list(existing.shared_resource_ids) if existing else [],
                "outcome": existing.outcome if existing else "unasserted",
                "origin": existing.origin if existing else "unknown",
                "source_ref": existing.source_ref if existing else "",
                "resubmit_new": False,
            }
            with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-lg p-4"):
                ui.label(
                    "Joint Acquisition Declaration"
                    if existing is None
                    else f"Edit Joint Declaration: {existing.declaration_id}"
                ).classes("text-sm font-bold mb-1")
                ui.label(
                    "New declarations start unasserted. Specify the case, configuration, conditions, path pairs, outcome, origin, and citation."
                ).classes("text-[11px] text-slate-600 mb-2")
                if prior_is_stale and existing is not None:
                    ui.label(
                        f"This declaration is Stale (prior basis {existing.basis_revision}). "
                        "Ordinary Save preserves the prior basis; use Revalidate to record an applicability statement "
                        "or check 'Submit as new declaration' below."
                    ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2")
                err_lbl = ui.label("").classes("text-xs text-red-700 hidden mb-1")
                ui.input("Declaration ID", value=j_box["declaration_id"], on_change=lambda e: j_box.__setitem__("declaration_id", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 mb-2"):
                    if case_opts:
                        ui.select(options=case_opts, value=j_box["case_id"], label="Simultaneous Case", on_change=lambda e: (
                            j_box.update(case_id=str(e.value), condition_ids=[]),
                            joint_conditions.set_options(_condition_options(str(e.value)), value=[]),
                        )).props("outlined dense").classes("flex-1")
                    if cfg_ids:
                        ui.select(options=cfg_ids, value=j_box["config_id"] if j_box["config_id"] in cfg_ids else cfg_ids[0], label="Configuration", on_change=lambda e: j_box.__setitem__("config_id", str(e.value))).props("outlined dense").classes("flex-1")
                if cases:
                    joint_conditions = ui.select(options=_condition_options(j_box["case_id"]), value=j_box["condition_ids"], multiple=True, label="Required Conditions", on_change=lambda e: j_box.__setitem__("condition_ids", list(e.value or []))).props("outlined dense").classes("w-full mb-2")
                if path_pair_opts:
                    ui.select(options=path_pair_opts, value=j_box["path_keys"], multiple=True, label="Selected Simultaneous Paths", on_change=lambda e: j_box.__setitem__("path_keys", list(e.value or []))).props("outlined dense").classes("w-full mb-2")
                if res_ids:
                    ui.select(options=res_ids, value=j_box["shared_resource_ids"], multiple=True, label="Shared Resources Involved", on_change=lambda e: j_box.__setitem__("shared_resource_ids", list(e.value or []))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.select(
                        options={
                            "unasserted": "Unasserted (draft)",
                            "supported": "Supported",
                            "conflict": "Conflict",
                        },
                        value=j_box["outcome"],
                        label="Decision / Outcome",
                        on_change=lambda e: j_box.__setitem__("outcome", str(e.value)),
                    ).props("outlined dense").classes("flex-1")
                    ui.select(options=_ORIGIN_OPTIONS, value=j_box["origin"], label="Origin", on_change=lambda e: j_box.__setitem__("origin", str(e.value))).props("outlined dense").classes("flex-1")
                ui.input("Source Citation / Evidence Ref", value=j_box["source_ref"], on_change=lambda e: j_box.__setitem__("source_ref", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                if has_prior_basis:
                    ui.checkbox(
                        "Submit as new declaration on current hardware/scope (resets basis)",
                        value=False,
                        on_change=lambda e: j_box.__setitem__("resubmit_new", bool(e.value)),
                    ).classes("text-xs font-medium text-amber-900 mt-1")

                def _save_joint() -> None:
                    err_lbl.classes(add="hidden")
                    out_v = str(j_box["outcome"])
                    orig = str(j_box["origin"])
                    src = str(j_box["source_ref"]).strip()
                    cids = list(j_box["condition_ids"])
                    pairs = [tuple(k.split("|", 1)) for k in j_box["path_keys"] if "|" in k]
                    missing: list[str] = []
                    if out_v == "unasserted":
                        missing.append("decision/outcome")
                    if not cids:
                        missing.append("condition(s)")
                    if not pairs:
                        missing.append("path pair(s)")
                    if orig == "unknown":
                        missing.append("origin")
                    if not src:
                        missing.append("source citation")
                    is_complete = len(missing) == 0
                    try:
                        save_basis, save_reval, save_rec_at, auto_basis = _resolve_edit_basis(
                            existing,
                            is_complete=is_complete,
                            resubmit_new=bool(j_box["resubmit_new"]),
                            missing=missing,
                        )
                        joint_update = {
                            "declaration_id": str(j_box["declaration_id"]).strip(),
                            "case_id": str(j_box["case_id"]),
                            "config_id": str(j_box["config_id"]),
                            "path_pairs": [(a, b) for a, b in pairs],
                            "shared_resource_ids": list(j_box["shared_resource_ids"]),
                            "condition_ids": cids,
                            "outcome": out_v,
                            "origin": orig,
                            "source_ref": src,
                            "basis_revision": save_basis,
                            "revalidation_note": save_reval,
                            "recorded_at": save_rec_at,
                        }
                        if existing is not None:
                            decl = JointAcquisitionDeclaration.model_validate(
                                {**existing.model_dump(mode="python"), **joint_update}
                            )
                        else:
                            decl = JointAcquisitionDeclaration(**joint_update)
                        session.upsert_suite_joint_declaration(s_slot.slot_id, decl, auto_compute_basis=auto_basis)
                        dlg.close()
                        on_mutated(s_slot.slot_id)
                        if not is_complete:
                            ui.notify(
                                f"Saved '{decl.declaration_id}' as incomplete draft (missing: {', '.join(missing)}). It will not govern.",
                                type="warning",
                            )
                    except Exception as exc:
                        err_lbl.set_text(f"Invalid joint declaration: {exc}")
                        err_lbl.classes(remove="hidden")

                with ui.row().classes("w-full justify-end gap-2 mt-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Save Joint Declaration", on_click=_save_joint).props("unelevated color=primary dense")
            dlg.open()

        editors["joint_acquisition"] = lambda row: _open_joint_dialog(finding=row)

        if sim_cases or suite.verification_inputs.joint_acquisition_declarations:
            with ui.card().props("data-suite-anchor=suite-joint-evidence").classes("w-full p-3 mb-2 scroll-mt-16"):
                with ui.row().classes("w-full items-center justify-between mb-1"):
                    ui.label("Simultaneous Joint Acquisition Declarations").classes("text-sm font-bold text-slate-800")
                    if sim_cases and cfg_ids:
                        ui.button("Add Joint Declaration", icon="add", on_click=lambda: _open_joint_dialog(None)).props(
                            "outline dense size=sm no-caps color=primary"
                        )
                if not suite.verification_inputs.joint_acquisition_declarations:
                    ui.label("No joint acquisition declarations authored.").classes("text-xs text-slate-500")
                for jd in suite.verification_inputs.joint_acquisition_declarations:
                    exp_rev = compute_joint_acquisition_basis_revision(
                        suite,
                        case_id=jd.case_id,
                        config_id=jd.config_id,
                        path_pairs=jd.path_pairs,
                        shared_resource_ids=jd.shared_resource_ids,
                        condition_ids=jd.condition_ids,
                    )
                    is_incomplete = jd.outcome == "unasserted" or jd.basis_revision is None
                    missing_citation = not jd.source_ref.strip()
                    is_stale = (jd.basis_revision is not None) and (jd.basis_revision != exp_rev)
                    if is_stale and is_incomplete:
                        badge_lbl, badge_col = "Stale · Incomplete", "orange"
                    elif is_stale and missing_citation:
                        badge_lbl, badge_col = "Stale · Needs Citation", "orange"
                    elif is_incomplete:
                        badge_lbl, badge_col = "Incomplete Draft", "grey"
                    elif is_stale:
                        badge_lbl, badge_col = "Stale", "orange"
                    elif missing_citation:
                        badge_lbl, badge_col = "Needs Citation", "warning"
                    else:
                        badge_lbl, badge_col = "Basis current", "blue-grey"
                    with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1 flex-wrap gap-2"):
                        with ui.row().classes("items-center gap-1.5 flex-wrap"):
                            ui.badge(badge_lbl, color=badge_col).props("dense")
                            ui.label(f"{jd.declaration_id} · {jd.case_id} · {jd.outcome} ({jd.origin})").classes("text-xs text-slate-800")
                            if jd.source_ref:
                                ui.label(f"({jd.source_ref})").classes("text-[11px] text-slate-500")
                            elif not is_incomplete:
                                ui.label("(cannot govern without source citation)").classes("text-[11px] text-amber-800")
                            _show_admission(jd.declaration_id, jd.origin)
                        with ui.row().classes("items-center gap-1"):
                            if (not is_incomplete) and is_stale and (not missing_citation):
                                ui.button(
                                    "Revalidate",
                                    on_click=lambda j_obj=jd, er=exp_rev: _open_revalidate_dialog(
                                        kind_label="Joint Declaration",
                                        entry_id=j_obj.declaration_id,
                                        scope_summary=f"{j_obj.case_id} / {j_obj.config_id} ({len(j_obj.path_pairs)} paths)",
                                        evidence_summary=f"{j_obj.outcome} · {j_obj.origin} · {j_obj.source_ref}",
                                        subject_summary=", ".join(
                                            f"{instance_labels.get(iid, iid)} / {ifid}" for iid, ifid in j_obj.path_pairs
                                        ) + (" · also covers " + ", ".join(j_obj.shared_resource_ids) if j_obj.shared_resource_ids else ""),
                                        old_rev=j_obj.basis_revision,
                                        new_rev=er,
                                        on_confirm=lambda note, jid=j_obj.declaration_id: session.revalidate_suite_joint_declaration(
                                            s_slot.slot_id, jid, note=note
                                        ),
                                    ),
                                ).props("flat dense size=sm no-caps color=warning")
                            ui.button("Edit", on_click=lambda j_obj=jd: _open_joint_dialog(j_obj)).props("flat dense size=sm no-caps").props.update({
                                "aria-label": f"Edit joint declaration {jd.declaration_id}", "data-suite-anchor": route_control_anchor("evidence", jd.declaration_id),
                            })
                            ui.button(
                                icon="delete",
                                color="negative",
                                on_click=lambda jid=jd.declaration_id: (
                                    session.delete_suite_joint_declaration(s_slot.slot_id, jid),
                                    on_mutated(s_slot.slot_id),
                                ),
                            ).props("flat dense round size=xs")

    _panel()
    return _panel.refresh, open_for_finding
