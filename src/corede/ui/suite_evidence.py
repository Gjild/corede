"""SystemSuite Evidence & Repair Editors (Power entries, Window observations, Joint acquisitions, Assets, Attachments) (UX-08).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import uuid

from nicegui import ui

from corede.engine import (
    ChassisPowerEntry,
    FreqIntervalHz,
    JointAcquisitionDeclaration,
    WindowObservation,
    compute_joint_acquisition_basis_revision,
    compute_power_basis_revision,
    compute_window_basis_revision,
)
from corede.ui.toolbar import WorkbenchUIContext


def build_suite_evidence_panel(
    ctx: WorkbenchUIContext,
    *,
    on_mutated: Callable[[str], None],
) -> Callable[[], None]:
    """Build the System Evidence & Repair panel and return its refresh callable."""
    session = ctx.session

    @ui.refreshable
    def _panel() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            return
        suite = s_slot.suite
        boundary_id = suite.brief.chassis_boundary.boundary_id if suite.brief.chassis_boundary else "b_chassis"
        cfg_ids = [c.config_id for c in suite.configurations]
        cond_ids = [cd.condition_id for c in suite.brief.cases for cd in c.conditions]
        owner_ids = sorted(
            [i.instance_id for i in suite.instances] + [r.resource_id for r in suite.resources]
        )
        inst_ids = [i.instance_id for i in suite.instances]
        iface_ids = [x.interface_id for x in suite.interfaces]
        plane_ids = [p.plane_id for p in suite.brief.physical_planes]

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
                    orig_box = {"origin": "measured"}
                    with ui.row().classes("w-full items-center justify-between border-b border-amber-200 py-1 flex-wrap gap-2"):
                        ui.label(
                            f"Asset: {ua.definition_id}.{ua.stage_id}.{ua.field_name}"
                            + (f"[{ua.state_key}]" if ua.state_key else "")
                            + f" ({ua.locator} — {ua.reason})"
                        ).classes("text-xs text-slate-800")
                        with ui.row().classes("items-center gap-1.5"):
                            ui.select(
                                options=["measured", "modeled", "synthetic", "engineering_judgment", "unknown"],
                                value="measured",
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
        def _open_power_dialog(existing: ChassisPowerEntry | None = None) -> None:
            p_box: dict[str, Any] = {
                "entry_id": existing.entry_id if existing else f"pe_{uuid.uuid4().hex[:6]}",
                "scope_kind": existing.scope_kind if existing else "owner",
                "owner_id": existing.owner_id if existing else (owner_ids[0] if owner_ids else ""),
                "config_id": existing.config_id if existing else (cfg_ids[0] if cfg_ids else ""),
                "condition_ids": list(existing.condition_ids) if existing else ([cond_ids[0]] if cond_ids else []),
                "bound_kind": existing.bound_kind if existing else "upper",
                "power_w": existing.power_w if existing and existing.power_w is not None else 20.0,
                "lower_w": existing.lower_w if existing and existing.lower_w is not None else 18.0,
                "upper_w": existing.upper_w if existing and existing.upper_w is not None else 22.0,
                "uncertainty_w": existing.uncertainty_plus_minus_w if existing and existing.uncertainty_plus_minus_w is not None else 0.0,
                "unc_admissible": bool(existing.uncertainty_admissible_as_bound) if existing else False,
                "exact_admitted": bool(existing.exact_admitted) if existing else False,
                "zero_draw": bool(existing.is_zero_draw_declaration) if existing else False,
                "applies_env": bool(existing.applies_to_envelope) if existing else False,
                "origin": existing.origin if existing else "measured",
                "source_ref": existing.source_ref if existing else "",
            }
            with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
                ui.label("Chassis Power Entry" if existing is None else f"Edit Power Entry: {existing.entry_id}").classes("text-sm font-bold mb-2")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.input("Entry ID", value=p_box["entry_id"], on_change=lambda e: p_box.__setitem__("entry_id", str(e.value or ""))).props("outlined dense").classes("flex-1")
                    ui.select({"owner": "Owner", "whole_boundary": "Whole Boundary"}, value=p_box["scope_kind"], label="Scope", on_change=lambda e: p_box.__setitem__("scope_kind", str(e.value))).props("outlined dense").classes("w-36")
                with ui.row().classes("w-full gap-2 mb-2"):
                    if owner_ids:
                        ui.select(options=owner_ids, value=p_box["owner_id"] if p_box["owner_id"] in owner_ids else owner_ids[0], label="Owner ID", on_change=lambda e: p_box.__setitem__("owner_id", str(e.value))).props("outlined dense").classes("flex-1")
                    if cfg_ids:
                        ui.select(options=cfg_ids, value=p_box["config_id"] if p_box["config_id"] in cfg_ids else cfg_ids[0], label="Config", on_change=lambda e: p_box.__setitem__("config_id", str(e.value))).props("outlined dense").classes("flex-1")
                if cond_ids:
                    ui.select(options=cond_ids, value=p_box["condition_ids"], multiple=True, label="Conditions", on_change=lambda e: p_box.__setitem__("condition_ids", list(e.value or []))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.select(options=["upper", "lower", "interval", "nominal", "exact"], value=p_box["bound_kind"], label="Bound Kind", on_change=lambda e: p_box.__setitem__("bound_kind", str(e.value))).props("outlined dense").classes("w-32")
                    ui.number("Power (W)", value=p_box["power_w"], min=0.0, step=0.1, on_change=lambda e: p_box.__setitem__("power_w", float(e.value or 0.0))).props("outlined dense").classes("w-28")
                    ui.number("Lower (W)", value=p_box["lower_w"], min=0.0, step=0.1, on_change=lambda e: p_box.__setitem__("lower_w", float(e.value or 0.0))).props("outlined dense").classes("w-28")
                    ui.number("Upper (W)", value=p_box["upper_w"], min=0.0, step=0.1, on_change=lambda e: p_box.__setitem__("upper_w", float(e.value or 0.0))).props("outlined dense").classes("w-28")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.number("Uncertainty ± (W)", value=p_box["uncertainty_w"], min=0.0, step=0.1, on_change=lambda e: p_box.__setitem__("uncertainty_w", float(e.value or 0.0))).props("outlined dense").classes("w-36")
                    ui.select(options=["measured", "modeled", "engineering_judgment", "synthetic", "unknown"], value=p_box["origin"], label="Origin", on_change=lambda e: p_box.__setitem__("origin", str(e.value))).props("outlined dense").classes("flex-1")
                ui.input("Source Citation / Ref", value=p_box["source_ref"], on_change=lambda e: p_box.__setitem__("source_ref", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    ui.checkbox("Uncertainty admissible as bound", value=p_box["unc_admissible"], on_change=lambda e: p_box.__setitem__("unc_admissible", bool(e.value))).classes("text-xs")
                    ui.checkbox("Exact admitted", value=p_box["exact_admitted"], on_change=lambda e: p_box.__setitem__("exact_admitted", bool(e.value))).classes("text-xs")
                    ui.checkbox("Zero-draw declaration", value=p_box["zero_draw"], on_change=lambda e: p_box.__setitem__("zero_draw", bool(e.value))).classes("text-xs")
                    ui.checkbox("Applies to envelope", value=p_box["applies_env"], on_change=lambda e: p_box.__setitem__("applies_env", bool(e.value))).classes("text-xs")

                def _save_power() -> None:
                    try:
                        bk = p_box["bound_kind"]
                        unc_val = float(p_box["uncertainty_w"]) if float(p_box["uncertainty_w"]) > 0.0 else None
                        entry = ChassisPowerEntry(
                            entry_id=str(p_box["entry_id"]).strip(),
                            scope_kind=p_box["scope_kind"],
                            boundary_id=boundary_id,
                            owner_id=p_box["owner_id"] if p_box["scope_kind"] == "owner" else None,
                            covered_owner_ids=owner_ids if p_box["scope_kind"] == "whole_boundary" else [],
                            config_id=p_box["config_id"],
                            condition_ids=list(p_box["condition_ids"]),
                            applies_to_envelope=bool(p_box["applies_env"]),
                            bound_kind=bk,
                            power_w=(float(p_box["power_w"]) if bk in ("upper", "lower", "nominal", "exact") else None),
                            lower_w=(float(p_box["lower_w"]) if bk == "interval" else None),
                            upper_w=(float(p_box["upper_w"]) if bk == "interval" else None),
                            uncertainty_plus_minus_w=unc_val,
                            uncertainty_admissible_as_bound=bool(p_box["unc_admissible"]),
                            exact_admitted=bool(p_box["exact_admitted"]),
                            is_zero_draw_declaration=bool(p_box["zero_draw"]),
                            origin=p_box["origin"],
                            source_ref=str(p_box["source_ref"]).strip(),
                        )
                        session.upsert_suite_power_entry(s_slot.slot_id, entry, auto_compute_basis=True)
                        dlg.close()
                        on_mutated(s_slot.slot_id)
                    except Exception as exc:
                        ui.notify(f"Invalid power entry: {exc}", type="negative")

                with ui.row().classes("w-full justify-end gap-2 mt-3"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Save Power Entry", on_click=_save_power).props("unelevated color=primary dense")
            dlg.open()

        with ui.card().classes("w-full p-3 mb-2"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ui.label("Chassis Power Entries & Owner Bounds").classes("text-sm font-bold text-slate-800")
                ui.button("Add Power Entry", icon="add", on_click=lambda: _open_power_dialog(None)).props("outline dense size=sm no-caps color=primary")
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
                )
                is_fresh = pe.basis_revision == exp_rev
                val_txt = (
                    f"{pe.lower_w:g}–{pe.upper_w:g} W"
                    if pe.bound_kind == "interval"
                    else f"{pe.power_w:g} W"
                )
                if pe.uncertainty_plus_minus_w:
                    val_txt += f" ± {pe.uncertainty_plus_minus_w:g} W"
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.badge("Fresh" if is_fresh else "Stale", color="positive" if is_fresh else "orange").props("dense")
                        ui.label(
                            f"{pe.entry_id} · {pe.owner_id or pe.scope_kind} · {pe.bound_kind} {val_txt} · {pe.origin}"
                        ).classes("text-xs font-medium text-slate-800")
                        if pe.source_ref:
                            ui.label(f"({pe.source_ref})").classes("text-[11px] text-slate-500")
                    with ui.row().classes("items-center gap-1"):
                        if not is_fresh:
                            ui.button(
                                "Revalidate",
                                on_click=lambda eid=pe.entry_id: (
                                    session.revalidate_suite_power_entry(s_slot.slot_id, eid, note="Revalidated in browser"),
                                    on_mutated(s_slot.slot_id),
                                ),
                            ).props("flat dense size=sm no-caps color=warning")
                        ui.button("Edit", on_click=lambda e_obj=pe: _open_power_dialog(e_obj)).props("flat dense size=sm no-caps")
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
        def _open_window_dialog(existing: WindowObservation | None = None) -> None:
            w_box: dict[str, Any] = {
                "observation_id": existing.observation_id if existing else f"wo_{uuid.uuid4().hex[:6]}",
                "instance_id": existing.instance_id if existing else (inst_ids[0] if inst_ids else ""),
                "interface_id": existing.interface_id if existing else (iface_ids[0] if iface_ids else ""),
                "config_id": existing.config_id if existing else (cfg_ids[0] if cfg_ids else ""),
                "plane_id": existing.plane_id if existing else (plane_ids[0] if plane_ids else ""),
                "condition_ids": list(existing.condition_ids) if existing else ([cond_ids[0]] if cond_ids else []),
                "criterion": existing.criterion if existing else "centered_20mhz_flatness",
                "support_mode": existing.support_mode if existing else "usable_rf_intervals",
                "f_lo_mhz": (existing.intervals_hz[0].f_min_hz / 1e6) if existing and existing.intervals_hz else 2000.0,
                "f_hi_mhz": (existing.intervals_hz[0].f_max_hz / 1e6) if existing and existing.intervals_hz else 6000.0,
                "obs_win_mhz": (existing.observed_window_hz / 1e6) if existing and existing.observed_window_hz else 20.0,
                "origin": existing.origin if existing else "engineering_judgment",
                "source_ref": existing.source_ref if existing else "",
            }
            with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
                ui.label("Window Observation").classes("text-sm font-bold mb-2")
                ui.input("Observation ID", value=w_box["observation_id"], on_change=lambda e: w_box.__setitem__("observation_id", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 mb-2"):
                    if inst_ids:
                        ui.select(options=inst_ids, value=w_box["instance_id"], label="Instance", on_change=lambda e: w_box.__setitem__("instance_id", str(e.value))).props("outlined dense").classes("flex-1")
                    if iface_ids:
                        ui.select(options=iface_ids, value=w_box["interface_id"], label="Interface", on_change=lambda e: w_box.__setitem__("interface_id", str(e.value))).props("outlined dense").classes("flex-1")
                    if plane_ids:
                        ui.select(options=plane_ids, value=w_box["plane_id"], label="Plane", on_change=lambda e: w_box.__setitem__("plane_id", str(e.value))).props("outlined dense").classes("flex-1")
                with ui.row().classes("w-full gap-2 mb-2"):
                    if cfg_ids:
                        ui.select(options=cfg_ids, value=w_box["config_id"], label="Config", on_change=lambda e: w_box.__setitem__("config_id", str(e.value))).props("outlined dense").classes("flex-1")
                    if cond_ids:
                        ui.select(options=cond_ids, value=w_box["condition_ids"], multiple=True, label="Conditions", on_change=lambda e: w_box.__setitem__("condition_ids", list(e.value or []))).props("outlined dense").classes("flex-1")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.select(options=["usable_rf_intervals", "verified_centers", "explicit_exclusion", "exhaustive_support_bound"], value=w_box["support_mode"], label="Support Mode", on_change=lambda e: w_box.__setitem__("support_mode", str(e.value))).props("outlined dense").classes("flex-1")
                    ui.input("Criterion", value=w_box["criterion"], on_change=lambda e: w_box.__setitem__("criterion", str(e.value or ""))).props("outlined dense").classes("flex-1")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.number("f_lo (MHz)", value=w_box["f_lo_mhz"], min=0.001, step=50.0, on_change=lambda e: w_box.__setitem__("f_lo_mhz", float(e.value or 100.0))).props("outlined dense").classes("flex-1")
                    ui.number("f_hi (MHz)", value=w_box["f_hi_mhz"], min=0.001, step=50.0, on_change=lambda e: w_box.__setitem__("f_hi_mhz", float(e.value or 1000.0))).props("outlined dense").classes("flex-1")
                    ui.number("Window (MHz)", value=w_box["obs_win_mhz"], min=0.001, step=1.0, on_change=lambda e: w_box.__setitem__("obs_win_mhz", float(e.value or 20.0))).props("outlined dense").classes("w-32")
                with ui.row().classes("w-full gap-2 mb-2"):
                    ui.select(options=["measured", "modeled", "engineering_judgment", "synthetic", "unknown"], value=w_box["origin"], label="Origin", on_change=lambda e: w_box.__setitem__("origin", str(e.value))).props("outlined dense").classes("w-44")
                    ui.input("Source Citation", value=w_box["source_ref"], on_change=lambda e: w_box.__setitem__("source_ref", str(e.value or ""))).props("outlined dense").classes("flex-1")

                def _save_win() -> None:
                    try:
                        obs = WindowObservation(
                            observation_id=str(w_box["observation_id"]).strip(),
                            instance_id=w_box["instance_id"],
                            interface_id=w_box["interface_id"],
                            config_id=w_box["config_id"],
                            plane_id=w_box["plane_id"],
                            condition_ids=list(w_box["condition_ids"]),
                            criterion=str(w_box["criterion"]).strip(),
                            observed_window_hz=float(w_box["obs_win_mhz"]) * 1e6,
                            support_mode=w_box["support_mode"],
                            intervals_hz=[
                                FreqIntervalHz(
                                    f_min_hz=float(w_box["f_lo_mhz"]) * 1e6,
                                    f_max_hz=float(w_box["f_hi_mhz"]) * 1e6,
                                )
                            ],
                            origin=w_box["origin"],
                            source_ref=str(w_box["source_ref"]).strip(),
                        )
                        session.upsert_suite_window_observation(s_slot.slot_id, obs, auto_compute_basis=True)
                        dlg.close()
                        on_mutated(s_slot.slot_id)
                    except Exception as exc:
                        ui.notify(f"Invalid window observation: {exc}", type="negative")

                with ui.row().classes("w-full justify-end gap-2 mt-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Save Observation", on_click=_save_win).props("unelevated color=primary dense")
            dlg.open()

        with ui.card().classes("w-full p-3 mb-2"):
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
                )
                is_fresh = wo.basis_revision == exp_rev
                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1 flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.badge("Fresh" if is_fresh else "Stale", color="positive" if is_fresh else "orange").props("dense")
                        ui.label(
                            f"{wo.observation_id} · {wo.instance_id}/{wo.interface_id} ({wo.support_mode}, {wo.origin})"
                        ).classes("text-xs text-slate-800")
                    with ui.row().classes("items-center gap-1"):
                        if not is_fresh:
                            ui.button(
                                "Revalidate",
                                on_click=lambda oid=wo.observation_id: (
                                    session.revalidate_suite_window_observation(s_slot.slot_id, oid, note="Revalidated in browser"),
                                    on_mutated(s_slot.slot_id),
                                ),
                            ).props("flat dense size=sm no-caps color=warning")
                        ui.button("Edit", on_click=lambda w_obj=wo: _open_window_dialog(w_obj)).props("flat dense size=sm no-caps")
                        ui.button(
                            icon="delete",
                            color="negative",
                            on_click=lambda oid=wo.observation_id: (
                                session.delete_suite_window_observation(s_slot.slot_id, oid),
                                on_mutated(s_slot.slot_id),
                            ),
                        ).props("flat dense round size=xs")

        # ------------------------------------------------------------------
        # 4. Joint Acquisition Declarations
        # ------------------------------------------------------------------
        sim_cases = [c for c in suite.brief.cases if c.acquisition_mode == "simultaneous_independent"]
        if sim_cases or suite.verification_inputs.joint_acquisition_declarations:
            with ui.card().classes("w-full p-3"):
                with ui.row().classes("w-full items-center justify-between mb-1"):
                    ui.label("Simultaneous Joint Acquisition Declarations").classes("text-sm font-bold text-slate-800")
                    if sim_cases and cfg_ids:
                        def _add_joint_decl() -> None:
                            c0 = sim_cases[0]
                            pairs = [(i.instance_id, f"if_{i.instance_id}") for i in suite.instances[:2]]
                            # Use actual interfaces attached to instances when present
                            act_pairs = []
                            for i in suite.instances:
                                match_if = next((x.interface_id for x in suite.interfaces if x.target_instance_id == i.instance_id), None)
                                if match_if:
                                    act_pairs.append((i.instance_id, match_if))
                            decl = JointAcquisitionDeclaration(
                                declaration_id=f"ja_{uuid.uuid4().hex[:6]}",
                                case_id=c0.case_id,
                                config_id=cfg_ids[0],
                                path_pairs=act_pairs or pairs,
                                condition_ids=[cd.condition_id for cd in c0.conditions[:1]],
                                outcome="supported",
                                origin="engineering_judgment",
                                source_ref="Browser declaration",
                            )
                            session.upsert_suite_joint_declaration(s_slot.slot_id, decl, auto_compute_basis=True)
                            on_mutated(s_slot.slot_id)

                        ui.button("Add Joint Declaration", icon="add", on_click=_add_joint_decl).props("outline dense size=sm no-caps color=primary")
                for jd in suite.verification_inputs.joint_acquisition_declarations:
                    exp_rev = compute_joint_acquisition_basis_revision(
                        suite,
                        case_id=jd.case_id,
                        config_id=jd.config_id,
                        path_pairs=jd.path_pairs,
                        shared_resource_ids=jd.shared_resource_ids,
                        condition_ids=jd.condition_ids,
                    )
                    is_fresh = jd.basis_revision == exp_rev
                    with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1"):
                        with ui.row().classes("items-center gap-1.5"):
                            ui.badge("Fresh" if is_fresh else "Stale", color="positive" if is_fresh else "orange").props("dense")
                            ui.label(f"{jd.declaration_id} · {jd.case_id} · {jd.outcome} ({jd.origin})").classes("text-xs text-slate-800")
                        with ui.row().classes("items-center gap-1"):
                            if not is_fresh:
                                ui.button(
                                    "Revalidate",
                                    on_click=lambda jid=jd.declaration_id: (
                                        session.revalidate_suite_joint_declaration(s_slot.slot_id, jid, note="Revalidated in browser"),
                                        on_mutated(s_slot.slot_id),
                                    ),
                                ).props("flat dense size=sm no-caps color=warning")
                            ui.button(
                                icon="delete",
                                color="negative",
                                on_click=lambda jid=jd.declaration_id: (
                                    session.delete_suite_joint_declaration(s_slot.slot_id, jid),
                                    on_mutated(s_slot.slot_id),
                                ),
                            ).props("flat dense round size=xs")

    _panel()
    return _panel.refresh
