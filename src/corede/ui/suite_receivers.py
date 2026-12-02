"""System-Altitude Receiver Inventory workspace for the SystemSuite ``Receivers`` tab.

Replaces tab-inside-tab Member Workbench nesting with a crisp inventory and
comparison overview of all embedded receiver definitions and installed instances.
Clicking ``Open in Member Workbench`` drills cleanly into full-frame
``member_drill`` mode behind a single compact breadcrumb bar.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import ui

from corede.engine.cascade import classify_chain_topology
from corede.ui.stage_editor import open_new_receiver_in_suite_dialog
from corede.ui.toolbar import WorkbenchUIContext

_ARCH_LABELS: dict[str, str] = {
    "direct_rf": "Direct-RF",
    "single_superhet": "Single-Superhet",
    "dual_superhet": "Dual-Superhet",
    "unclassified": "Analog / Unclassified",
    "unsupported": "Unsupported (>2 Mixers)",
}


def build_suite_receivers_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the System-Altitude ``Receivers`` inventory panel and return its refresh hook."""
    session = ctx.session

    @ui.refreshable
    def _inventory() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            return
        suite = s_slot.suite
        rec = s_slot.last_record
        active_svc = next(
            (s for s in suite.brief.services if s.service_id == s_slot.active_service_id),
            suite.brief.services[0] if suite.brief.services else None,
        )
        req_plane_id = active_svc.required_plane_id if active_svc is not None else None
        req_plane_lbl = next(
            (p.label for p in suite.brief.physical_planes if p.plane_id == req_plane_id),
            req_plane_id or "—",
        )

        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap bg-slate-50 border border-slate-200 rounded p-2.5 mb-2"):
            with ui.column().classes("gap-0"):
                ui.label("Installed & Embedded Receivers").classes("text-sm font-bold text-slate-900")
                ui.label(
                    "Compare embedded receiver hardware, allocated bands, and plane mapping. "
                    "Open any receiver to edit its RF chain, frequency plan, sweeps, audits, or coherence."
                ).classes("text-xs text-slate-600")
            ui.button(
                "New Receiver",
                icon="add",
                on_click=lambda: open_new_receiver_in_suite_dialog(ctx, s_slot.slot_id),
            ).props("unelevated color=primary dense size=sm no-caps")

        if not suite.designs:
            with ui.card().classes("w-full p-4 bg-white border border-dashed border-slate-300 items-center"):
                ui.label("No receiver definitions in this suite yet.").classes("text-sm text-slate-600")
                ui.button(
                    "Add First Receiver",
                    icon="add",
                    on_click=lambda: open_new_receiver_in_suite_dialog(ctx, s_slot.slot_id),
                ).props("outline color=primary dense size=sm no-caps mt-2")
            return

        for d_obj in suite.designs:
            did = d_obj.definition_id
            chain = d_obj.design.chain
            topo = classify_chain_topology(chain)
            arch_lbl = _ARCH_LABELS.get(topo.kind, topo.label)
            n_stages = len(chain.stages)
            adc_lbl = f"{chain.adc.fs_hz / 1e6:g} MSPS ADC" if chain.adc is not None else "No ADC"
            dc_single = sum(
                float(getattr(st, "dc_power_w", 0.0) or 0.0)
                for st in chain.stages
                if not getattr(st, "bypassed", False)
            ) + (float(getattr(chain.adc, "dc_power_w", 0.0) or 0.0) if chain.adc is not None else 0.0)
            n_ch = int(getattr(d_obj.design.coherence, "n_channels", 1) or 1)
            dc_array = dc_single * max(1, n_ch)

            insts = [inst for inst in suite.instances if inst.definition_id == did]
            inst_ids = {inst.instance_id for inst in insts}

            # Allocated spans on active service
            spans_txt = "Not allocated on active service"
            if active_svc is not None:
                if rec is not None and active_svc.service_id in rec.routing_by_service:
                    rt = rec.routing_by_service[active_svc.service_id]
                    owned = [sp for sp in rt.selected_spans if sp.get("instance_id") in inst_ids]
                    if owned:
                        spans_txt = ", ".join(
                            f"{float(sp['f_lo_hz']) / 1e6:g}–{float(sp['f_hi_hz']) / 1e6:g} MHz"
                            for sp in owned
                        )
                if spans_txt == "Not allocated on active service":
                    allocs = [
                        al for al in suite.allocations
                        if al.service_id == active_svc.service_id and al.instance_id in inst_ids
                    ]
                    if allocs:
                        spans_txt = ", ".join(
                            f"{iv.f_min_hz / 1e6:g}–{iv.f_max_hz / 1e6:g} MHz"
                            for al in allocs
                            for iv in al.eligible_intervals_hz
                        )

            # Plane correspondence on active service
            inst_by_id = {i.instance_id: i for i in insts}
            ifaces = [ifc for ifc in suite.interfaces if ifc.target_instance_id in inst_ids]
            plane_mapped = bool(
                req_plane_id
                and any(
                    (inst := inst_by_id.get(ifc.target_instance_id or "")) is not None
                    and ifc.direct_plane_correspondence.get(inst.native_plane_id) == req_plane_id
                    for ifc in ifaces
                )
            )

            # Sampled MDS / SFDR3 summary from last suite record
            mds_summary = "—"
            sfdr_summary = "—"
            excluded_cnt = 0
            if rec is not None and active_svc is not None:
                mds_vals: list[float] = []
                sfdr_vals: list[float] = []
                for trace in rec.sample_traces:
                    if trace.service_id != active_svc.service_id:
                        continue
                    for sp in trace.points:
                        if sp.instance_id not in inst_ids:
                            continue
                        if sp.status != "admissible":
                            excluded_cnt += 1
                            continue
                        if sp.value is not None:
                            if trace.metric == "MDS":
                                mds_vals.append(float(sp.value))
                            elif trace.metric == "SFDR3":
                                sfdr_vals.append(float(sp.value))
                if mds_vals:
                    mds_summary = f"{max(mds_vals):.2f} dBm"
                if sfdr_vals:
                    sfdr_summary = f"{min(sfdr_vals):.2f} dB"

            member_diags = [
                d for d in (rec.member_diagnostics if rec is not None else [])
                if d.definition_id == did or d.instance_id in inst_ids
            ]
            crit_diags = [d for d in member_diags if d.severity == "critical"]
            warn_diags = [d for d in member_diags if d.severity == "warning"]

            def _open_rename_receiver(def_id: str = did, cur_label: str = d_obj.label) -> None:
                rbox = {"label": cur_label}
                with ui.dialog() as rdlg, ui.card().classes("w-96 p-4"):
                    ui.label("Rename Receiver").classes("text-sm font-bold text-slate-900 mb-2")
                    ui.input(
                        "Receiver Name",
                        value=cur_label,
                        on_change=lambda e: rbox.__setitem__("label", str(e.value or "")),
                    ).props("outlined dense autofocus").classes("w-full mb-3")

                    def _save_rename() -> None:
                        new_lbl = rbox["label"].strip()
                        if not new_lbl:
                            ui.notify("Receiver name cannot be blank.", type="warning")
                            return
                        session.mutate_suite(
                            s_slot.slot_id,
                            lambda s: s.model_copy(
                                update={
                                    "designs": [
                                        d.model_copy(
                                            update={
                                                "label": new_lbl,
                                                "design": d.design.model_copy(update={"name": new_lbl}),
                                            }
                                        )
                                        if d.definition_id == def_id
                                        else d
                                        for d in s.designs
                                    ],
                                    "instances": [
                                        i.model_copy(update={"label": new_lbl})
                                        if (i.definition_id == def_id and i.label == cur_label)
                                        else i
                                        for i in s.instances
                                    ],
                                }
                            ),
                        )
                        rdlg.close()
                        ctx.on_schedule_suite_eval(s_slot.slot_id)
                        _inventory.refresh()
                        ui.notify(f"Renamed receiver to '{new_lbl}'.", type="positive")

                    with ui.row().classes("w-full justify-end gap-2"):
                        ui.button("Cancel", on_click=rdlg.close).props("flat dense")
                        ui.button("Save", on_click=_save_rename).props("unelevated color=primary dense")
                rdlg.open()

            with ui.card().classes("w-full min-w-0 p-3 bg-white border border-slate-200 rounded mb-2"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap min-w-0"):
                    with ui.row().classes("items-center gap-2 flex-wrap min-w-0"):
                        ui.label(d_obj.label).classes("text-sm font-bold text-slate-900").tooltip(
                            f"Definition ID: {did}"
                        )
                        ui.button(
                            icon="edit",
                            on_click=_open_rename_receiver,
                        ).props("flat dense round size=xs color=slate-6").tooltip(f"Rename {d_obj.label}")
                        ui.badge(arch_lbl, color="indigo").props("outline dense")
                        ui.badge(f"{n_stages} stages · {adc_lbl}", color="blue-grey-7").props("outline dense")
                        ui.badge(f"{n_ch} ch", color="blue-grey").props("outline dense")
                        ui.badge(
                            f"Direct match → {req_plane_lbl}" if plane_mapped else "Unmapped plane",
                            color="positive" if plane_mapped else "amber-8",
                        ).props("dense")
                        if excluded_cnt > 0:
                            ui.badge(f"{excluded_cnt} excluded sample(s)", color="amber-9").props("outline dense")
                        if crit_diags or warn_diags:
                            n_tot = len(crit_diags) + len(warn_diags)
                            diag_col = "negative" if crit_diags else "amber-9"
                            diag_lbl = (
                                f"{len(crit_diags)} critical · {n_tot} RF alert(s)"
                                if crit_diags
                                else f"{n_tot} RF warning{'s' if n_tot != 1 else ''}"
                            )
                            diag_tip = "\n".join(f"[{d.code}] {d.message}" for d in (crit_diags + warn_diags)[:4])
                            ui.badge(diag_lbl, color=diag_col).props("dense").tooltip(diag_tip)
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.button(
                            "Open in Member Workbench",
                            icon="open_in_new",
                            on_click=lambda d_id=did: ctx.on_drill_into_suite_member(s_slot.slot_id, d_id),
                        ).props("unelevated color=indigo dense size=sm no-caps").props.update(
                            {"aria-label": f"Open {d_obj.label} in Member Workbench"}
                        )
                        ui.button(
                            "Frequency Plan",
                            icon="tune",
                            on_click=lambda d_id=did: ctx.on_drill_into_suite_member(
                                s_slot.slot_id, d_id, sub_tab="freq_plan"
                            ),
                        ).props("outline color=primary dense size=sm no-caps")
                        ui.button(
                            "Audits",
                            icon="shield",
                            on_click=lambda d_id=did: ctx.on_drill_into_suite_member(
                                s_slot.slot_id, d_id, sub_tab="audits"
                            ),
                        ).props("outline color=primary dense size=sm no-caps")
                        ui.button(
                            "Coherence",
                            icon="radar",
                            on_click=lambda d_id=did: ctx.on_drill_into_suite_member(
                                s_slot.slot_id, d_id, sub_tab="coherence"
                            ),
                        ).props("outline color=primary dense size=sm no-caps")

                with ui.row().classes("w-full min-w-0 items-center gap-x-4 gap-y-1 flex-wrap mt-2 text-xs text-slate-700"):
                    ui.label(f"Allocated span: {spans_txt}").classes("font-medium")
                    ui.label(f"Instances: {', '.join(i.label for i in insts) or 'None'}")
                    ui.label(f"Worst MDS: {mds_summary}")
                    ui.label(f"Min SFDR3: {sfdr_summary}")
                    ui.label(f"Modeled DC: {dc_single:.2f} W/ch ({dc_array:.2f} W × {n_ch} ch)")

    _inventory()
    return _inventory.refresh
