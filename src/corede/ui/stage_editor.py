"""Guided stage-editing dialogs, COTS/custom/placeholder pickers, and in-suite receiver creation.

Zero RF physics math: delegates all stage creation, ID allocation, replacement,
movement, bypass, deletion, and ADC endpoint handling to ``WorkbenchSession`` / ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from nicegui import ui

from corede.engine import (
    LNA,
    BandSpec,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    EvidenceOrigin,
    Filter,
    Mixer,
    ParameterProvenance,
    RequirementSpec,
    RFNode,
    allocate_stage_id,
    compute_budget,
    create_generic_stage,
    list_packaged_cots_parts,
    suggest_architectures,
)
from corede.ui.evidence_dialog import (
    bench_nf_origin,
    open_adc_s1p_dialog,
    open_bench_nf_dialog,
    open_mixer_spur_dialog,
    open_relink_artifact_dialog,
    open_s2p_or_replace_dialog,
)
from corede.ui.arch_picker import (
    apply_starter_estimated_lna_noise_params,
    preset_option_labels,
    render_architecture_suggestion_cards,
)
from corede.ui.session import WorkbenchSession

STAGE_KIND_OPTIONS: dict[str, str] = {
    "lna": "LNA / Gain Block",
    "filter": "Bandpass Filter",
    "mixer": "Frequency Mixer",
    "dsa": "Attenuator / DSA",
    "balun": "Balun / Transformer",
    "limiter": "PIN Limiter",
    "switch": "RF Switch",
    "cable": "Coax / Transmission Line",
    "switched_bank": "Switched Preselector Bank",
    "surge_arrestor": "Surge Arrestor",
    "bias_tee": "Bias Tee",
}

FILTER_TOPOLOGY_OPTIONS: dict[str, str] = {
    "butterworth": "Butterworth",
    "chebyshev": "Chebyshev Type-I",
    "bessel": "Bessel",
}

_KIND_IMPLICATIONS: dict[str, str] = {
    "lna": "Active gain/NF/IIP3/P1dB stage; supports .s2p and bench NF table.",
    "filter": "Passive frequency-selective stage; thermal NF follows loss & T_phys.",
    "mixer": "Frequency translation stage; splits RF/IF domains & computes image/spurs.",
    "dsa": "Digital step attenuator; supports AGC state attenuation sweeps.",
    "balun": "Impedance transformer / differential balun with amplitude/phase imbalance.",
    "limiter": "Passive protection limiter with clamping threshold & CW/peak ratings.",
    "switch": "Passive SPDT/SPnT switch with insertion loss and isolation.",
    "cable": "Dispersive coax line with skin/dielectric loss and physical delay.",
    "switched_bank": "Multi-branch sub-octave preselector bank; edit branches in Stage Inspector.",
    "surge_arrestor": "Coaxial lightning/EMP surge arrestor with high-power ratings.",
    "bias_tee": "Wideband RF/DC bias injector with low-frequency cutoff & DC current limit.",
}


def open_add_stage_dialog(
    session: WorkbenchSession,
    slot_id: str,
    *,
    before_id: str | None = None,
    on_changed: Callable[[], None],
) -> None:
    """Open a multi-mode dialog to insert Generic, COTS Catalog, Custom, or Placeholder stages."""
    slot = session.slots[slot_id]
    chain = slot.doc.chain
    state_box: dict[str, Any] = {
        "kind": "lna",
        "filter_topology": "butterworth",
        "position": f"before:{before_id}" if before_id else "end",
        "cots_search": "",
        "custom_kind": "lna",
        "custom_name": "",
        "custom_part_number": "",
        "custom_gain": None,
        "custom_nf": None,
        "custom_iip3": None,
        "custom_p1db": None,
        "custom_pmax": None,
        "custom_dc": None,
        "custom_s2p_bytes": None,
        "custom_s2p_name": None,
        "custom_origin": "engineering_judgment",
        "placeholder_name": "Unmodeled Assembly",
        "placeholder_loss_db": 1.0,
        "placeholder_note": "",
    }
    pos_options: dict[str, str] = {"end": "End of analog chain (before ADC)"}
    for st in chain.stages:
        pos_options[f"before:{st.id}"] = f"Before {st.id} ({st.kind})"

    def _before_id_from_pos() -> str | None:
        pos = str(state_box["position"])
        return pos.split(":", 1)[1] if pos.startswith("before:") else None

    cots_parts = list_packaged_cots_parts()

    with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-2xl p-4 bg-white"):
        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label("Add Stage / Component").classes("text-base font-bold text-slate-900")
            ui.button(icon="close", on_click=dlg.close).props("flat dense round size=sm")

        ui.select(
            options=pos_options,
            value=state_box["position"],
            label="Insert Position (ADC remains terminal)",
            on_change=lambda e: state_box.__setitem__("position", str(e.value)),
        ).props("outlined dense").classes("w-full mb-2")

        with ui.tabs(value="generic").props("dense inline-label align=left").classes("w-full bg-slate-50 rounded") as tabs:
            t_gen = ui.tab("generic", label="Generic Block")
            t_cots = ui.tab("cots", label=f"COTS Catalog ({len(cots_parts)})")
            t_cust = ui.tab("custom", label="Custom Part")
            t_opaque = ui.tab("opaque", label="Opaque Placeholder")

        with ui.tab_panels(tabs, value=t_gen).classes("w-full pt-2"):
            # 1. Generic Block
            with ui.tab_panel(t_gen).classes("p-1"):
                @ui.refreshable
                def _preview_generic() -> None:
                    k = str(state_box["kind"])
                    next_id = allocate_stage_id(chain, k)
                    ui.label(f"New stage ID: {next_id}").classes("text-xs font-semibold text-slate-700")
                    ui.label(_KIND_IMPLICATIONS.get(k, "")).classes("text-[11px] text-slate-500")

                ui.select(
                    options=STAGE_KIND_OPTIONS,
                    value=state_box["kind"],
                    label="Stage Type",
                    on_change=lambda e: (
                        state_box.__setitem__("kind", str(e.value)),
                        flt_row.set_visibility(state_box["kind"] == "filter"),
                        _preview_generic.refresh(),
                    ),
                ).props("outlined dense").classes("w-full mb-2")

                flt_row = ui.row().classes("w-full mb-2")
                flt_row.set_visibility(False)
                with flt_row:
                    ui.select(
                        options=FILTER_TOPOLOGY_OPTIONS,
                        value=state_box["filter_topology"],
                        label="Filter Topology",
                        on_change=lambda e: state_box.__setitem__("filter_topology", str(e.value)),
                    ).props("outlined dense").classes("w-full")

                _preview_generic()

                def _commit_generic() -> None:
                    topo: Literal["butterworth", "chebyshev", "bessel"] = state_box["filter_topology"]
                    try:
                        session.add_stage(
                            slot_id,
                            state_box["kind"],
                            before_id=_before_id_from_pos(),
                            filter_topology=topo,
                        )
                    except Exception as exc:
                        ui.notify(f"Rejected stage addition: {exc}", type="negative")
                        return
                    dlg.close()
                    on_changed()

                with ui.row().classes("w-full justify-end gap-2 mt-3"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Insert Stage", icon="add", on_click=_commit_generic).props(
                        "unelevated color=primary dense"
                    )

            # 2. COTS Part Catalog
            with ui.tab_panel(t_cots).classes("p-1"):
                @ui.refreshable
                def _cots_list() -> None:
                    q = str(state_box["cots_search"] or "").strip().lower()
                    filtered = [
                        p
                        for p in cots_parts
                        if not q
                        or q in str(p["name"]).lower()
                        or q in str(p["kind"]).lower()
                        or q in str(p.get("part_number") or "").lower()
                    ]
                    if not filtered:
                        ui.label("No matching packaged COTS parts found.").classes("text-xs text-slate-500 py-2")
                        return
                    for part in filtered:
                        with ui.row().classes(
                            "w-full items-center justify-between border border-slate-200 rounded p-2 mb-1.5 bg-slate-50"
                        ):
                            with ui.column().classes("gap-0"):
                                ui.label(part["summary_text"]).classes("text-xs font-bold text-slate-900")
                                ui.label(
                                    f"Kind: {part['kind']} · Fidelity: {part['fidelity']}"
                                    + (" · .s2p backed" if part["has_s2p"] else "")
                                ).classes("text-[11px] text-slate-600")

                            def _insert_cots(yml_p: str = part["yaml_path"]) -> None:
                                try:
                                    session.add_cots_catalog_stage(
                                        slot_id, yml_p, before_id=_before_id_from_pos()
                                    )
                                except Exception as exc:
                                    ui.notify(f"COTS insert failed: {exc}", type="negative")
                                    return
                                dlg.close()
                                on_changed()

                            ui.button("Insert", icon="add", on_click=_insert_cots).props(
                                "unelevated color=primary dense size=sm no-caps"
                            )

                ui.input(
                    "Search COTS Catalog (name, kind, part number)",
                    value=state_box["cots_search"],
                    on_change=lambda e: (state_box.__setitem__("cots_search", str(e.value or "")), _cots_list.refresh()),
                ).props("outlined dense clearable").classes("w-full mb-2")
                _cots_list()
                with ui.row().classes("w-full justify-end gap-2 mt-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")

            # 3. Custom Part
            with ui.tab_panel(t_cust).classes("p-1"):
                ui.label(
                    "Create a project-local custom part. Leave unverified nonlinear/power fields blank to mark them Unknown."
                ).classes("text-[11px] text-slate-600 mb-2")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    ui.select(
                        options={k: v for k, v in STAGE_KIND_OPTIONS.items() if k != "switched_bank"},
                        value=state_box["custom_kind"],
                        label="Kind",
                        on_change=lambda e: state_box.__setitem__("custom_kind", str(e.value)),
                    ).props("outlined dense").classes("w-44")
                    ui.input(
                        "Display Name",
                        value=state_box["custom_name"],
                        on_change=lambda e: state_box.__setitem__("custom_name", str(e.value or "")),
                    ).props("outlined dense").classes("flex-1 min-w-[140px]")
                    ui.input(
                        "Part Number (optional)",
                        value=state_box["custom_part_number"],
                        on_change=lambda e: state_box.__setitem__("custom_part_number", str(e.value or "")),
                    ).props("outlined dense").classes("w-44")

                with ui.row().classes("w-full gap-2 flex-wrap mt-1"):
                    for key, lbl in (
                        ("custom_gain", "Gain / Loss (dB)"),
                        ("custom_nf", "NF (dB)"),
                        ("custom_iip3", "IIP3 (dBm, blank=Unknown)"),
                        ("custom_p1db", "P1dB (dBm, blank=Unknown)"),
                        ("custom_pmax", "P_max,CW (dBm, blank=Unknown)"),
                        ("custom_dc", "DC Power (W)"),
                    ):
                        ui.number(
                            lbl,
                            value=state_box[key],
                            on_change=lambda e, k=key: state_box.__setitem__(k, float(e.value) if e.value is not None else None),
                        ).props("outlined dense clearable").classes("w-40")

                async def _on_custom_s2p(e: Any) -> None:
                    state_box["custom_s2p_bytes"] = await e.file.read()
                    state_box["custom_s2p_name"] = str(e.file.name or "custom.s2p")
                    ui.notify(f"Staged {state_box['custom_s2p_name']}", type="info")

                with ui.row().classes("w-full items-center gap-2 mt-2 flex-wrap"):
                    ui.upload(label="Optional .s2p", auto_upload=True, on_upload=_on_custom_s2p).props('accept=".s2p"').classes("w-60")
                    ui.select(
                        options={
                            "measured": "measured",
                            "modeled": "modeled",
                            "synthetic": "synthetic",
                            "engineering_judgment": "engineering_judgment",
                            "unknown": "unknown",
                        },
                        value=state_box["custom_origin"],
                        label="Evidence Origin",
                        on_change=lambda e: state_box.__setitem__("custom_origin", str(e.value)),
                    ).props("outlined dense").classes("w-44")

                def _commit_custom() -> None:
                    try:
                        kind = str(state_box["custom_kind"])
                        eff_scen = session.effective_scenario(slot.slot_id)
                        f_lo = float(eff_scen.f_min_hz or (eff_scen.freqs_hz or [2.1e9])[0])
                        f_hi = float(eff_scen.f_max_hz or (eff_scen.freqs_hz or [2.3e9])[-1])
                        new_id = allocate_stage_id(chain, kind)
                        base = create_generic_stage(kind, new_id, f_min_hz=f_lo, f_max_hz=f_hi)
                        upd: dict[str, Any] = {
                            "name": str(state_box["custom_name"] or "").strip() or str(state_box["custom_part_number"] or "").strip() or new_id,
                            "part_number": str(state_box["custom_part_number"] or "").strip() or None,
                        }
                        prov: dict[str, ParameterProvenance] = dict(base.param_provenance)
                        sel_origin = str(state_box["custom_origin"] or "engineering_judgment")
                        scalar_source_map = {
                            "measured": "measured",
                            "modeled": "estimated",
                            "synthetic": "estimated",
                            "engineering_judgment": "estimated",
                            "unknown": "unknown",
                        }
                        scalar_src = scalar_source_map.get(sel_origin, "estimated")
                        if state_box["custom_gain"] is not None:
                            for gf in ("gain_db", "insertion_loss_db", "conversion_gain_db"):
                                if hasattr(base, gf):
                                    upd[gf] = float(state_box["custom_gain"])
                                    prov["s_params"] = ParameterProvenance(source=scalar_src, origin=f"custom_part:{sel_origin}")
                                    break
                        if state_box["custom_nf"] is not None and hasattr(base, "nf_db"):
                            upd["nf_db"] = float(state_box["custom_nf"])
                            prov["nf"] = ParameterProvenance(source=scalar_src, origin=f"custom_part:{sel_origin}")
                        for fld, grp in (
                            ("custom_iip3", ("iip3_dbm", "iip3")),
                            ("custom_p1db", ("p1db_dbm", "p1db")),
                            ("custom_pmax", ("p_max_cw_dbm", "p_max_cw")),
                        ):
                            attr, pgrp = grp
                            if hasattr(base, attr):
                                if state_box[fld] is not None:
                                    upd[attr] = float(state_box[fld])
                                    prov[pgrp] = ParameterProvenance(source=scalar_src, origin=f"custom_part:{sel_origin}")
                                else:
                                    upd[attr] = None
                                    prov[pgrp] = ParameterProvenance(source="unknown", note="Not provided in custom part.")
                        if state_box["custom_dc"] is not None:
                            upd["dc_power_w"] = float(state_box["custom_dc"])
                            prov["dc_power"] = ParameterProvenance(source=scalar_src, origin=f"custom_part:{sel_origin}")
                        upd["param_provenance"] = prov
                        node = base.model_copy(update=upd)
                        _, inserted = session.add_custom_stage(slot_id, node, before_id=_before_id_from_pos())
                        if state_box["custom_s2p_bytes"] is not None:
                            orig: EvidenceOrigin = state_box["custom_origin"]
                            session.apply_stage_s2p_same_part(
                                slot_id,
                                inserted.id,
                                state_box["custom_s2p_bytes"],
                                state_box["custom_s2p_name"] or "custom.s2p",
                                evidence_origin=orig,
                            )
                    except Exception as exc:
                        ui.notify(f"Custom part failed: {exc}", type="negative")
                        return
                    dlg.close()
                    on_changed()

                with ui.row().classes("w-full justify-end gap-2 mt-3"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Create & Insert", icon="add", on_click=_commit_custom).props("unelevated color=primary dense")

            # 4. Opaque / Placeholder Block
            with ui.tab_panel(t_opaque).classes("p-1"):
                ui.label(
                    "Insert a clearly marked estimated placeholder block for an unmodeled or external assembly."
                ).classes("text-[11px] text-amber-900 bg-amber-50 border border-amber-200 rounded p-2 mb-2")
                ui.input(
                    "Placeholder Label",
                    value=state_box["placeholder_name"],
                    on_change=lambda e: state_box.__setitem__("placeholder_name", str(e.value or "")),
                ).props("outlined dense").classes("w-full mb-2")
                ui.number(
                    "Nominal Insertion Loss Estimate (dB)",
                    value=state_box["placeholder_loss_db"],
                    min=0.0,
                    max=40.0,
                    step=0.5,
                    on_change=lambda e: state_box.__setitem__("placeholder_loss_db", float(e.value or 0.0)),
                ).props("outlined dense").classes("w-full mb-2")
                ui.input(
                    "Purpose / Reference Planes Note",
                    value=state_box["placeholder_note"],
                    on_change=lambda e: state_box.__setitem__("placeholder_note", str(e.value or "")),
                ).props("outlined dense").classes("w-full mb-2")

                def _commit_opaque() -> None:
                    try:
                        eff_scen = session.effective_scenario(slot.slot_id)
                        f_lo = float(eff_scen.f_min_hz or (eff_scen.freqs_hz or [2.1e9])[0])
                        f_hi = float(eff_scen.f_max_hz or (eff_scen.freqs_hz or [2.3e9])[-1])
                        new_id = allocate_stage_id(chain, "placeholder")
                        base = create_generic_stage("placeholder", new_id, f_min_hz=f_lo, f_max_hz=f_hi)
                        note = str(state_box["placeholder_note"] or "").strip() or "Opaque placeholder block."
                        node = base.model_copy(
                            update={
                                "name": str(state_box["placeholder_name"] or "").strip() or f"Placeholder ({new_id})",
                                "insertion_loss_db": float(state_box["placeholder_loss_db"] or 0.0),
                                "param_provenance": {
                                    "s_params": ParameterProvenance(
                                        source="estimated",
                                        origin="opaque_placeholder",
                                        note=note,
                                    )
                                },
                            }
                        )
                        session.add_custom_stage(slot_id, node, before_id=_before_id_from_pos())
                    except Exception as exc:
                        ui.notify(f"Placeholder failed: {exc}", type="negative")
                        return
                    dlg.close()
                    on_changed()

                with ui.row().classes("w-full justify-end gap-2 mt-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Insert Placeholder", icon="add", on_click=_commit_opaque).props(
                        "unelevated color=amber-8 dense"
                    )
    dlg.open()


def open_replace_stage_dialog(
    session: WorkbenchSession,
    slot_id: str,
    stage: RFNode,
    *,
    on_changed: Callable[[], None],
) -> None:
    """Replace stage at its logical position while preserving ``stage.id``."""
    state_box: dict[str, str] = {
        "kind": stage.kind if stage.kind in STAGE_KIND_OPTIONS else "lna",
        "filter_topology": "butterworth",
    }

    with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-md p-4"):
        ui.label(f"Replace Stage '{stage.id}' (Preserves ID)").classes("text-base font-bold text-slate-900 mb-2")
        ui.select(
            options=STAGE_KIND_OPTIONS,
            value=state_box["kind"],
            label="Replacement Type",
            on_change=lambda e: (
                state_box.__setitem__("kind", str(e.value)),
                flt_row.set_visibility(state_box["kind"] == "filter"),
            ),
        ).props("outlined dense").classes("w-full mb-2")

        flt_row = ui.row().classes("w-full mb-2")
        flt_row.set_visibility(state_box["kind"] == "filter")
        with flt_row:
            ui.select(
                options=FILTER_TOPOLOGY_OPTIONS,
                value=state_box["filter_topology"],
                label="Filter Topology",
                on_change=lambda e: state_box.__setitem__("filter_topology", str(e.value)),
            ).props("outlined dense").classes("w-full")

        def _commit() -> None:
            topo: Literal["butterworth", "chebyshev", "bessel"] = state_box["filter_topology"]  # type: ignore[assignment]
            try:
                session.replace_stage_kind(slot_id, stage.id, state_box["kind"], filter_topology=topo)
            except Exception as exc:
                ui.notify(f"Rejected stage replacement: {exc}", type="negative")
                return
            dlg.close()
            on_changed()

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense")
            ui.button("Replace Stage", icon="swap_horiz", on_click=_commit).props("unelevated color=primary dense")
    dlg.open()


def open_new_receiver_in_suite_dialog(
    ctx: Any,
    suite_slot_id: str,
    *,
    on_created: Callable[[str], None] | None = None,
) -> None:
    """Open a dialog to create a new ReceiverDefinition inside an active SystemSuite."""
    session: WorkbenchSession = ctx.session
    ssl = session.suite_slots.get(suite_slot_id)
    if ssl is None:
        return
    suite = ssl.suite
    active_svc = next(
        (s for s in suite.brief.services if s.service_id == ssl.active_service_id),
        suite.brief.services[0] if suite.brief.services else None,
    )
    f_lo_mhz = min((iv.f_min_hz for iv in active_svc.required_intervals_hz), default=2.0e9) / 1e6 if active_svc else 2000.0
    f_hi_mhz = max((iv.f_max_hz for iv in active_svc.required_intervals_hz), default=4.0e9) / 1e6 if active_svc else 4000.0
    rtbw_mhz = float(active_svc.rtbw_hz or 20e6) / 1e6 if active_svc else 20.0
    rbw_khz = float(active_svc.rbw_hz or 1e3) / 1e3 if active_svc else 1.0
    snr_db = float(active_svc.ref_snr_db if active_svc and active_svc.ref_snr_db is not None else 10.0)
    req_plane = active_svc.required_plane_id if active_svc else (suite.brief.physical_planes[0].plane_id if suite.brief.physical_planes else None)

    from corede.designs.presets.elint_dual_superhet import get_elint_presets
    from corede.designs.presets.sub6_baseline import get_presets

    all_presets = {**get_presets(), **get_elint_presets()}
    standalone_slots = [sl for sl in session.slots.values() if sl.parent_suite_slot_id is None]

    box: dict[str, Any] = {
        "mode": "starter",
        "label": f"Receiver {len(suite.designs) + 1}",
        "include_adc": True,
        "native_plane_id": f"p_native_rx{len(suite.designs) + 1}",
        "direct_map": False,
        "f_lo_mhz": f_lo_mhz,
        "f_hi_mhz": f_hi_mhz,
        "rtbw_mhz": rtbw_mhz,
        "rbw_khz": rbw_khz,
        "snr_db": snr_db,
        "suggestions": [],
        "selected_arch_idx": 0,
        "preset_name": next(iter(all_presets.keys())),
        "copy_slot_id": standalone_slots[0].slot_id if standalone_slots else None,
    }

    with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-2xl p-0 bg-white overflow-hidden"):
        with ui.row().classes("w-full items-center justify-between px-4 py-3 border-b border-slate-200 bg-white"):
            ui.label(f"New Receiver in Suite — {suite.name}").classes("text-base font-bold text-slate-900")
            ui.button(icon="close", on_click=dlg.close).props("flat dense round size=sm")

        with ui.column().classes("w-full p-4 pt-3 gap-0 max-h-[72vh] overflow-y-auto items-stretch"):
            err_banner = ui.label("").classes(
                "w-full text-xs text-red-800 bg-red-50 border border-red-200 rounded p-2 mb-2 hidden"
            )

            with ui.row().classes("w-full gap-2 mb-2 items-center flex-wrap"):
                ui.input(
                    "Receiver Label",
                    value=box["label"],
                    on_change=lambda e: box.__setitem__("label", str(e.value or "")),
                ).props("outlined dense").classes("flex-1")
                ui.input(
                    "Native Plane ID",
                    value=box["native_plane_id"],
                    on_change=lambda e: box.__setitem__("native_plane_id", str(e.value or "")),
                ).props("outlined dense").classes("w-40")

            ui.checkbox(
                f"Confirm direct same-plane correspondence to '{req_plane}'" if req_plane else "Confirm direct same-plane correspondence",
                value=False,
                on_change=lambda e: box.__setitem__("direct_map", bool(e.value)),
            ).classes("text-xs mb-2")

            with ui.tabs(value="starter").props("dense inline-label align=left").classes("w-full bg-slate-50 rounded") as tabs:
                t_start = ui.tab("starter", label="Estimated Starter")
                t_empty = ui.tab("empty", label="Empty Chain")
                t_preset = ui.tab("preset", label="Bundled Preset")
                t_copy = ui.tab("copy_slot", label=f"Copy Open Design ({len(standalone_slots)})")

            def _compute_starters() -> None:
                from corede.engine.suite_models import SampledTargetRequirement
                from corede.ui.form_parsing import parse_required_float, validate_freq_interval_mhz

                try:
                    iv_pair, err_iv = validate_freq_interval_mhz(box["f_lo_mhz"], box["f_hi_mhz"], "Starter Band")
                    if err_iv or iv_pair is None:
                        raise ValueError(err_iv or "Invalid band.")
                    rtbw_v, err_rtbw = parse_required_float(box["rtbw_mhz"], "RTBW (MHz)", gt=0.0)
                    rbw_v, err_rbw = parse_required_float(box["rbw_khz"], "RBW (kHz)", gt=0.0)
                    snr_v, err_snr = parse_required_float(box["snr_db"], "Ref SNR (dB)")
                    if err_rtbw or err_rbw or err_snr or rtbw_v is None or rbw_v is None or snr_v is None:
                        raise ValueError(err_rtbw or err_rbw or err_snr or "Invalid starter parameters.")
                    spec_kw: dict[str, Any] = {}
                    if active_svc is not None:
                        mds_lims = [
                            float(r.limit)
                            for r in suite.brief.requirements
                            if isinstance(r, SampledTargetRequirement)
                            and r.service_id == active_svc.service_id
                            and r.role == "governing"
                            and r.metric == "MDS"
                        ]
                        sfdr_lims = [
                            float(r.limit)
                            for r in suite.brief.requirements
                            if isinstance(r, SampledTargetRequirement)
                            and r.service_id == active_svc.service_id
                            and r.role == "governing"
                            and r.metric == "SFDR3"
                        ]
                        if mds_lims:
                            spec_kw["target_mds_dbm"] = min(mds_lims)
                        if sfdr_lims:
                            spec_kw["sfdr3_db"] = max(sfdr_lims)
                    spec = RequirementSpec(
                        name=str(box["label"] or "Starter"),
                        f_min_hz=iv_pair[0] * 1e6,
                        f_max_hz=iv_pair[1] * 1e6,
                        rtbw_hz=rtbw_v * 1e6,
                        rbw_hz=rbw_v * 1e3,
                        ref_snr_db=snr_v,
                        **spec_kw,
                    )
                    sugs = suggest_architectures(spec, include_dual_sub6=True)
                    b_res = compute_budget(spec)
                    box["suggestions"] = sugs
                    box["budget_band"] = next(iter(b_res.bands.values()))
                    box["spec"] = spec
                    box["error"] = None
                except Exception as exc:
                    box["suggestions"] = []
                    box["error"] = str(exc)

            _compute_starters()

            with ui.tab_panels(tabs, value=t_start).classes("w-full pt-2"):
                with ui.tab_panel(t_start).classes("p-1"):
                    with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
                        ui.number("f_min (MHz)", value=box["f_lo_mhz"], on_change=lambda e: box.__setitem__("f_lo_mhz", e.value)).props("outlined dense").classes("w-28")
                        ui.number("f_max (MHz)", value=box["f_hi_mhz"], on_change=lambda e: box.__setitem__("f_hi_mhz", e.value)).props("outlined dense").classes("w-28")
                        ui.number("RTBW (MHz)", value=box["rtbw_mhz"], on_change=lambda e: box.__setitem__("rtbw_mhz", e.value)).props("outlined dense").classes("w-28")
                        ui.number("RBW (kHz)", value=box["rbw_khz"], on_change=lambda e: box.__setitem__("rbw_khz", e.value)).props("outlined dense").classes("w-28")
                        ui.button("Refresh Starters", on_click=lambda: (_compute_starters(), starter_box.refresh())).props("outline dense size=sm no-caps")

                    @ui.refreshable
                    def starter_box() -> None:
                        if box.get("error"):
                            ui.label(box["error"]).classes("text-xs text-red-700 bg-red-50 border border-red-200 rounded p-1.5 mb-2")
                            return
                        bb = box.get("budget_band")
                        if bb is not None:
                            import numpy as _np

                            max_nf_s = f"{float(_np.min(bb.max_nf_db)):.2f} dB" if _np.all(_np.isfinite(bb.max_nf_db)) else "INFEASIBLE"
                            min_iip3_s = f"{float(_np.max(bb.min_iip3_dbm)):.2f} dBm" if _np.all(_np.isfinite(bb.min_iip3_dbm)) else "INFEASIBLE"
                            ui.label(
                                f"Top-Down Budget: Max NF={max_nf_s} · Min IIP3={min_iip3_s}"
                            ).classes("text-xs text-blue-900 bg-blue-50 border border-blue-200 rounded p-1.5 mb-2")
                        sugs = box.get("suggestions") or []
                        if sugs:
                            idx = min(int(box.get("selected_arch_idx", 0)), len(sugs) - 1)
                            sel_kind = sugs[idx].architecture_kind

                            def _pick_arch(kind_key: str) -> None:
                                for i, s in enumerate(sugs):
                                    if s.architecture_kind == kind_key:
                                        box["selected_arch_idx"] = i
                                        break
                                starter_box.refresh()

                            render_architecture_suggestion_cards(
                                sugs,
                                sel_kind,
                                on_select=_pick_arch,
                                allow_manual=False,
                                compact=True,
                            )

                    starter_box()

                with ui.tab_panel(t_empty).classes("p-1"):
                    ui.label("Creates a blank receiver with Antenna and optional terminal ADC seeded from the active Service.").classes("text-xs text-slate-600 mb-2")
                    ui.checkbox(
                        "Include terminal ADC endpoint",
                        value=True,
                        on_change=lambda e: box.__setitem__("include_adc", bool(e.value)),
                    ).classes("text-xs")

                with ui.tab_panel(t_preset).classes("p-1"):
                    ui.select(
                        options=preset_option_labels(all_presets),
                        value=box["preset_name"],
                        label="Bundled Preset",
                        on_change=lambda e: box.__setitem__("preset_name", str(e.value)),
                    ).props("outlined dense").classes("w-full")

                with ui.tab_panel(t_copy).classes("p-1"):
                    if not standalone_slots:
                        ui.label("No standalone designs currently open.").classes("text-xs text-slate-500")
                    else:
                        ui.select(
                            options={sl.slot_id: sl.doc.name for sl in standalone_slots},
                            value=box["copy_slot_id"],
                            label="Open Standalone Design",
                            on_change=lambda e: box.__setitem__("copy_slot_id", str(e.value)),
                        ).props("outlined dense").classes("w-full")

        tabs.on_value_change(lambda e: box.__setitem__("mode", str(e.value)))

        def _commit() -> None:
            err_banner.classes(add="hidden")
            try:
                mode = str(box["mode"])
                nat_plane = str(box["native_plane_id"]).strip() or (req_plane or "p_native")
                map_plane = req_plane if box["direct_map"] else None
                if mode == "starter":
                    if box.get("error"):
                        raise ValueError(str(box["error"]))
                    sugs = box.get("suggestions") or []
                    if not sugs:
                        raise ValueError("No starter architecture generated.")
                    sug = sugs[int(box["selected_arch_idx"])]
                    spec: RequirementSpec = box["spec"]
                    starter_doc = DesignDocument(
                        name=str(box["label"] or sug.title),
                        chain=apply_starter_estimated_lna_noise_params(sug.chain),
                        scenario=EvaluationScenario(
                            f_min_hz=spec.f_min_hz,
                            f_max_hz=spec.f_max_hz,
                            rtbw_hz=spec.rtbw_hz,
                            rbw_hz=spec.rbw_hz,
                            snr_min_db=spec.ref_snr_db,
                        ),
                        requirements=DesignRequirements(spec=spec),
                    )
                    _, did = session.create_receiver_in_suite(
                        suite_slot_id,
                        mode="starter",
                        label=str(box["label"] or sug.title),
                        starter_doc=starter_doc,
                        native_plane_id=nat_plane,
                        direct_map_to_plane_id=map_plane,
                    )
                elif mode == "empty":
                    _, did = session.create_receiver_in_suite(
                        suite_slot_id,
                        mode="empty",
                        label=str(box["label"] or "Empty Receiver"),
                        include_adc=bool(box["include_adc"]),
                        native_plane_id=nat_plane,
                        direct_map_to_plane_id=map_plane,
                    )
                elif mode == "preset":
                    _, did = session.create_receiver_in_suite(
                        suite_slot_id,
                        mode="preset",
                        label=str(box["label"] or box["preset_name"]),
                        preset_name=str(box["preset_name"]),
                        native_plane_id=nat_plane,
                        direct_map_to_plane_id=map_plane,
                    )
                elif mode == "copy_slot":
                    _, did = session.create_receiver_in_suite(
                        suite_slot_id,
                        mode="copy_slot",
                        label=str(box["label"] or "Copied Receiver"),
                        source_slot_id=box["copy_slot_id"],
                        native_plane_id=nat_plane,
                        direct_map_to_plane_id=map_plane,
                    )
                else:
                    return
            except Exception as exc:
                err_banner.set_text(f"Create receiver failed: {exc}")
                err_banner.classes(remove="hidden")
                ui.notify(f"Create receiver failed: {exc}", type="negative")
                return
            dlg.close()
            ctx.on_schedule_suite_eval(suite_slot_id)
            if on_created is not None:
                on_created(did)
            else:
                ctx.on_drill_into_suite_member(suite_slot_id, did)

        with ui.row().classes("w-full justify-end gap-2 px-4 py-2.5 border-t border-slate-200 bg-white sticky bottom-0 z-10 shrink-0"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense")
            ui.button("Create & Open Receiver", icon="add", on_click=_commit).props("unelevated color=primary dense")
    dlg.open()


def render_stage_structural_actions(
    session: WorkbenchSession,
    slot_id: str,
    stage: RFNode,
    *,
    on_changed: Callable[[], None],
) -> None:
    """Render routine structural controls for a guided DesignDocument stage."""
    with ui.row().classes("w-full gap-1 mb-3 flex-wrap"):
        ui.button(
            "Un-bypass" if stage.bypassed else "Bypass",
            on_click=lambda: _safe_exec(lambda: session.bypass_stage(slot_id, stage.id, not stage.bypassed), on_changed),
        ).props("dense outline")
        ui.button(
            "Left",
            icon="arrow_back",
            on_click=lambda: _safe_exec(lambda: session.move_stage(slot_id, stage.id, -1), on_changed),
        ).props("dense outline")
        ui.button(
            "Right",
            icon="arrow_forward",
            on_click=lambda: _safe_exec(lambda: session.move_stage(slot_id, stage.id, +1), on_changed),
        ).props("dense outline")
        ui.button(
            "Add Before",
            icon="add",
            on_click=lambda: open_add_stage_dialog(session, slot_id, before_id=stage.id, on_changed=on_changed),
        ).props("dense outline")
        ui.button(
            "Replace Type",
            icon="swap_horiz",
            on_click=lambda: open_replace_stage_dialog(session, slot_id, stage, on_changed=on_changed),
        ).props("dense outline")
        ui.button(
            "Delete",
            icon="delete",
            color="negative",
            on_click=lambda: _safe_exec(lambda: session.delete_stage(slot_id, stage.id), on_changed),
        ).props("dense outline")


def render_stage_evidence_panel(
    session: WorkbenchSession,
    slot_id: str,
    stage: RFNode,
    *,
    on_changed: Callable[[], None],
    on_compare_open: Callable[[], None],
) -> None:
    """Render per-parameter evidence provenance, active NF source, and revision actions."""
    slot = session.slots[slot_id]
    nf_src_consumed = (
        slot.last_record.stage_evidence_summary
        if slot.last_record is not None
        else []
    )
    stage_ev = next((s for s in nf_src_consumed if s.stage_id == stage.id), None)

    with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2 mb-2 gap-1"):
        ui.label("Parameter Evidence & Active Solver Source").classes("text-xs font-bold text-slate-800")
        if stage_ev is not None:
            ui.label(f"Active NF source consumed: {stage_ev.nf_source_used}").classes(
                "text-[11px] font-semibold text-blue-900"
            )
        for grp in ("s_params", "nf", "iip3", "p1db", "p_max_cw"):
            prov = stage.get_param_provenance(grp)
            span_txt = (
                f" [{prov.freq_span_hz[0]/1e6:g}–{prov.freq_span_hz[1]/1e6:g} MHz]"
                if prov.freq_span_hz is not None
                else ""
            )
            synth_txt = " · synthetic" if prov.is_synthetic else ""
            origin = bench_nf_origin(slot.doc, stage) if grp == "nf" else None
            source = origin.replace("_", " ") if origin is not None else prov.source
            ui.label(f"{grp}: {source}{span_txt}{synth_txt}").classes("text-[11px] text-slate-700")
        if isinstance(stage, LNA) and stage.nf_vs_freq_hz:
            ui.label(
                f"Bench NF source condition: {stage.nf_table_source_condition or 'matched_50ohm'}"
                + (f" ({stage.nf_table_source_z0_ohm:g} Ω)" if stage.nf_table_source_z0_ohm else "")
            ).classes("text-[11px] text-slate-700")

        if isinstance(stage, Mixer):
            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                ui.button(
                    "Add Mixer Spur Data", icon="table_chart",
                    on_click=lambda: open_mixer_spur_dialog(session, slot_id, stage, on_applied=on_changed),
                ).props("outline dense")
                if not stage.spur_tables:
                    description = "Legacy spur levels" if stage.spur_table_dbc else "Estimated spur levels"
                    ui.label(description).classes("text-xs text-slate-600")
                for index, table in enumerate(stage.spur_tables or ()):
                    ui.button(
                        f"{table.source_ref} · {len(table.rows)} products",
                        on_click=lambda i=index: open_mixer_spur_dialog(
                            session, slot_id, stage, table_index=i, on_applied=on_changed,
                        ),
                    ).props("flat dense no-caps")

        with ui.row().classes("w-full gap-1 mt-1 flex-wrap"):
            if hasattr(stage, "s2p_path"):
                ui.button(
                    "Attach .s2p / Replace Part",
                    icon="upload_file",
                    on_click=lambda: open_s2p_or_replace_dialog(
                        session,
                        slot_id,
                        stage,
                        on_applied=on_changed,
                        on_applied_and_compare=on_compare_open,
                    ),
                ).props("outline dense size=sm no-caps color=primary")
            if isinstance(stage, LNA):
                ui.button(
                    "Attach Bench NF Table",
                    icon="table_chart",
                    on_click=lambda: open_bench_nf_dialog(
                        session,
                        slot_id,
                        stage,
                        on_applied=on_changed,
                        on_applied_and_compare=on_compare_open,
                    ),
                ).props("outline dense size=sm no-caps color=teal")
            elif stage.is_passive:
                if isinstance(stage, Filter):
                    passive_msg = "Passive filter NF follows modeled loss & physical temperature."
                elif isinstance(stage, Mixer):
                    passive_msg = "Passive mixer NF follows modeled conversion loss & intrinsic noise model."
                else:
                    passive_msg = "Passive stage NF follows modeled loss & physical temperature."
                ui.label(passive_msg).classes("text-[10px] text-slate-500")
            if getattr(stage, "s2p_path", None) is not None:
                has_embedded = any(
                    b.stage_id == stage.id and b.field_name == "s2p_path" and b.artifact_id in slot.doc.artifacts
                    for b in slot.doc.evidence_bindings
                )
                if not has_embedded and not stage.s2p_path.exists():  # type: ignore[union-attr]
                    ui.button(
                        "Relink Missing .s2p",
                        icon="link",
                        color="warning",
                        on_click=lambda: open_relink_artifact_dialog(
                            session, slot_id, stage, field_name="s2p_path", on_relinked=on_changed
                        ),
                    ).props("unelevated dense size=sm no-caps")


def render_adc_drawer_actions(
    session: WorkbenchSession,
    slot_id: str,
    *,
    on_changed: Callable[[], None],
) -> None:
    """Render terminal ADC .s1p attachment and removal actions."""
    with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
        ui.button(
            "Attach ADC .s1p",
            icon="upload_file",
            on_click=lambda: open_adc_s1p_dialog(session, slot_id, on_applied=on_changed),
        ).props("dense outline color=primary")
        ui.button(
            "Remove ADC Endpoint",
            icon="delete_outline",
            color="negative",
            on_click=lambda: _safe_exec(lambda: session.delete_adc(slot_id), on_changed),
        ).props("dense outline")


def _safe_exec(fn: Callable[[], object], on_changed: Callable[[], None]) -> None:
    try:
        fn()
    except Exception as exc:
        ui.notify(str(exc), type="negative")
        return
    on_changed()
