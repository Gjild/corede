"""Guided stage-editing dialogs and structural controls for DesignDocument chains.

Zero RF physics math: delegates all stage creation, ID allocation, replacement,
movement, bypass, deletion, and ADC endpoint handling to ``WorkbenchSession`` / ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from nicegui import ui

from corede.engine import LNA, RFNode, allocate_stage_id
from corede.ui.evidence_dialog import (
    open_adc_s1p_dialog,
    open_bench_nf_dialog,
    open_relink_artifact_dialog,
    open_s2p_or_replace_dialog,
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
    "cable": "Coax Cable",
}

FILTER_TOPOLOGY_OPTIONS: dict[str, str] = {
    "butterworth": "Butterworth",
    "chebyshev": "Chebyshev Type-I",
    "bessel": "Bessel",
}


def open_add_stage_dialog(
    session: WorkbenchSession,
    slot_id: str,
    *,
    before_id: str | None = None,
    on_changed: Callable[[], None],
) -> None:
    """Open a dialog to insert a generic LNA, Filter, Mixer, DSA, Balun, Limiter, Switch, or Cable."""
    slot = session.slots[slot_id]
    chain = slot.doc.chain
    state_box: dict[str, str] = {
        "kind": "lna",
        "filter_topology": "butterworth",
        "position": f"before:{before_id}" if before_id else "end",
    }
    pos_options: dict[str, str] = {"end": "End of analog chain (before ADC)"}
    for st in chain.stages:
        pos_options[f"before:{st.id}"] = f"Before {st.id} ({st.kind})"

    with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4"):
        ui.label("Add Generic Stage").classes("text-base font-bold text-slate-900 mb-2")

        @ui.refreshable
        def _preview_id() -> None:
            next_id = allocate_stage_id(chain, state_box["kind"])
            ui.label(f"New stage ID: {next_id}").classes("text-xs text-slate-500")

        ui.select(
            options=STAGE_KIND_OPTIONS,
            value=state_box["kind"],
            label="Stage Type",
            on_change=lambda e: (
                state_box.__setitem__("kind", str(e.value)),
                flt_row.set_visibility(state_box["kind"] == "filter"),
                _preview_id.refresh(),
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

        ui.select(
            options=pos_options,
            value=state_box["position"],
            label="Insert Position (ADC remains terminal)",
            on_change=lambda e: state_box.__setitem__("position", str(e.value)),
        ).props("outlined dense").classes("w-full mb-2")

        _preview_id()

        def _commit() -> None:
            pos = state_box["position"]
            b_id = pos.split(":", 1)[1] if pos.startswith("before:") else None
            topo: Literal["butterworth", "chebyshev", "bessel"] = state_box["filter_topology"]  # type: ignore[assignment]
            try:
                session.add_stage(slot_id, state_box["kind"], before_id=b_id, filter_topology=topo)
            except Exception as exc:
                ui.notify(f"Rejected stage addition: {exc}", type="negative")
                return
            dlg.close()
            on_changed()

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense")
            ui.button("Insert Stage", icon="add", on_click=_commit).props("unelevated color=primary dense")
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

    with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4"):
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
            ui.label(f"{grp}: {prov.source}{span_txt}{synth_txt}").classes("text-[11px] text-slate-700")
        if isinstance(stage, LNA) and stage.nf_vs_freq_hz:
            ui.label(
                f"Bench NF source condition: {stage.nf_table_source_condition or 'matched_50ohm'}"
                + (f" ({stage.nf_table_source_z0_ohm:g} Ω)" if stage.nf_table_source_z0_ohm else "")
            ).classes("text-[11px] text-slate-700")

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
                ui.label("Passive filter NF follows modeled loss & physical temperature.").classes(
                    "text-[10px] text-slate-500"
                )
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
