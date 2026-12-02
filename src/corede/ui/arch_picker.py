"""Shared Architecture Starter Picker & Noise-Parameter Patcher for Wizards and Suite Receiver Dialogs.

Provides consistent Nyquist-cleanliness badges, ADC/clock summaries, and provenance-tagged
estimated LNA noise parameters across ``New Design``, ``New SystemSuite`` Step 3, and
``+ New Receiver`` inside a SystemSuite.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from nicegui import ui

from corede.engine import Chain, LNA, ParameterProvenance, SuggestedArchitecture


def apply_starter_estimated_lna_noise_params(chain: Chain) -> Chain:
    """Populate provenance-tagged estimated noise & transfer parameters on starter stages.

    Ensures estimated starters evaluate provisionally under source mismatch and label
    synthesized scalar transfer parameters as ``estimated`` (not ``unknown``) while
    preserving ``Provisional · estimated`` governance status.
    """
    updated_stages = []
    changed = False
    for st in chain.stages:
        prov_map = dict(st.param_provenance)
        st_updates: dict[str, Any] = {}
        if not getattr(st, "is_sparam_backed", False) and (
            "s_params" not in prov_map or prov_map["s_params"].source == "unknown"
        ):
            prov_map["s_params"] = ParameterProvenance(
                source="estimated",
                origin="suite_starter_estimate",
                note="Synthesized starter transfer estimate; attach measured .s2p data to qualify.",
            )
            st_updates["param_provenance"] = prov_map
        if isinstance(st, LNA) and st.f_min_db is None and st.nf_db is not None:
            prov_map["nf"] = ParameterProvenance(
                source="estimated",
                origin="suite_starter_estimate",
                note="Estimated scalar noise parameters for initial sizing; replace with measured data.",
            )
            st_updates.update(
                {
                    "f_min_db": round(max(0.4, float(st.nf_db) - 0.15), 2),
                    "gamma_opt": complex(0.08, 0.04),
                    "rn_ohm": 10.0,
                    "param_provenance": prov_map,
                }
            )
        if st_updates:
            st = st.model_copy(update=st_updates)
            changed = True
        updated_stages.append(st)
    return chain.model_copy(update={"stages": updated_stages}) if changed else chain


_CHECK_LABELS: dict[str, str] = {
    "nyquist_digital_folding": "Nyquist Folding",
    "adc_clipping_headroom": "ADC Headroom",
    "adc_clock_skew_phase": "Clock-Skew Phase",
    "rf_delay_phase": "RF Delay Phase",
    "mixer_image_rejection": "Image Rejection",
    "lo_if_folding": "LO/IF Folding",
    "dual_if_folding": "Dual-IF Folding",
}


def render_architecture_suggestion_cards(
    suggestions: Sequence[SuggestedArchitecture],
    selected_key: str,
    on_select: Callable[[str], None],
    *,
    allow_manual: bool = False,
    compact: bool = False,
    on_add: Callable[[str], None] | None = None,
) -> None:
    """Render clickable architecture cards with live Nyquist-cleanliness badges."""
    pad = "p-2 mb-1.5" if compact else "p-3 mb-2"
    for sug in suggestions:
        key = sug.architecture_kind
        selected = selected_key == key
        border = "border-2 border-blue-600 bg-blue-50/40" if selected else "border border-slate-200 bg-white"
        with ui.card().classes(f"w-full {pad} cursor-pointer shadow-none {border}").on(
            "click", lambda k=key: on_select(k)
        ):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                title = f"{sug.title} ({len(sug.chain.stages)} stages)" if compact else sug.title
                ui.label(title).classes("text-xs font-bold text-slate-900" if compact else "text-sm font-bold text-slate-900")
                with ui.row().classes("items-center gap-1.5"):
                    if sug.nyquist_collisions_hz:
                        ui.badge(
                            f"Nyquist collision(s): {len(sug.nyquist_collisions_hz)}",
                            color="amber-3",
                            text_color="dark",
                        ).props("dense")
                    else:
                        ui.badge("Nyquist clean across band", color="positive").props("dense")
                    if on_add is not None:
                        ui.button(
                            "Add Starter",
                            icon="add",
                            on_click=lambda k=key: on_add(k),
                        ).props("unelevated color=primary dense size=xs no-caps").on("click.stop", lambda: None)
            ui.label(f"Path: {sug.conversion_path or sug.architecture_kind}").classes("text-xs text-slate-700")
            if sug.adc_assumption_summary:
                ui.label(f"ADC: {sug.adc_assumption_summary}").classes("text-[11px] text-slate-600")
            if sug.clock_assumption_summary:
                ui.label(f"Clock: {sug.clock_assumption_summary}").classes("text-[11px] text-slate-600")
            notes = sug.applicability_notes[:2] if compact else sug.applicability_notes
            for note in notes:
                note_l = note.lower()
                is_warn_note = (
                    bool(sug.nyquist_collisions_hz)
                    or ("warning" in note_l)
                    or ("collision" in note_l and "no nyquist boundary collision" not in note_l)
                )
                ui.label(note).classes(
                    "text-[11px] font-medium "
                    + ("text-amber-900" if is_warn_note else "text-emerald-700")
                )
            if sug.applicable_checks:
                with ui.row().classes("gap-1 flex-wrap mt-1"):
                    for chk in sug.applicable_checks:
                        ui.badge(_CHECK_LABELS.get(chk, chk.replace("_", " ").title()), color="blue-grey").props("outline dense")

    if allow_manual:
        m_sel = selected_key == "manual"
        m_border = "border-2 border-blue-600 bg-blue-50/40" if m_sel else "border border-slate-200 bg-white"
        with ui.card().classes(f"w-full {pad} cursor-pointer shadow-none {m_border}").on(
            "click", lambda: on_select("manual")
        ):
            ui.label("Manual / Blank Chain (Assemble Stages Manually)").classes(
                "text-xs font-bold text-slate-900" if compact else "text-sm font-bold text-slate-900"
            )
            ui.label("Starts with Antenna -> Generic LNA -> ADC; add or replace stages in the workbench.").classes(
                "text-xs text-slate-600"
            )


def preset_option_labels(presets: dict[str, Any]) -> dict[str, str]:
    """Return display labels for preset dropdowns annotating scalar-NF baseline readiness."""
    labels: dict[str, str] = {}
    for name, entry in presets.items():
        chain = entry[0] if isinstance(entry, tuple) else getattr(entry, "chain", None)
        has_scalar_only_lna = False
        if chain is not None:
            has_scalar_only_lna = any(
                isinstance(st, LNA) and st.f_min_db is None and st.nf_db is not None
                for st in chain.stages
            )
        labels[name] = f"{name} · scalar NF" if has_scalar_only_lna else name
    return labels
