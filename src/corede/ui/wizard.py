"""Guided 4-step New Design wizard for coherent two-channel receiver trade studies.

Zero RF physics math: delegates architecture synthesis and document creation
strictly to ``corede.engine`` and ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import Any, Literal

from nicegui import ui

from corede.engine import (
    ADC,
    Antenna,
    Chain,
    CoherenceSetup,
    GenericLNA,
    RequirementSpec,
    SuggestedArchitecture,
    create_generic_adc,
    suggest_architectures,
)
from corede.ui.session import OpenDesignSlot, WorkbenchSession


@dataclass
class _WizardDraft:
    name: str = "Candidate A"
    f_min_mhz: float = 2100.0
    f_max_mhz: float = 2300.0
    rtbw_mhz: float = 10.0
    rbw_khz: float = 1.0
    temp_nom_c: float = 25.0
    snr_min_db: float = 10.0
    max_blocker_dbm: float = -30.0
    grid_mode: Literal["adaptive", "fixed"] = "adaptive"
    n_points: int = 41
    linearity_mode: Literal["incoherent", "coherent"] = "incoherent"
    conservatism: Literal["nominal", "pdr_rss", "worst_case_revA"] = "nominal"
    t_ant_mode: Literal[
        "auto",
        "ieee_290k",
        "quiet_rural",
        "residential",
        "urban",
        "custom",
    ] = "auto"
    t_ant_custom_k: float = 290.0

    # Optional targets (blank / disabled by default -> zero verdict rows)
    enable_mds: bool = False
    target_mds_dbm: float = -129.0
    mds_t_min_c: float = 25.0
    mds_t_max_c: float = 25.0

    enable_field: bool = False
    target_field_uv_m: float = 3.0
    field_t_min_c: float = 25.0
    field_t_max_c: float = 25.0

    enable_sfdr3: bool = False
    target_sfdr3_db: float = 80.0
    sfdr3_t_min_c: float = 25.0
    sfdr3_t_max_c: float = 25.0

    enable_rf_delay: bool = False
    max_rf_delay_deg: float = 3.0
    rf_delay_rtbw_mhz: float = 10.0
    rf_delay_t_min_c: float = 25.0
    rf_delay_t_max_c: float = 25.0

    # Optional Pulsed-ELINT matched-filter parameters
    enable_pulsed_elint: bool = False
    pulse_width_ns: float = 100.0
    elint_pd: float = 0.9
    elint_pfa: float = 1e-6
    elint_n_pulses: int = 1
    target_elint_mds_dbm: float = -85.0

    # Architecture step
    pin_common_adc: bool = False
    pinned_adc_fs_ghz: float = 4.0
    pinned_adc_nsd: float = -153.0
    pinned_adc_pfs_dbm: float = 10.0
    selected_arch_key: str = "direct_rf"

    # Signal paths & coherence step
    n_antennas: int = 2
    n_channels: int = 2
    baseline_m: float = 0.5
    agc_mode: Literal["ganged", "independent"] = "ganged"
    clock_skew_ps: float = 0.0
    clock_skew_tempco_ps_per_c: float = 0.0
    rf_delay_ns: float = 0.0
    suggestions: list[SuggestedArchitecture] = field(default_factory=list)


def open_new_design_wizard(
    session: WorkbenchSession,
    *,
    on_created: Callable[[OpenDesignSlot], None],
) -> None:
    """Open the guided 4-step New Design dialog."""
    default_idx = len(session.slots) + 1
    draft = _WizardDraft(name=f"Design {chr(64 + default_idx) if default_idx <= 26 else default_idx}")

    def _build_brief_spec() -> RequirementSpec:
        f_lo = max(1e3, float(draft.f_min_mhz) * 1e6)
        f_hi = max(f_lo + 1e3, float(draft.f_max_mhz) * 1e6)
        return RequirementSpec(
            name=draft.name.strip() or "Untitled Design",
            f_min_hz=f_lo,
            f_max_hz=f_hi,
            rtbw_hz=max(1e3, float(draft.rtbw_mhz) * 1e6),
            rbw_hz=max(1.0, float(draft.rbw_khz) * 1e3),
            ref_snr_db=float(draft.snr_min_db),
            target_mds_dbm=float(draft.target_mds_dbm) if draft.enable_mds else None,
            target_field_uv_m=float(draft.target_field_uv_m) if draft.enable_field else None,
            sfdr3_db=float(draft.target_sfdr3_db) if draft.enable_sfdr3 else 75.0,
            temp_min_c=float(draft.temp_nom_c),
            temp_nom_c=float(draft.temp_nom_c),
            temp_max_c=float(draft.temp_nom_c),
            pulse_width_s=float(draft.pulse_width_ns) * 1e-9 if draft.enable_pulsed_elint else None,
            pd=float(draft.elint_pd) if draft.enable_pulsed_elint else None,
            pfa=float(draft.elint_pfa) if draft.enable_pulsed_elint else None,
            n_pulses=int(draft.elint_n_pulses) if draft.enable_pulsed_elint else None,
            target_elint_mds_dbm=float(draft.target_elint_mds_dbm) if draft.enable_pulsed_elint else None,
        )

    def _pinned_adc_or_none() -> ADC | None:
        if not draft.pin_common_adc:
            return None
        return create_generic_adc(
            "adc_common",
            fs_hz=max(1e6, float(draft.pinned_adc_fs_ghz) * 1e9),
            name=f"Pinned {draft.pinned_adc_fs_ghz:g} GSPS ADC",
        ).model_copy(
            update={
                "nsd_dbfs_hz": float(draft.pinned_adc_nsd),
                "p_fs_dbm": float(draft.pinned_adc_pfs_dbm),
            }
        )

    def _resolved_antenna() -> Antenna:
        if draft.t_ant_mode == "auto":
            mode: Literal[
                "ieee_290k",
                "quiet_rural",
                "residential",
                "urban",
                "custom",
            ] = "residential" if float(draft.f_min_mhz) < 300.0 else "ieee_290k"
        else:
            mode = draft.t_ant_mode
        return Antenna(
            id="ant1",
            name="Wideband RX Antenna",
            vswr=2.0,
            gain_type="ieee",
            gain_db=2.0,
            t_ant_mode=mode,
            t_ant_k=float(draft.t_ant_custom_k) if mode == "custom" else None,
        )

    def _selected_chain() -> Chain:
        if draft.selected_arch_key == "manual":
            spec = _build_brief_spec()
            ant = _resolved_antenna()
            adc = _pinned_adc_or_none() or create_generic_adc("adc1", fs_hz=max(3.0e9, 2.5 * spec.f_max_hz))
            return Chain(
                name=draft.name.strip() or "Manual Design",
                antenna=ant,
                stages=[GenericLNA("lna1", gain_db=18.0, nf_db=1.5, iip3_dbm=14.0, p1db_dbm=2.0)],
                adc=adc,
                rbw_hz=spec.rbw_hz,
                rtbw_hz=spec.rtbw_hz,
                snr_min_db=spec.ref_snr_db,
            )
        for s in draft.suggestions:
            if s.architecture_kind == draft.selected_arch_key:
                return s.chain.model_copy(deep=True)
        if draft.suggestions:
            return draft.suggestions[0].chain.model_copy(deep=True)
        return Chain(name=draft.name.strip() or "Blank Design", stages=[GenericLNA("lna1")])

    with ui.dialog().props("persistent") as dialog, ui.card().classes("w-full max-w-4xl p-4"):
        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label("New Design — Guided Coherent Trade Setup").classes("text-lg font-bold text-slate-900")
            ui.button(icon="close", on_click=dialog.close).props("flat dense")

        with ui.stepper().props("flat bordered").classes("w-full") as stepper:
            # ----------------------------------------------------------
            # Step 1: Requirements & Nominal Scenario
            # ----------------------------------------------------------
            with ui.step("Requirements"):
                ui.label("Enter frequency band, bandwidths, nominal assumptions, and optional enabled targets.").classes(
                    "text-xs text-slate-600 mb-2"
                )
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    ui.input("Design Name", value=draft.name, on_change=lambda e: setattr(draft, "name", str(e.value or ""))).props(
                        "outlined dense"
                    ).classes("w-56")
                    ui.number("f_min (MHz)", value=draft.f_min_mhz, min=0.1, step=50.0, on_change=lambda e: (setattr(draft, "f_min_mhz", float(e.value or 0.1)), tant_notice_box.refresh())).props(
                        "outlined dense"
                    ).classes("w-32")
                    ui.number("f_max (MHz)", value=draft.f_max_mhz, min=0.2, step=50.0, on_change=lambda e: setattr(draft, "f_max_mhz", float(e.value or 0.2))).props(
                        "outlined dense"
                    ).classes("w-32")
                    ui.number("RTBW (MHz)", value=draft.rtbw_mhz, min=0.001, step=1.0, on_change=lambda e: setattr(draft, "rtbw_mhz", float(e.value or 1.0))).props(
                        "outlined dense"
                    ).classes("w-32")
                    ui.number("RBW (kHz)", value=draft.rbw_khz, min=0.001, step=0.5, on_change=lambda e: setattr(draft, "rbw_khz", float(e.value or 1.0))).props(
                        "outlined dense"
                    ).classes("w-32")

                @ui.refreshable
                def tant_notice_box() -> None:
                    with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1.5"):
                        ui.select(
                            options={
                                "auto": "Auto (ITU-R P.372 <300 MHz, else 290 K)",
                                "ieee_290k": "IEEE 290 K (Thermal Only)",
                                "quiet_rural": "ITU-R P.372 Quiet Rural",
                                "residential": "ITU-R P.372 Residential",
                                "urban": "ITU-R P.372 Urban",
                                "custom": "Custom T_ant (K)",
                            },
                            value=draft.t_ant_mode,
                            label="Antenna Noise Model (T_ant)",
                            on_change=lambda e: (
                                setattr(draft, "t_ant_mode", str(e.value)),
                                tant_notice_box.refresh(),
                            ),
                        ).props("outlined dense").classes("w-72")
                        if draft.t_ant_mode == "custom":
                            ui.number(
                                "T_ant (K)",
                                value=draft.t_ant_custom_k,
                                min=1.0,
                                step=10.0,
                                on_change=lambda e: setattr(draft, "t_ant_custom_k", float(e.value or 290.0)),
                            ).props("outlined dense").classes("w-28")
                        if float(draft.f_min_mhz) < 300.0 and draft.t_ant_mode == "auto":
                            ui.badge(
                                "Auto ITU-R P.372: residential external noise active below 300 MHz",
                                color="info",
                            ).props("outline dense")

                tant_notice_box()

                with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5 mt-2"):
                    ui.label("Nominal Operating Scenario Assumptions (Visible & Editable)").classes(
                        "text-xs font-bold text-slate-700 mb-1"
                    )
                    with ui.row().classes("w-full gap-2 flex-wrap"):
                        def _on_nom_temp_change(val: Any) -> None:
                            if val is None:
                                return
                            t = float(val)
                            old_t = draft.temp_nom_c
                            draft.temp_nom_c = t
                            # Keep unedited nominal scopes aligned while inside Step 1
                            if math.isclose(draft.mds_t_min_c, old_t) and math.isclose(draft.mds_t_max_c, old_t):
                                draft.mds_t_min_c = draft.mds_t_max_c = t
                            if math.isclose(draft.field_t_min_c, old_t) and math.isclose(draft.field_t_max_c, old_t):
                                draft.field_t_min_c = draft.field_t_max_c = t
                            if math.isclose(draft.sfdr3_t_min_c, old_t) and math.isclose(draft.sfdr3_t_max_c, old_t):
                                draft.sfdr3_t_min_c = draft.sfdr3_t_max_c = t
                            if math.isclose(draft.rf_delay_t_min_c, old_t) and math.isclose(draft.rf_delay_t_max_c, old_t):
                                draft.rf_delay_t_min_c = draft.rf_delay_t_max_c = t
                            targets_box.refresh()

                        ui.number("Nominal Temp (°C)", value=draft.temp_nom_c, min=-55.0, max=125.0, step=5.0, on_change=lambda e: _on_nom_temp_change(e.value)).props(
                            "outlined dense"
                        ).classes("w-32")
                        ui.number("Ref SNR (dB)", value=draft.snr_min_db, min=0.0, max=40.0, step=1.0, on_change=lambda e: setattr(draft, "snr_min_db", float(e.value or 10.0))).props(
                            "outlined dense"
                        ).classes("w-28")
                        ui.number("Max Blocker (dBm)", value=draft.max_blocker_dbm, min=-90.0, max=20.0, step=2.0, on_change=lambda e: setattr(draft, "max_blocker_dbm", float(e.value or -30.0))).props(
                            "outlined dense"
                        ).classes("w-36")
                        ui.select({"adaptive": "Adaptive Grid", "fixed": "Fixed Grid"}, value=draft.grid_mode, label="Grid Mode", on_change=lambda e: setattr(draft, "grid_mode", e.value)).props(
                            "outlined dense"
                        ).classes("w-36")
                        ui.number("Grid Pts", value=draft.n_points, min=2, max=201, step=2, on_change=lambda e: setattr(draft, "n_points", int(e.value or 41))).props(
                            "outlined dense"
                        ).classes("w-24")
                        ui.select({"incoherent": "Incoherent IIP3", "coherent": "Coherent IIP3"}, value=draft.linearity_mode, label="Linearity", on_change=lambda e: setattr(draft, "linearity_mode", e.value)).props(
                            "outlined dense"
                        ).classes("w-36")

                with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5 mt-2"):
                    elint_row = ui.row().classes("w-full gap-2 flex-wrap mt-1")
                    elint_row.set_visibility(draft.enable_pulsed_elint)
                    ui.checkbox(
                        "Pulsed-ELINT Matched-Filter Mode (tau_p, Pd, Pfa, N_p)",
                        value=draft.enable_pulsed_elint,
                        on_change=lambda e: (
                            setattr(draft, "enable_pulsed_elint", bool(e.value)),
                            elint_row.set_visibility(bool(e.value)),
                        ),
                    ).classes("text-xs font-bold text-slate-700")
                    with elint_row:
                        ui.number("Pulse Width (ns)", value=draft.pulse_width_ns, min=1.0, step=10.0, on_change=lambda e: setattr(draft, "pulse_width_ns", float(e.value or 100.0))).props("outlined dense").classes("w-32")
                        ui.number("Pd", value=draft.elint_pd, min=0.1, max=0.999, step=0.05, on_change=lambda e: setattr(draft, "elint_pd", float(e.value or 0.9))).props("outlined dense").classes("w-24")
                        ui.number("Pfa", value=draft.elint_pfa, min=1e-12, max=0.1, step=1e-6, on_change=lambda e: setattr(draft, "elint_pfa", float(e.value or 1e-6))).props("outlined dense").classes("w-28")
                        ui.number("N Pulses", value=draft.elint_n_pulses, min=1, max=10000, step=1, on_change=lambda e: setattr(draft, "elint_n_pulses", int(e.value or 1))).props("outlined dense").classes("w-24")
                        ui.number("Target ELINT MDS (dBm)", value=draft.target_elint_mds_dbm, max=0.0, step=1.0, on_change=lambda e: setattr(draft, "target_elint_mds_dbm", float(e.value or -85.0))).props("outlined dense").classes("w-40")

                @ui.refreshable
                def targets_box() -> None:
                    with ui.card().classes("w-full border border-slate-200 p-2.5 mt-2"):
                        ui.label("Optional Performance Limits (Leave unchecked for no verdict rows; enabled targets save their required temperature scope)").classes(
                            "text-xs font-bold text-slate-700 mb-1"
                        )
                        # MDS
                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            mds_inputs = ui.row().classes("items-center gap-2 flex-wrap")
                            mds_inputs.set_visibility(draft.enable_mds)
                            ui.checkbox(
                                "Terminal MDS (<= dBm)",
                                value=draft.enable_mds,
                                on_change=lambda e: (
                                    setattr(draft, "enable_mds", bool(e.value)),
                                    setattr(draft, "mds_t_min_c", draft.temp_nom_c),
                                    setattr(draft, "mds_t_max_c", draft.temp_nom_c),
                                    mds_t_min_in.set_value(draft.temp_nom_c),
                                    mds_t_max_in.set_value(draft.temp_nom_c),
                                    mds_inputs.set_visibility(bool(e.value)),
                                ),
                            ).props("dense")
                            with mds_inputs:
                                ui.number("Limit (dBm)", value=draft.target_mds_dbm, step=1.0, on_change=lambda e: setattr(draft, "target_mds_dbm", float(e.value or -129.0))).props("outlined dense").classes("w-28")
                                mds_t_min_in = ui.number("Req T_min (°C)", value=draft.mds_t_min_c, step=5.0, on_change=lambda e: setattr(draft, "mds_t_min_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                                mds_t_max_in = ui.number("Req T_max (°C)", value=draft.mds_t_max_c, step=5.0, on_change=lambda e: setattr(draft, "mds_t_max_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                        # Field Sensitivity
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1"):
                            fld_inputs = ui.row().classes("items-center gap-2 flex-wrap")
                            fld_inputs.set_visibility(draft.enable_field)
                            ui.checkbox(
                                "Field Sensitivity (<= µV/m)",
                                value=draft.enable_field,
                                on_change=lambda e: (
                                    setattr(draft, "enable_field", bool(e.value)),
                                    setattr(draft, "field_t_min_c", draft.temp_nom_c),
                                    setattr(draft, "field_t_max_c", draft.temp_nom_c),
                                    fld_t_min_in.set_value(draft.temp_nom_c),
                                    fld_t_max_in.set_value(draft.temp_nom_c),
                                    fld_inputs.set_visibility(bool(e.value)),
                                ),
                            ).props("dense")
                            with fld_inputs:
                                ui.number("Limit (µV/m)", value=draft.target_field_uv_m, min=0.01, step=0.5, on_change=lambda e: setattr(draft, "target_field_uv_m", float(e.value or 3.0))).props("outlined dense").classes("w-28")
                                fld_t_min_in = ui.number("Req T_min (°C)", value=draft.field_t_min_c, step=5.0, on_change=lambda e: setattr(draft, "field_t_min_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                                fld_t_max_in = ui.number("Req T_max (°C)", value=draft.field_t_max_c, step=5.0, on_change=lambda e: setattr(draft, "field_t_max_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                        # SFDR3
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1"):
                            sfdr_inputs = ui.row().classes("items-center gap-2 flex-wrap")
                            sfdr_inputs.set_visibility(draft.enable_sfdr3)
                            ui.checkbox(
                                "Thermal SFDR3 (>= dB)",
                                value=draft.enable_sfdr3,
                                on_change=lambda e: (
                                    setattr(draft, "enable_sfdr3", bool(e.value)),
                                    setattr(draft, "sfdr3_t_min_c", draft.temp_nom_c),
                                    setattr(draft, "sfdr3_t_max_c", draft.temp_nom_c),
                                    sfdr_t_min_in.set_value(draft.temp_nom_c),
                                    sfdr_t_max_in.set_value(draft.temp_nom_c),
                                    sfdr_inputs.set_visibility(bool(e.value)),
                                ),
                            ).props("dense")
                            with sfdr_inputs:
                                ui.number("Limit (dB)", value=draft.target_sfdr3_db, min=20.0, step=1.0, on_change=lambda e: setattr(draft, "target_sfdr3_db", float(e.value or 80.0))).props("outlined dense").classes("w-28")
                                sfdr_t_min_in = ui.number("Req T_min (°C)", value=draft.sfdr3_t_min_c, step=5.0, on_change=lambda e: setattr(draft, "sfdr3_t_min_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                                sfdr_t_max_in = ui.number("Req T_max (°C)", value=draft.sfdr3_t_max_c, step=5.0, on_change=lambda e: setattr(draft, "sfdr3_t_max_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                        # RF Delay Phase
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1"):
                            rfd_inputs = ui.row().classes("items-center gap-2 flex-wrap")
                            rfd_inputs.set_visibility(draft.enable_rf_delay)
                            ui.checkbox(
                                "RF Delay Phase Excursion <= Limit (deg @ RTBW/2)",
                                value=draft.enable_rf_delay,
                                on_change=lambda e: (
                                    setattr(draft, "enable_rf_delay", bool(e.value)),
                                    setattr(draft, "rf_delay_rtbw_mhz", draft.rtbw_mhz),
                                    setattr(draft, "rf_delay_t_min_c", draft.temp_nom_c),
                                    setattr(draft, "rf_delay_t_max_c", draft.temp_nom_c),
                                    rfd_rtbw_in.set_value(draft.rtbw_mhz),
                                    rfd_t_min_in.set_value(draft.temp_nom_c),
                                    rfd_t_max_in.set_value(draft.temp_nom_c),
                                    rfd_inputs.set_visibility(bool(e.value)),
                                ),
                            ).props("dense")
                            with rfd_inputs:
                                ui.number("Limit (deg)", value=draft.max_rf_delay_deg, min=0.05, step=0.5, on_change=lambda e: setattr(draft, "max_rf_delay_deg", float(e.value or 3.0))).props("outlined dense").classes("w-28")
                                rfd_rtbw_in = ui.number("Target RTBW (MHz)", value=draft.rf_delay_rtbw_mhz, min=0.001, step=1.0, on_change=lambda e: setattr(draft, "rf_delay_rtbw_mhz", float(e.value or draft.rtbw_mhz))).props("outlined dense").classes("w-32")
                                rfd_t_min_in = ui.number("Req T_min (°C)", value=draft.rf_delay_t_min_c, step=5.0, on_change=lambda e: setattr(draft, "rf_delay_t_min_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")
                                rfd_t_max_in = ui.number("Req T_max (°C)", value=draft.rf_delay_t_max_c, step=5.0, on_change=lambda e: setattr(draft, "rf_delay_t_max_c", float(e.value or draft.temp_nom_c))).props("outlined dense").classes("w-28")

                targets_box()

                def _next_from_step1() -> None:
                    if not (0.0 < draft.f_min_mhz < draft.f_max_mhz):
                        ui.notify("Enter positive ordered frequency limits (f_min < f_max).", type="negative")
                        return
                    if not (draft.rtbw_mhz > 0.0 and draft.rbw_khz > 0.0):
                        ui.notify("RTBW and RBW must be positive.", type="negative")
                        return
                    arch_cards.refresh()
                    stepper.next()

                with ui.stepper_navigation():
                    ui.button("Next: Architecture", on_click=_next_from_step1).props("unelevated color=primary")

            # ----------------------------------------------------------
            # Step 2: Architecture Starters
            # ----------------------------------------------------------
            with ui.step("Architecture"):
                @ui.refreshable
                def arch_cards() -> None:
                    spec = _build_brief_spec()
                    sug_error: str | None = None
                    try:
                        draft.suggestions = suggest_architectures(spec, antenna=_resolved_antenna(), adc=_pinned_adc_or_none())
                    except Exception as exc:
                        draft.suggestions = []
                        draft.selected_arch_key = "manual"
                        sug_error = str(exc)
                    if draft.selected_arch_key not in {s.architecture_kind for s in draft.suggestions} | {"manual"}:
                        draft.selected_arch_key = draft.suggestions[0].architecture_kind if draft.suggestions else "manual"

                    if sug_error is not None:
                        ui.label(
                            f"Could not generate starter architectures: {sug_error}. "
                            "You can adjust the brief or continue with a Manual / Blank Chain below."
                        ).classes("w-full text-xs text-red-800 bg-red-50 border border-red-300 rounded p-2 mb-2")

                    with ui.row().classes("w-full items-center gap-3 flex-wrap mb-2"):
                        ui.checkbox(
                            "Pin same ADC across candidates",
                            value=draft.pin_common_adc,
                            on_change=lambda e: (setattr(draft, "pin_common_adc", bool(e.value)), arch_cards.refresh()),
                        ).props("dense")
                        if draft.pin_common_adc:
                            ui.number("Shared fs (GHz)", value=draft.pinned_adc_fs_ghz, min=0.1, step=0.5, on_change=lambda e: (setattr(draft, "pinned_adc_fs_ghz", float(e.value or 4.0)), arch_cards.refresh())).props("outlined dense").classes("w-32")
                            ui.number("NSD (dBFS/Hz)", value=draft.pinned_adc_nsd, min=-175.0, max=-110.0, step=1.0, on_change=lambda e: (setattr(draft, "pinned_adc_nsd", float(e.value or -153.0)), arch_cards.refresh())).props("outlined dense").classes("w-32")
                            ui.number("P_FS (dBm)", value=draft.pinned_adc_pfs_dbm, min=-10.0, max=25.0, step=1.0, on_change=lambda e: (setattr(draft, "pinned_adc_pfs_dbm", float(e.value or 10.0)), arch_cards.refresh())).props("outlined dense").classes("w-28")

                    for sug in draft.suggestions:
                        selected = draft.selected_arch_key == sug.architecture_kind
                        border = "border-2 border-blue-600 bg-blue-50/40" if selected else "border border-slate-200 bg-white"
                        with ui.card().classes(f"w-full p-3 mb-2 cursor-pointer {border}").on(
                            "click", lambda k=sug.architecture_kind: (setattr(draft, "selected_arch_key", k), arch_cards.refresh())
                        ):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                ui.label(sug.title).classes("text-sm font-bold text-slate-900")
                                if sug.nyquist_collisions_hz:
                                    ui.badge(
                                        f"Nyquist collision(s): {len(sug.nyquist_collisions_hz)}",
                                        color="warning",
                                    ).props("dense")
                                else:
                                    ui.badge("Nyquist clean across band", color="positive").props("dense")
                            ui.label(f"Path: {sug.conversion_path or sug.architecture_kind}").classes("text-xs text-slate-700")
                            ui.label(f"ADC: {sug.adc_assumption_summary}").classes("text-[11px] text-slate-600")
                            ui.label(f"Clock: {sug.clock_assumption_summary}").classes("text-[11px] text-slate-600")
                            for note in sug.applicability_notes:
                                ui.label(note).classes(
                                    "text-[11px] font-medium "
                                    + ("text-amber-800" if sug.nyquist_collisions_hz else "text-emerald-700")
                                )
                            if sug.applicable_checks:
                                with ui.row().classes("gap-1 flex-wrap mt-1"):
                                    for chk in sug.applicable_checks:
                                        ui.badge(chk, color="blue-grey").props("outline dense")

                    # Manual / Blank option
                    m_sel = draft.selected_arch_key == "manual"
                    m_border = "border-2 border-blue-600 bg-blue-50/40" if m_sel else "border border-slate-200 bg-white"
                    with ui.card().classes(f"w-full p-3 cursor-pointer {m_border}").on(
                        "click", lambda: (setattr(draft, "selected_arch_key", "manual"), arch_cards.refresh())
                    ):
                        ui.label("Manual / Blank Chain (Assemble Stages Manually)").classes("text-sm font-bold text-slate-900")
                        ui.label("Starts with Antenna -> Generic LNA -> ADC; add or replace stages in the workbench.").classes(
                            "text-xs text-slate-600"
                        )

                arch_cards()
                with ui.stepper_navigation():
                    ui.button("Back", on_click=stepper.previous).props("flat")
                    ui.button("Next: Coherence", on_click=lambda: (review_panel.refresh(), stepper.next())).props(
                        "unelevated color=primary"
                    )

            # ----------------------------------------------------------
            # Step 3: Signal Paths & Coherence
            # ----------------------------------------------------------
            with ui.step("Signal Paths & Coherence"):
                @ui.refreshable
                def _step3_scope_note() -> None:
                    mode_lbl = "simultaneous" if draft.n_antennas == draft.n_channels else "time_multiplexed"
                    scope_lbl = (
                        "guided 2-element, 2-channel simultaneous scope"
                        if draft.n_antennas == 2 and draft.n_channels == 2
                        else f"extended array scope ({draft.n_antennas} Ant / {draft.n_channels} Ch {mode_lbl})"
                    )
                    ui.label(
                        f"Coherent model: one common signal path shared across {scope_lbl}."
                    ).classes("text-xs text-slate-700 mb-2")

                _step3_scope_note()
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    ui.number(
                        "Antennas",
                        value=draft.n_antennas,
                        min=2,
                        max=64,
                        step=1,
                        on_change=lambda e: (
                            setattr(draft, "n_antennas", max(2, int(e.value or 2))),
                            setattr(draft, "n_channels", min(draft.n_channels, draft.n_antennas)),
                            _step3_scope_note.refresh(),
                        ),
                    ).props("outlined dense").classes("w-28")
                    ui.number(
                        "Channels",
                        value=draft.n_channels,
                        min=1,
                        max=64,
                        step=1,
                        on_change=lambda e: (
                            setattr(draft, "n_channels", max(1, min(int(e.value or 2), draft.n_antennas))),
                            _step3_scope_note.refresh(),
                        ),
                    ).props("outlined dense").classes("w-28")
                    ui.number("Baseline (m)", value=draft.baseline_m, min=0.05, step=0.05, on_change=lambda e: setattr(draft, "baseline_m", float(e.value or 0.5))).props("outlined dense").classes("w-28")
                    ui.select({"ganged": "Ganged AGC", "independent": "Independent AGC"}, value=draft.agc_mode, label="AGC Mode", on_change=lambda e: setattr(draft, "agc_mode", e.value)).props("outlined dense").classes("w-36")
                with ui.row().classes("w-full gap-2 flex-wrap mt-2"):
                    ui.number("Rel Clock Skew (ps)", value=draft.clock_skew_ps, min=0.0, max=500.0, step=1.0, on_change=lambda e: setattr(draft, "clock_skew_ps", float(e.value or 0.0))).props("outlined dense").classes("w-40")
                    ui.number("Skew Tempco (ps/°C)", value=draft.clock_skew_tempco_ps_per_c, min=-20.0, max=20.0, step=0.1, on_change=lambda e: setattr(draft, "clock_skew_tempco_ps_per_c", float(e.value or 0.0))).props("outlined dense").classes("w-40")
                    ui.number("Rel RF Delay Spread (ns)", value=draft.rf_delay_ns, min=0.0, max=100.0, step=0.25, on_change=lambda e: setattr(draft, "rf_delay_ns", float(e.value or 0.0))).props("outlined dense").classes("w-44")
                ui.label(
                    "Note: Clock-skew phase and RTBW/2 RF-delay excursion are modeled phase mechanisms; "
                    "channel gain mismatch and calibration residuals remain explicit assumptions."
                ).classes("text-[11px] text-slate-500 mt-2")
                with ui.stepper_navigation():
                    ui.button("Back", on_click=stepper.previous).props("flat")
                    ui.button("Next: First Evaluation", on_click=lambda: (review_panel.refresh(), stepper.next())).props(
                        "unelevated color=primary"
                    )

            # ----------------------------------------------------------
            # Step 4: First Evaluation
            # ----------------------------------------------------------
            with ui.step("First Evaluation"):
                @ui.refreshable
                def review_panel() -> None:
                    enabled_list = []
                    if draft.enable_mds:
                        enabled_list.append(f"MDS <= {draft.target_mds_dbm:g} dBm ({draft.mds_t_min_c:+g}..{draft.mds_t_max_c:+g}°C)")
                    if draft.enable_field:
                        enabled_list.append(f"Field <= {draft.target_field_uv_m:g} µV/m ({draft.field_t_min_c:+g}..{draft.field_t_max_c:+g}°C)")
                    if draft.enable_sfdr3:
                        enabled_list.append(f"SFDR3 >= {draft.target_sfdr3_db:g} dB ({draft.sfdr3_t_min_c:+g}..{draft.sfdr3_t_max_c:+g}°C)")
                    if draft.enable_rf_delay:
                        enabled_list.append(f"RF Delay <= {draft.max_rf_delay_deg:g}° @ RTBW={draft.rf_delay_rtbw_mhz:g} MHz ({draft.rf_delay_t_min_c:+g}..{draft.rf_delay_t_max_c:+g}°C)")

                    with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-3 gap-1"):
                        ui.label(f"Design: {draft.name} ({draft.selected_arch_key})").classes("text-sm font-bold text-slate-900")
                        ui.label(
                            f"Band: {draft.f_min_mhz:g}–{draft.f_max_mhz:g} MHz | RTBW={draft.rtbw_mhz:g} MHz | "
                            f"RBW={draft.rbw_khz:g} kHz | T_nom={draft.temp_nom_c:+g} °C | SNR={draft.snr_min_db:g} dB | Blk={draft.max_blocker_dbm:g} dBm"
                        ).classes("text-xs text-slate-700")
                        ui.label(
                            f"Array: {draft.n_antennas} Ant / {draft.n_channels} Ch ({'simultaneous' if draft.n_antennas == draft.n_channels else 'time_multiplexed'}) | "
                            f"Clock Skew={draft.clock_skew_ps:g} ps (tempco {draft.clock_skew_tempco_ps_per_c:g} ps/°C) | RF Delay={draft.rf_delay_ns:g} ns"
                        ).classes("text-xs text-slate-700")
                        ui.label(
                            "Enabled Targets: " + (", ".join(enabled_list) if enabled_list else "None (no requirement verdict rows)")
                        ).classes("text-xs text-slate-700")

                review_panel()

                def _create_and_evaluate() -> None:
                    try:
                        targets: list[str] = []
                        scopes: dict[str, tuple[float, float]] = {}
                        if draft.enable_mds:
                            targets.append("MDS")
                            scopes["MDS"] = (float(draft.mds_t_min_c), float(draft.mds_t_max_c))
                        if draft.enable_field:
                            targets.append("FIELD_SENSITIVITY")
                            scopes["FIELD_SENSITIVITY"] = (float(draft.field_t_min_c), float(draft.field_t_max_c))
                        if draft.enable_sfdr3:
                            targets.append("SFDR3")
                            scopes["SFDR3"] = (float(draft.sfdr3_t_min_c), float(draft.sfdr3_t_max_c))
                        if draft.enable_rf_delay:
                            targets.append("RF_DELAY_PHASE")
                            scopes["RF_DELAY_PHASE"] = (float(draft.rf_delay_t_min_c), float(draft.rf_delay_t_max_c))

                        n_ch = max(1, int(draft.n_channels))
                        n_ant = max(n_ch, int(draft.n_antennas))
                        skew_vec = [0.0] * (n_ch - 1) + [float(draft.clock_skew_ps)] if n_ch >= 2 else [float(draft.clock_skew_ps)]
                        rf_vec = [0.0] * (n_ch - 1) + [float(draft.rf_delay_ns) * 1e-9] if n_ch >= 2 else [float(draft.rf_delay_ns) * 1e-9]

                        coh = CoherenceSetup(
                            n_antennas=n_ant,
                            n_channels=n_ch,
                            baseline_m=float(draft.baseline_m),
                            agc_mode=draft.agc_mode,
                            per_channel_clock_skew_ps=skew_vec,
                            clock_skew_tempco_ps_per_c=float(draft.clock_skew_tempco_ps_per_c),
                            per_channel_rf_delay_s=rf_vec,
                        )
                        slot = session.create_from_brief(
                            name=draft.name.strip() or "Untitled Design",
                            f_min_hz=float(draft.f_min_mhz) * 1e6,
                            f_max_hz=float(draft.f_max_mhz) * 1e6,
                            rtbw_hz=float(draft.rtbw_mhz) * 1e6,
                            rbw_hz=float(draft.rbw_khz) * 1e3,
                            chain=_selected_chain(),
                            temp_nom_c=float(draft.temp_nom_c),
                            snr_min_db=float(draft.snr_min_db),
                            max_blocker_dbm=float(draft.max_blocker_dbm),
                            grid_mode=draft.grid_mode,
                            n_points=int(draft.n_points),
                            linearity_mode=draft.linearity_mode,
                            conservatism_preset=draft.conservatism,
                            enabled_targets=targets,
                            target_mds_dbm=float(draft.target_mds_dbm) if draft.enable_mds else None,
                            target_field_uv_m=float(draft.target_field_uv_m) if draft.enable_field else None,
                            sfdr3_db=float(draft.target_sfdr3_db) if draft.enable_sfdr3 else None,
                            max_rf_delay_phase_deg=float(draft.max_rf_delay_deg) if draft.enable_rf_delay else None,
                            rf_delay_rtbw_hz=float(draft.rf_delay_rtbw_mhz) * 1e6 if draft.enable_rf_delay else None,
                            target_temp_scopes_c=scopes,
                            coherence=coh,
                            evaluate=not draft.enable_pulsed_elint,
                        )
                        if draft.enable_pulsed_elint:
                            session.set_pulsed_elint_params(
                                slot.slot_id,
                                enabled=True,
                                pulse_width_s=float(draft.pulse_width_ns) * 1e-9,
                                pd=float(draft.elint_pd),
                                pfa=float(draft.elint_pfa),
                                n_pulses=int(draft.elint_n_pulses),
                                target_elint_mds_dbm=float(draft.target_elint_mds_dbm),
                            )
                            session.evaluate_slot_sync(slot.slot_id)
                        dialog.close()
                        on_created(slot)
                    except Exception as exc:
                        ui.notify(f"Could not create design: {exc}", type="negative")

                with ui.stepper_navigation():
                    ui.button("Back", on_click=stepper.previous).props("flat")
                    ui.button("Create & Evaluate", icon="play_arrow", on_click=_create_and_evaluate).props(
                        "unelevated color=positive"
                    )

    dialog.open()
