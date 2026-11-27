"""Structured Browser Editors for LOTree (lo1/lo2/adc_clk) and CalTree.

Zero RF physics math: edits Pydantic ``LOTree`` / ``CalTree`` models directly via ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from nicegui import ui

from corede.engine import (
    CalTree,
    GenericCoupler,
    GenericLO,
    GenericSplitter,
    LOBranch,
    LOTree,
)
from corede.ui.toolbar import WorkbenchUIContext


def _default_lo_tree(lo_id: Literal["lo1", "lo2", "adc_clk"], n_channels: int) -> LOTree:
    f_hz = 1.0e9 if lo_id != "adc_clk" else 3.0e9
    return LOTree(
        id=f"{lo_id}_tree",
        name=f"{lo_id.upper()} Distribution Tree",
        lo_id=lo_id,
        source=GenericLO(f"{lo_id}_src", freq_hz=f_hz, power_dbm=13.0),
        splitter=GenericSplitter(f"{lo_id}_spl", n_ways=max(2, n_channels), insertion_loss_db=3.5),
        branches=[LOBranch(channel_id=f"CH{i + 1}", path_delay_s=0.0, phase_offset_deg=0.0) for i in range(n_channels)],
        mixer_lo_drive_nom_dbm=7.0 if lo_id != "adc_clk" else 4.0,
    )


def _default_cal_tree() -> CalTree:
    return CalTree(
        id="cal_tree_1",
        name="Internal DF Calibration Tree",
        coupler=GenericCoupler("cal_cpl", coupling_db=20.0, directivity_db=20.0, insertion_loss_db=0.4),
    )


def render_coherence_tree_editors(
    ctx: WorkbenchUIContext,
    slot_id: str,
    *,
    on_changed: Callable[[], None],
) -> None:
    """Render collapsible browser editors for lo1_tree, lo2_tree, adc_clk_tree, and cal_tree."""
    session = ctx.session
    sl = session.slots.get(slot_id)
    if sl is None:
        return
    coh = sl.doc.coherence

    with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
        ui.label("Scope 2 — Distribution & Calibration Trees (LOTree / CalTree)").classes(
            "text-sm font-bold text-slate-800 mb-1"
        )
        ui.label(
            "Configure shared LO1, LO2, ADC-clock distribution branches and internal DF calibration injection."
        ).classes("text-xs text-slate-600 mb-2")

        for field_name, lo_id, label in (
            ("lo1_tree", "lo1", "LO1 Distribution Tree"),
            ("lo2_tree", "lo2", "LO2 Distribution Tree"),
            ("adc_clk_tree", "adc_clk", "ADC Clock Distribution Tree"),
        ):
            tree: LOTree | None = getattr(coh, field_name, None)
            with ui.expansion(
                f"{label}: {'Configured (' + str(len(tree.branches)) + ' branches)' if tree is not None else 'Not Configured'}",
                icon="account_tree",
                value=False,
            ).classes("w-full border border-slate-200 rounded mb-1.5 bg-slate-50"):
                with ui.column().classes("w-full p-2 gap-2"):
                    if tree is None:
                        ui.button(
                            f"Create Default {label}",
                            icon="add",
                            on_click=lambda fn=field_name, lid=lo_id: (
                                session.update_coherence_tree(slot_id, fn, _default_lo_tree(lid, coh.n_channels)),  # type: ignore[arg-type]
                                on_changed(),
                            ),
                        ).props("outline dense size=sm no-caps color=primary")
                    else:
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                            ui.label(
                                f"Source: {tree.source.id} ({tree.source.freq_hz/1e6:g} MHz, {tree.source.power_dbm:g} dBm) · "
                                f"Splitter: {tree.splitter.n_ways if tree.splitter else 'None'}-way"
                            ).classes("text-xs text-slate-700")
                            ui.button(
                                "Remove Tree",
                                icon="delete",
                                color="negative",
                                on_click=lambda fn=field_name: (
                                    session.update_coherence_tree(slot_id, fn, None),  # type: ignore[arg-type]
                                    on_changed(),
                                ),
                            ).props("flat dense size=sm no-caps")

                        with ui.row().classes("w-full gap-2 flex-wrap"):
                            src_f = ui.number("Source Freq (MHz)", value=float(tree.source.freq_hz) / 1e6, min=0.1, step=10.0).props("outlined dense").classes("w-36")
                            src_p = ui.number("Source Power (dBm)", value=float(tree.source.power_dbm), step=1.0).props("outlined dense").classes("w-36")
                            drv_nom = ui.number(
                                "Target Drive (dBm)",
                                value=float(tree.mixer_lo_drive_nom_dbm) if tree.mixer_lo_drive_nom_dbm is not None else 7.0,
                                step=1.0,
                            ).props("outlined dense").classes("w-36")
                            spl_il = ui.number(
                                "Splitter IL (dB)",
                                value=float(tree.splitter.insertion_loss_db) if tree.splitter is not None else 3.5,
                                min=0.0,
                                step=0.2,
                            ).props("outlined dense").classes("w-32")

                        branch_drafts: list[dict[str, float]] = [
                            {"delay_ps": float(br.path_delay_s) * 1e12, "phase_deg": float(br.phase_offset_deg)}
                            for br in tree.branches
                        ]
                        for b_idx, br in enumerate(tree.branches):
                            with ui.row().classes("w-full items-center gap-2 flex-wrap bg-white border border-slate-200 rounded p-1.5"):
                                ui.label(f"{br.channel_id} ({len(br.stages)} stage(s))").classes("text-xs font-semibold w-28")
                                ui.number(
                                    "Path Delay (ps)",
                                    value=branch_drafts[b_idx]["delay_ps"],
                                    step=1.0,
                                    on_change=lambda e, i=b_idx: branch_drafts[i].__setitem__("delay_ps", float(e.value or 0.0)),
                                ).props("outlined dense").classes("w-32")
                                ui.number(
                                    "Phase Offset (deg)",
                                    value=branch_drafts[b_idx]["phase_deg"],
                                    step=1.0,
                                    on_change=lambda e, i=b_idx: branch_drafts[i].__setitem__("phase_deg", float(e.value or 0.0)),
                                ).props("outlined dense").classes("w-32")

                        def _save_lo_tree(
                            fn: str = field_name,
                            cur_tree: LOTree = tree,
                            w_f: Any = src_f,
                            w_p: Any = src_p,
                            w_d: Any = drv_nom,
                            w_il: Any = spl_il,
                            b_d: list[dict[str, float]] = branch_drafts,
                        ) -> None:
                            new_src = cur_tree.source.model_copy(
                                update={"freq_hz": float(w_f.value or 1000.0) * 1e6, "power_dbm": float(w_p.value or 13.0)}
                            )
                            new_spl = (
                                cur_tree.splitter.model_copy(update={"insertion_loss_db": float(w_il.value or 0.0)})
                                if cur_tree.splitter is not None
                                else None
                            )
                            new_brs = [
                                br.model_copy(
                                    update={
                                        "path_delay_s": max(0.0, float(b_d[idx]["delay_ps"]) * 1e-12),
                                        "phase_offset_deg": float(b_d[idx]["phase_deg"]),
                                    }
                                )
                                for idx, br in enumerate(cur_tree.branches)
                            ]
                            upd_tree = cur_tree.model_copy(
                                update={
                                    "source": new_src,
                                    "splitter": new_spl,
                                    "branches": new_brs,
                                    "mixer_lo_drive_nom_dbm": float(w_d.value) if w_d.value is not None else None,
                                }
                            )
                            session.update_coherence_tree(slot_id, fn, upd_tree)  # type: ignore[arg-type]
                            on_changed()

                        ui.button("Apply Tree Changes", icon="check", on_click=_save_lo_tree).props(
                            "unelevated color=primary dense size=sm no-caps"
                        )

        # CalTree Editor
        cal: CalTree | None = coh.cal_tree
        with ui.expansion(
            f"Internal DF Calibration Tree (CalTree): {'Configured' if cal is not None else 'Not Configured'}",
            icon="build_circle",
            value=False,
        ).classes("w-full border border-slate-200 rounded bg-slate-50"):
            with ui.column().classes("w-full p-2 gap-2"):
                if cal is None:
                    ui.button(
                        "Create Default CalTree",
                        icon="add",
                        on_click=lambda: (
                            session.update_coherence_tree(slot_id, "cal_tree", _default_cal_tree()),
                            on_changed(),
                        ),
                    ).props("outline dense size=sm no-caps color=primary")
                else:
                    ui.label("Calibrated RX vs Uncalibrated External Antenna/Heading Domains").classes(
                        "text-xs font-semibold text-indigo-900"
                    )
                    cal_box: dict[str, Any] = {
                        "coupling_db": float(cal.coupler.coupling_db),
                        "directivity_db": float(cal.coupler.directivity_db),
                        "antenna_isolated_during_cal": bool(cal.antenna_isolated_during_cal),
                        "cal_snr_db": float(cal.cal_snr_db),
                        "cal_cable_skew_ps": float(cal.cal_cable_skew_ps),
                        "antenna_manifold_error_deg": float(cal.antenna_manifold_error_deg),
                        "platform_heading_error_deg": float(cal.platform_heading_error_deg),
                    }
                    with ui.row().classes("w-full gap-2 flex-wrap"):
                        ui.number("Coupler Coupling (dB)", value=cal_box["coupling_db"], min=1.0, on_change=lambda e: cal_box.__setitem__("coupling_db", float(e.value or 20.0))).props("outlined dense").classes("w-36")
                        ui.number("Coupler Directivity (dB)", value=cal_box["directivity_db"], min=0.0, on_change=lambda e: cal_box.__setitem__("directivity_db", float(e.value or 20.0))).props("outlined dense").classes("w-36")
                        ui.number("Cal SNR (dB)", value=cal_box["cal_snr_db"], min=1.0, on_change=lambda e: cal_box.__setitem__("cal_snr_db", float(e.value or 40.0))).props("outlined dense").classes("w-32")
                        ui.number("Cal Cable Skew (ps)", value=cal_box["cal_cable_skew_ps"], min=0.0, on_change=lambda e: cal_box.__setitem__("cal_cable_skew_ps", float(e.value or 2.0))).props("outlined dense").classes("w-36")
                        ui.number("Manifold Error (deg, uncal)", value=cal_box["antenna_manifold_error_deg"], min=0.0, on_change=lambda e: cal_box.__setitem__("antenna_manifold_error_deg", float(e.value or 1.5))).props("outlined dense").classes("w-44")
                        ui.number("Heading Error (deg, uncal)", value=cal_box["platform_heading_error_deg"], min=0.0, on_change=lambda e: cal_box.__setitem__("platform_heading_error_deg", float(e.value or 0.2))).props("outlined dense").classes("w-44")
                    ui.checkbox(
                        "Antenna Isolated During Calibration",
                        value=cal_box["antenna_isolated_during_cal"],
                        on_change=lambda e: cal_box.__setitem__("antenna_isolated_during_cal", bool(e.value)),
                    ).classes("text-xs")

                    with ui.row().classes("w-full justify-between"):
                        ui.button(
                            "Remove CalTree",
                            icon="delete",
                            color="negative",
                            on_click=lambda: (session.update_coherence_tree(slot_id, "cal_tree", None), on_changed()),
                        ).props("flat dense size=sm no-caps")
                        ui.button(
                            "Apply CalTree Changes",
                            icon="check",
                            on_click=lambda: (
                                session.update_coherence_tree(
                                    slot_id,
                                    "cal_tree",
                                    cal.model_copy(
                                        update={
                                            "coupler": cal.coupler.model_copy(
                                                update={
                                                    "coupling_db": cal_box["coupling_db"],
                                                    "directivity_db": cal_box["directivity_db"],
                                                }
                                            ),
                                            "antenna_isolated_during_cal": cal_box["antenna_isolated_during_cal"],
                                            "cal_snr_db": cal_box["cal_snr_db"],
                                            "cal_cable_skew_ps": cal_box["cal_cable_skew_ps"],
                                            "antenna_manifold_error_deg": cal_box["antenna_manifold_error_deg"],
                                            "platform_heading_error_deg": cal_box["platform_heading_error_deg"],
                                        }
                                    ),
                                ),
                                on_changed(),
                            ),
                        ).props("unelevated color=primary dense size=sm no-caps")
