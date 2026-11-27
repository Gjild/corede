"""Clean Project Hub landing workspace (SystemSuite projects, workspace files, standalone receivers, presets).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``WorkbenchUIContext``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nicegui import run, ui

from corede.designs.presets.elint_dual_superhet import get_elint_presets
from corede.designs.presets.sub6_baseline import get_presets
from corede.ui.toolbar import WorkbenchUIContext


def build_project_hub(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Render the Clean Project Hub landing view and return its refresh callable."""
    session = ctx.session
    presets = {**get_presets(), **get_elint_presets()}
    container = ui.column().classes("w-full gap-3 p-2")

    def _open_preset(name: str) -> None:
        try:
            sl = session.open_preset(name, evaluate=True)
            ctx.on_activate_slot(sl.slot_id, False)
            ui.notify(f"Opened preset '{name}'.", type="positive")
        except Exception as exc:
            ui.notify(f"Preset error: {exc}", type="negative")

    def _refresh() -> None:
        container.clear()
        with container:
            # Hero Action Cards
            with ui.card().classes("w-full p-4 bg-gradient-to-r from-slate-900 to-slate-800 text-white"):
                ui.label("corede — Coherent RF System & Receiver Workbench").classes("text-lg font-bold")
                ui.label(
                    "Start an installed-system SystemSuite project from receiver files and requirements, "
                    "open an existing workspace artifact, or launch a standalone receiver bench."
                ).classes("text-xs text-slate-300 mt-0.5 mb-3")
                with ui.row().classes("gap-2 flex-wrap"):
                    ui.button(
                        "New SystemSuite",
                        icon="hub",
                        on_click=ctx.on_open_new_suite,
                    ).props("unelevated color=primary no-caps")
                    ui.button(
                        "Open File",
                        icon="folder_open",
                        on_click=ctx.on_open_file_dialog,
                    ).props("outline color=white no-caps")
                    ui.button(
                        "New Design",
                        icon="add_circle",
                        on_click=ctx.on_open_new_design,
                    ).props("outline color=sky-3 no-caps")

            with ui.row().classes("w-full gap-3 flex-wrap items-stretch"):
                # Workspace Files Card
                if ctx.workspace_io is not None:
                    ws_files = ctx.workspace_io.list_workspace_files()
                    with ui.card().classes("flex-1 min-w-[340px] p-3 border border-slate-200"):
                        with ui.row().classes("w-full items-center justify-between mb-2"):
                            ui.label(f"Workspace Files ({ctx.workspace_io.root.name})").classes(
                                "text-sm font-bold text-slate-800"
                            )
                            ui.button(
                                "Refresh",
                                icon="refresh",
                                on_click=_refresh,
                            ).props("flat dense size=sm no-caps")
                        if not ws_files:
                            ui.label("No .corede-suite.json or .corede.json files found in workspace.").classes(
                                "text-xs text-slate-500"
                            )
                        else:
                            for entry in ws_files[:15]:
                                async def _open_ws(rel_p: str = entry.rel_path) -> None:
                                    try:
                                        raw = await run.io_bound(ctx.workspace_io.read_text, rel_p)  # type: ignore[union-attr]
                                        prepared = await run.io_bound(
                                            session.prepare_open_json_payload, raw, filename=Path(rel_p).name
                                        )
                                        ws_rel = (
                                            rel_p
                                            if (rel_p.endswith(".corede.json") or rel_p.endswith(".corede-suite.json"))
                                            else None
                                        )
                                        ctx.on_commit_prepared_open(prepared, ws_rel)
                                    except Exception as exc:
                                        ui.notify(f"Open failed: {exc}", type="negative")

                                with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1"):
                                    with ui.row().classes("items-center gap-1.5"):
                                        kind_col = "indigo" if entry.kind == "suite" else "blue-grey"
                                        ui.badge(entry.kind, color=kind_col).props("dense outline")
                                        ui.label(entry.rel_path).classes("text-xs text-slate-800")
                                    ui.button("Open", on_click=_open_ws).props("flat dense size=sm no-caps color=primary")

                # Quick-Start Receiver Presets Card
                with ui.card().classes("flex-1 min-w-[320px] p-3 border border-slate-200"):
                    ui.label("Quick-Start Standalone Receiver Presets").classes("text-sm font-bold text-slate-800 mb-2")
                    ui.label(
                        "Open a reference receiver chain directly in the 5-tab receiver workbench for bench studies or reuse."
                    ).classes("text-xs text-slate-600 mb-2")
                    with ui.row().classes("gap-1.5 flex-wrap"):
                        for p_name in presets:
                            ui.button(
                                p_name,
                                icon="memory",
                                on_click=lambda n=p_name: _open_preset(n),
                            ).props("outline dense size=sm no-caps color=primary")

            # Open Sessions Resume Card
            standalone_slots = [sl for sl in session.slots.values() if not sl.parent_suite_slot_id]
            if session.suite_slots or standalone_slots:
                with ui.card().classes("w-full p-3 border border-slate-200"):
                    ui.label("Open Sessions").classes("text-sm font-bold text-slate-800 mb-2")
                    with ui.row().classes("gap-2 flex-wrap"):
                        for ssid, ssl in session.suite_slots.items():
                            ui.button(
                                f"Suite: {ssl.suite.name}",
                                icon="hub",
                                on_click=lambda s=ssid: ctx.on_activate_suite_slot(s),
                            ).props("unelevated dense size=sm no-caps color=indigo")
                        for sid, sl in standalone_slots.items():
                            ui.button(
                                f"Design: {sl.doc.name}",
                                icon="stacked_line_chart",
                                on_click=lambda s=sid: ctx.on_activate_slot(s, True),
                            ).props("outline dense size=sm no-caps color=primary")

    _refresh()
    return _refresh
