"""SystemSuite Review Workspace — Reviewed Run Snapshot, Exports, and Trade Placeholder (Phase 4 completes Fork/Compare/Replay).

Zero RF physics math: delegates strictly to ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Callable

from nicegui import ui

from corede.ui.toolbar import WorkbenchUIContext


def build_suite_review_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Review workspace and return its refresh callable."""
    session = ctx.session

    @ui.refreshable
    def _panel() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            ui.label("No SystemSuite open.").classes("text-sm text-slate-500 p-4")
            return
        rec = s_slot.last_record
        exp_ctx = session.describe_suite_export_context(s_slot.slot_id)
        with ui.card().classes("w-full p-4"):
            ui.label(f"Review Package — {s_slot.suite.name}").classes("text-base font-bold text-slate-900 mb-1")
            if rec is None:
                ui.label("Evaluate the suite to capture a reviewed run record.").classes("text-xs text-slate-600")
                return
            ui.label(
                f"Verdict: {rec.overall_status.value} · Run ID: {rec.suite_run_id} · Authoring Snapshot: {rec.authoring_checkpoint}"
            ).classes("text-xs font-mono text-slate-700 mb-2")
            if exp_ctx.is_stale:
                ui.label(f"Stale Notice: {exp_ctx.stale_reason}").classes(
                    "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
                )
            with ui.row().classes("gap-2 flex-wrap"):
                ui.button(
                    "Export Stale Run JSON" if exp_ctx.is_stale else "Export Reviewed Run JSON",
                    icon="download",
                    on_click=lambda: (
                        lambda txt, fn: ui.download(txt.encode("utf-8"), filename=fn)
                    )(*session.build_suite_result_json(s_slot.slot_id)),
                ).props("outline dense no-caps color=primary")
                ui.button(
                    "Export Stale Run HTML" if exp_ctx.is_stale else "Export Offline Review HTML",
                    icon="description",
                    on_click=lambda: (
                        lambda h, fn: ui.download(h.encode("utf-8"), filename=fn)
                    )(*session.build_suite_report_html(s_slot.slot_id)),
                ).props("unelevated dense no-caps color=deep-purple")

    _panel()
    return _panel.refresh
