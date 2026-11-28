"""Unified thin NiceGUI 4.x RF-as-Code Workbench shell.

Rules enforced (.agents/rules/ui-nicegui.md & docs/SPEC.md §10):
- Zero RF physics math inside ui/: delegates strictly to engine/ and render/.
- Single source of truth: WorkbenchSession + OpenDesignSlot (no legacy WorkbenchState).
- Native NiceGUI Quasar cards for the responsive wrapping clickable stage chain.
- Preserves Plotly camera zoom via layout.uirevision = "constant".
- Per-user page state created inside @ui.page('/'); ui.run() guarded in main().
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nicegui import background_tasks, run, ui

from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import evaluate_design_with_details, evaluate_suite, import_legacy_workspace
from corede.ui.freq_plan_view import build_freq_plan_workspace
from corede.ui.project_hub import build_project_hub
from corede.ui.session import OpenDesignSlot, WorkbenchSession
from corede.ui.stage_editor import open_new_receiver_in_suite_dialog
from corede.ui.suite_brief import build_suite_brief_workspace
from corede.ui.suite_evaluate import build_suite_evaluate_workspace
from corede.ui.suite_review import build_suite_review_workspace
from corede.ui.suite_system import build_suite_system_workspace
from corede.ui.suite_wizard import open_new_suite_wizard
from corede.ui.tabs_audits import build_audits_workspace
from corede.ui.tabs_coherence import build_coherence_workspace
from corede.ui.tabs_design import EDITABLE_STAGE_FIELDS, build_design_workspace
from corede.ui.tabs_optimize import build_optimize_workspace
from corede.ui.tabs_signoff import build_signoff_workspace
from corede.ui.toolbar import WorkbenchUIContext, build_header_and_scenario_bar
from corede.ui.wizard import open_new_design_wizard
from corede.ui.workspace_io import WorkspaceDirManager, safe_filename

_WORKSPACE_STORAGE_KEY = "corede.workspace.v1"
WORKBENCH_WORKSPACES: tuple[str, ...] = ("design", "optimize", "audits", "coherence", "signoff", "suite")
_EDITABLE_STAGE_FIELDS = EDITABLE_STAGE_FIELDS
_safe_filename = safe_filename
_ACTIVE_WORKSPACE_DIR: Path | None = None

_HEAD_CSS_AND_JS = """
<style>
  .corede-stage-table :is(th, td):first-child {
    position: sticky; left: 0; z-index: 1; background: #fff; box-shadow: 1px 0 #e2e8f0;
  }
  .corede-stage-table th:first-child { background: #f8fafc; }
  .corede-stage-table tr:has(.corede-row-selected) td { background: #dbeafe; }
  #corede-stage-wrap { position: relative; padding: 8px; }
  #corede-stage-cards { display: flex; flex-wrap: wrap; gap: 10px; position: relative; z-index: 2; }
  .corede-stage-threads-host { position: absolute; inset: 0; pointer-events: none; z-index: 1; }
  svg.corede-stage-threads { width: 100%; height: 100%; display: block; }
  table.corede-rail-table { border-collapse: collapse; width: 100%; font-size: 12px; }
  table.corede-rail-table th, table.corede-rail-table td {
    border: 1px solid #e2e8f0; padding: 6px 10px; white-space: nowrap; text-align: right;
  }
  table.corede-rail-table th:first-child, table.corede-rail-table td:first-child,
  table.corede-rail-table th:last-child, table.corede-rail-table td:last-child { text-align: left; }
  table.corede-rail-table th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
  table.corede-rail-table tr.row-total td { font-weight: 700; background: #f1f5f9; }
  table.corede-rail-table tr.row-overcurrent td { background: #fef2f2; color: #991b1b; font-weight: 600; }
  @media (max-width: 680px) {
    .suite-findings-table .suite-findings-extra { display: none; }
    .suite-findings-table td:first-child { overflow-wrap: anywhere; }
    .suite-findings-table td:last-child { white-space: nowrap; padding-inline: 6px; }
    .suite-findings-table td:last-child .q-btn__content { white-space: nowrap; }
    .suite-findings-table table { table-layout: fixed; }
    .suite-findings-table th:first-child { width: 48%; }
    .suite-findings-table th:last-child { width: 67px; }
  }
</style>
<script>
  window.__coredeFocusSuite = function (id, scroll = true) {
    function focusWhenRendered(attempts) {
      const target = Array.from(document.querySelectorAll(`[data-suite-anchor="${CSS.escape(id)}"]`))
        .find(element => element.getClientRects().length);
      if (!target) {
        if (attempts > 0) requestAnimationFrame(() => focusWhenRendered(attempts - 1));
        return;
      }
      const header = document.querySelector('.q-header');
      const focusable = target.matches('input, button, [tabindex]')
        ? target : target.querySelector('input[role="combobox"], input:not([type="hidden"]), button');
      focusable?.focus({preventScroll: true});
      if (scroll) window.scrollBy({top: target.getBoundingClientRect().top - (header?.getBoundingClientRect().bottom || 0) - 8});
    }
    requestAnimationFrame(() => focusWhenRendered(12));
  };
  window.__coredeInitStageThreads = function () {
    const wrap = document.getElementById('corede-stage-wrap');
    const svg = document.getElementById('corede-stage-threads');
    if (!wrap || !svg) return;
    const cards = Array.from(wrap.querySelectorAll('[data-stage-id]'));
    if (cards.length < 2) { svg.innerHTML = ''; return; }
    const wRect = wrap.getBoundingClientRect();
    const lines = [];
    for (let i = 0; i < cards.length - 1; i++) {
      const a = cards[i].getBoundingClientRect();
      const b = cards[i + 1].getBoundingClientRect();
      const x1 = a.right - wRect.left;
      const y1 = a.top + a.height / 2 - wRect.top;
      const x2 = b.left - wRect.left;
      const y2 = b.top + b.height / 2 - wRect.top;
      if (Math.abs(y1 - y2) < 24 && x2 >= x1 - 4) {
        lines.push(`<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#94a3b8" stroke-width="2" />`);
      }
    }
    svg.innerHTML = lines.join('');
  };
  (function () {
    function patchPlotlyResize() {
      const p = window.Plotly && window.Plotly.Plots;
      if (!p || typeof p.resize !== 'function' || p.__coredeSafePatched) return !!p;
      const origResize = p.resize.bind(p);
      p.resize = function (gd) {
        if (!gd || gd.offsetParent === null || gd.clientWidth === 0 || gd.clientHeight === 0) {
          return Promise.resolve(gd);
        }
        return origResize(gd);
      };
      p.__coredeSafePatched = true;
      return true;
    }
    if (!patchPlotlyResize()) {
      const t = setInterval(function () {
        if (patchPlotlyResize()) clearInterval(t);
      }, 250);
      setTimeout(function () { clearInterval(t); }, 15000);
    }
  })();
</script>
"""


@ui.page("/")
def index() -> None:
    """Render the unified NiceGUI RF-as-Code Workbench page."""
    ui.page_title("corede — Coherent RF Receiver Chain Designer")
    ui.query("body").classes("bg-slate-50")
    ui.add_head_html(_HEAD_CSS_AND_JS)

    ws_io: WorkspaceDirManager | None = None
    if _ACTIVE_WORKSPACE_DIR is not None:
        ws_io = WorkspaceDirManager(_ACTIVE_WORKSPACE_DIR)

    session = WorkbenchSession()
    page_client = ui.context.client
    ctx = WorkbenchUIContext(session=session, workspace_io=ws_io, ui_mode="hub", active_workspace="hub")
    drawer_content_ref: dict[str, Any] = {}
    drawer = ui.right_drawer(value=False, bordered=True).props("width=380").classes("bg-white p-3")

    def _refresh_active_workspace() -> None:
        fn = ctx.workspace_refreshers.get(ctx.active_workspace)
        if fn is not None:
            fn()

    def _refresh_all(*, rebuild_drawer: bool = True) -> None:
        ctx.syncing_controls = True
        try:
            ctx.refresh_chrome()
            _refresh_active_workspace()
            if rebuild_drawer and "refresh" in drawer_content_ref:
                drawer_content_ref["refresh"]()
        finally:
            ctx.syncing_controls = False

    def _schedule_slot_eval(slot_id: str) -> None:
        slot = session.slots.get(slot_id)
        if slot is None:
            return
        ticket = session.begin_evaluation(slot_id)
        doc_snap = slot.doc
        mode_snap = slot.eval_mode

        async def _worker() -> None:
            outcome = None
            err: str | None = None
            try:
                outcome = await run.io_bound(evaluate_design_with_details, doc_snap, mode=mode_snap)
            except Exception as exc:
                err = str(exc)
            if getattr(page_client, "is_deleted", False):
                return
            with page_client:
                committed = session.commit_evaluation(ticket, outcome, error=err)
                if not committed:
                    return
                if session.active_slot_id == slot_id:
                    _refresh_all(rebuild_drawer=True)
                else:
                    ctx.refresh_chrome()

        background_tasks.create(_worker(), name=f"eval-{slot_id}")

    domain_failures: dict[tuple[str, str], tuple[tuple[int, int | None], str]] = {}

    def _ensure_domain_async(slot_id: str, domain: str) -> str | None:
        key = (slot_id, domain)
        slot = session.slots.get(slot_id)
        if slot is None or slot.is_evaluating:
            return None
        if slot.result_stale or slot.last_record is None:
            return slot.last_error or "A current design evaluation is required."

        def _request() -> tuple[int, int | None]:
            reference_idx = slot.freq_idx if domain in {"agc", "coherence_extras"} else None
            return slot.active_run_token, reference_idx

        request = _request()
        previous_failure = domain_failures.get(key)
        if previous_failure is not None and previous_failure[0] == request:
            return previous_failure[1]
        if key in ctx.in_flight_domains:
            return None
        domain_failures.pop(key, None)
        ctx.in_flight_domains.add(key)

        async def _worker() -> None:
            error = None
            try:
                caches = await run.io_bound(session.ensure_domain, slot_id, domain, evaluate_if_needed=False)  # type: ignore[arg-type]
                if caches is not None:
                    error = caches.errors.get(domain)
            except Exception as exc:
                error = str(exc)
            finally:
                ctx.in_flight_domains.discard(key)
            if getattr(page_client, "is_deleted", False):
                return
            if slot_id in session.slots and _request() == request:
                if not session.is_domain_fresh(slot_id, domain):  # type: ignore[arg-type]
                    domain_failures[key] = (request, error or "Audit result is unavailable.")
            if session.active_slot_id == slot_id:
                with page_client:
                    ctx.syncing_controls = True
                    try:
                        _refresh_active_workspace()
                    finally:
                        ctx.syncing_controls = False

        background_tasks.create(_worker(), name=f"domain-{slot_id}-{domain}")
        return None

    def _activate_slot(slot_id: str, evaluate_if_needed: bool = False) -> None:
        slot = session.switch_slot(slot_id)
        if evaluate_if_needed and (slot.last_record is None or slot.result_stale):
            session.evaluate_slot_sync(slot_id)
        if slot.parent_suite_slot_id and slot.parent_suite_slot_id in session.suite_slots:
            ctx.ui_mode = "suite"
            ctx.suite_tab = "receivers"
            ctx.active_workspace = "suite_receivers"
        else:
            ctx.ui_mode = "standalone"
            ctx.active_workspace = ctx.receiver_tab
        drawer.value = bool(slot.selected_stage_id)
        _refresh_all(rebuild_drawer=True)

    def _schedule_suite_eval(suite_slot_id: str) -> None:
        s_slot = session.suite_slots.get(suite_slot_id)
        if s_slot is None:
            return
        ticket = session.begin_suite_evaluation(suite_slot_id)
        suite_snap = s_slot.suite
        # Immediately reflect pending/stale status before spawning background work
        ctx.refresh_chrome()
        if ctx.active_workspace == "suite_evaluate" and session.active_suite_slot_id == suite_slot_id:
            for fn in ctx.suite_status_refreshers:
                fn()

        async def _worker() -> None:
            rec = None
            err: str | None = None
            try:
                rec = await run.io_bound(evaluate_suite, suite_snap)
            except Exception as exc:
                err = str(exc)
            if getattr(page_client, "is_deleted", False):
                return
            with page_client:
                committed = session.commit_suite_evaluation(ticket, rec, error=err)
                if not committed:
                    return
                ctx.refresh_chrome()
                if ctx.ui_mode == "suite" and session.active_suite_slot_id == suite_slot_id:
                    _refresh_active_workspace()
                    if ctx.suite_tab != "review":
                        ctx.workspace_refreshers["suite_review"]()

        background_tasks.create(_worker(), name=f"suite-eval-{suite_slot_id}")

    def _activate_suite_slot(suite_slot_id: str) -> None:
        session.switch_suite_slot(suite_slot_id)
        ctx.ui_mode = "suite"
        if ctx.suite_tab not in ("brief", "system", "receivers", "evaluate", "review"):
            ctx.suite_tab = "evaluate"
        for workspace in ("system", "review"):
            if workspace != ctx.suite_tab:
                ctx.workspace_refreshers[f"suite_{workspace}"]()
        ctx.on_switch_suite_tab(ctx.suite_tab)

    def _drill_into_suite_member(
        suite_slot_id: str,
        definition_id: str,
        *,
        case_id: str | None = None,
        service_id: str | None = None,
        instance_id: str | None = None,
        interface_id: str | None = None,
        stage_id: str | None = None,
        target_freq_hz: float | None = None,
        target_temp_c: float | None = None,
        sub_tab: str = "design",
    ) -> None:
        m_slot = session.drill_into_suite_member(
            suite_slot_id,
            definition_id,
            case_id=case_id,
            service_id=service_id,
            instance_id=instance_id,
            interface_id=interface_id,
            stage_id=stage_id,
            target_freq_hz=target_freq_hz,
            target_temp_c=target_temp_c,
            evaluate=False,
        )
        _schedule_slot_eval(m_slot.slot_id)
        ctx.ui_mode = "suite"
        ctx.suite_tab = "receivers"
        target_ws = sub_tab if sub_tab in ("design", "freq_plan", "optimize", "audits", "coherence", "signoff") else "design"
        ctx.receiver_tab = target_ws  # type: ignore[assignment]
        ctx.on_switch_suite_tab("receivers")
        ctx.on_switch_workspace(target_ws)
        _refresh_all(rebuild_drawer=False)
        if stage_id is not None and m_slot.selected_stage_id == stage_id:
            _select_stage(stage_id)

    def _on_slot_mutated(slot_id: str) -> None:
        sl = session.slots.get(slot_id)
        if sl is None:
            return
        _schedule_slot_eval(slot_id)
        if sl.parent_suite_slot_id and sl.parent_suite_slot_id in session.suite_slots:
            _schedule_suite_eval(sl.parent_suite_slot_id)
        if session.active_slot_id == slot_id:
            _refresh_all(rebuild_drawer=True)
        else:
            ctx.refresh_chrome()

    def _select_stage(stage_id: str | None, reveal: bool = True) -> None:
        sl = session.active_slot
        if sl is None:
            return
        sl.selected_stage_id = stage_id
        if stage_id is not None:
            sl.last_selected_stage_id = stage_id
        drawer.value = bool(reveal and stage_id is not None)
        if "refresh" in drawer_content_ref:
            drawer_content_ref["refresh"]()
        _refresh_active_workspace()

    def _open_new_design() -> None:
        open_new_design_wizard(
            session,
            on_created=lambda sl: _activate_slot(sl.slot_id, False),
        )

    def _open_new_suite() -> None:
        open_new_suite_wizard(
            session,
            workspace_io=ctx.workspace_io,
            on_created=lambda ssl: _activate_suite_slot(ssl.slot_id),
            on_evaluate=_schedule_suite_eval,
        )

    def _go_hub() -> None:
        ctx.ui_mode = "hub"
        ctx.active_workspace = "hub"
        drawer.value = False
        _refresh_all(rebuild_drawer=False)

    def _apply_prepared_open(prepared: dict[str, Any], *, ws_rel_path: str | None = None) -> None:
        res = session.commit_prepared_open(prepared, ws_rel_path=ws_rel_path)
        kind = res["kind"]
        if kind == "suite":
            ssl = res["slot"]
            _activate_suite_slot(ssl.slot_id)
            if ssl.last_error:
                ui.notify(
                    f"Opened suite '{ssl.suite.name}' in repair mode: {ssl.last_error}",
                    type="warning",
                    timeout=8000,
                )
            else:
                ui.notify(f"Opened suite '{ssl.suite.name}'.", type="positive")
        elif kind in ("design", "legacy_sidecar"):
            sl: OpenDesignSlot = res["slot"]
            _activate_slot(sl.slot_id, False)
            ui.notify(f"Opened '{sl.doc.name}'.", type="positive")
        elif kind == "legacy_workspace":
            opened = res["slots"]
            _activate_slot(opened[0].slot_id, False)
            ui.notify(f"Imported legacy workspace '{opened[0].doc.name}'.", type="positive")
        elif kind in ("comparison_replay", "comparison_inspection"):
            ctx.on_switch_workspace("optimize")
            ui.notify("Loaded comparison record.", type="positive")
        elif kind == "evaluation_result":
            ctx.on_switch_workspace("optimize")
            ui.notify(f"Imported result '{res['entry'].label}' for inspection.", type="info")
        elif kind in ("suite_result", "suite_comparison", "suite_replay"):
            ctx.ui_mode = "suite"
            ctx.suite_tab = "review"
            ctx.on_switch_suite_tab("review")
            _refresh_all(rebuild_drawer=False)
            ui.notify(f"Loaded read-only {kind.replace('_', ' ')}: '{res['entry'].label}'.", type="info")

    def _open_file_dialog() -> None:
        with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4"):
            ui.label("Open an editable suite or receiver, a reviewed run, a comparison, a replay bundle, or a legacy sidecar").classes("text-sm font-bold mb-2")

            ui.label(
                ".corede-suite.json · .corede.json · .suite-result.json · .suite-comparison.json "
                "· .suite-replay.json · .results.json · .comparison.json"
            ).classes("text-xs text-slate-600")

            async def _on_upload(e: Any) -> None:
                try:
                    raw = (await e.file.read()).decode("utf-8")
                    fname = getattr(e.file, "name", None)
                    prepared = await run.io_bound(session.prepare_open_json_payload, raw, filename=fname)
                    if getattr(page_client, "is_deleted", False):
                        return
                    with page_client:
                        _apply_prepared_open(prepared)
                        dlg.close()
                except Exception as exc:
                    with page_client:
                        ui.notify(f"Open failed: {exc}", type="negative")

            ui.upload(on_upload=_on_upload, auto_upload=True).props("accept=.json").classes("w-full")
            with ui.row().classes("w-full justify-end mt-2"):
                ui.button("Close", on_click=dlg.close).props("flat dense")
        dlg.open()

    def _open_workspace_picker() -> None:
        if ctx.workspace_io is None:
            return
        files = ctx.workspace_io.list_workspace_files()
        with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
            ui.label(f"Workspace Files ({ctx.workspace_io.root})").classes("text-sm font-bold mb-2")
            if not files:
                ui.label("No JSON files found in workspace directory.").classes("text-xs text-slate-500")
            else:
                for entry in files:
                    async def _open_ws_entry(rel_p: str = entry.rel_path) -> None:
                        try:
                            raw = await run.io_bound(ctx.workspace_io.read_text, rel_p)  # type: ignore[union-attr]
                            prepared = await run.io_bound(
                                session.prepare_open_json_payload, raw, filename=Path(rel_p).name
                            )
                            if getattr(page_client, "is_deleted", False):
                                return
                            ws_rel = rel_p if (rel_p.endswith(".corede.json") or rel_p.endswith(".corede-suite.json")) else None
                            with page_client:
                                _apply_prepared_open(prepared, ws_rel_path=ws_rel)
                                dlg.close()
                        except Exception as exc:
                            with page_client:
                                ui.notify(f"Open failed: {exc}", type="negative")

                    with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1"):
                        ui.label(f"{entry.rel_path} ({entry.kind})").classes("text-xs text-slate-800")
                        ui.button(
                            "Open",
                            on_click=_open_ws_entry,
                        ).props("flat dense size=sm no-caps color=primary")
            with ui.row().classes("w-full justify-end mt-2"):
                ui.button("Close", on_click=dlg.close).props("flat dense")
        dlg.open()

    def _execute_suite_save(suite_slot_id: str, *, rel_path: str | None = None) -> None:
        ssl = session.suite_slots.get(suite_slot_id)
        if ssl is None:
            return
        try:
            if ctx.workspace_io is not None:
                async def _do_async_save(sid: str = ssl.slot_id, rp: str | None = rel_path) -> None:
                    try:
                        written = await session.save_suite_to_workspace_async(
                            sid, ctx.workspace_io, rel_path=rp  # type: ignore[arg-type]
                        )
                        if getattr(page_client, "is_deleted", False):
                            return
                        with page_client:
                            ctx.refresh_chrome()
                            for fn in ctx.suite_status_refreshers:
                                fn()
                            ui.notify(f"Saved suite '{ssl.suite.name}' to {written.name}", type="positive")
                    except Exception as exc:
                        if not getattr(page_client, "is_deleted", False):
                            with page_client:
                                ui.notify(f"Suite save error: {exc}", type="negative")

                background_tasks.create(_do_async_save(), name=f"suite-save-{ssl.slot_id}")
            else:
                raw_json, fname, prep_cp = session.prepare_suite_save(ssl.slot_id)
                session.mark_suite_saved(ssl.slot_id, prep_cp, filename=fname)
                ui.download(raw_json.encode("utf-8"), filename=fname)
                ctx.refresh_chrome()
                ui.notify(f"Downloaded {fname}.", type="positive")
        except Exception as exc:
            ui.notify(f"Suite save error: {exc}", type="negative")

    def _save_suite_as() -> None:
        ssl = session.authoritative_suite_for_context(ctx.active_workspace)
        if ssl is None or ctx.workspace_io is None:
            return
        _, default_fname, _ = session.prepare_suite_save(ssl.slot_id)
        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
            ui.label("Save SystemSuite As...").classes("text-base font-bold text-slate-900 mb-2")
            fname_in = ui.input("Workspace Filename", value=ssl.workspace_rel_path or default_fname).props("outlined dense").classes("w-full mb-3")

            def _do_save_as() -> None:
                rel = str(fname_in.value or "").strip()
                if not rel:
                    ui.notify("Filename cannot be empty.", type="warning")
                    return
                if not rel.endswith(".corede-suite.json"):
                    rel = f"{rel}.corede-suite.json"
                dlg.close()
                _execute_suite_save(ssl.slot_id, rel_path=rel)

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Save", icon="save", on_click=_do_save_as).props("unelevated color=positive dense")
        dlg.open()

    def _save_active_slot() -> None:
        ssl = session.authoritative_suite_for_context(ctx.active_workspace)
        if ssl is not None:
            def _proceed_after_error_check() -> None:
                if ctx.workspace_io is not None:
                    try:
                        target_rel, _, is_collision = session.suite_save_target_info(ssl.slot_id, ctx.workspace_io)
                    except Exception as exc:
                        ui.notify(f"Suite save error: {exc}", type="negative")
                        return
                    if is_collision:
                        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                            ui.label(f"Overwrite '{target_rel}'?").classes("text-sm font-bold text-slate-900 mb-1")
                            ui.label(
                                "This uploaded suite is not linked to a workspace file, and a file with that name already exists."
                            ).classes("text-xs text-slate-600 mb-3")
                            with ui.row().classes("w-full justify-end gap-2"):
                                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                ui.button(
                                    "Save As...",
                                    on_click=lambda: (dlg.close(), _save_suite_as()),
                                ).props("outline dense")
                                ui.button(
                                    "Overwrite",
                                    color="warning",
                                    on_click=lambda: (dlg.close(), _execute_suite_save(ssl.slot_id)),
                                ).props("unelevated dense")
                        dlg.open()
                        return
                _execute_suite_save(ssl.slot_id)

            if ssl.last_error:
                with ui.dialog() as edlg, ui.card().classes("w-96 p-4"):
                    ui.label("Save Draft with Evaluation Error?").classes("text-sm font-bold text-amber-900 mb-1")
                    ui.label(
                        f"Current evaluation failed ({ssl.last_error}). The saved draft will reopen in editable repair mode."
                    ).classes("text-xs text-slate-700 mb-3")
                    with ui.row().classes("w-full justify-end gap-2"):
                        ui.button("Cancel", on_click=edlg.close).props("flat dense")
                        ui.button(
                            "Save Draft Anyway",
                            color="warning",
                            on_click=lambda: (edlg.close(), _proceed_after_error_check()),
                        ).props("unelevated dense")
                edlg.open()
                return
            _proceed_after_error_check()
            return
        sl = session.active_slot
        if sl is None:
            return
        try:
            if ctx.workspace_io is not None:
                written, unresolved = session.save_slot_to_workspace(sl.slot_id, ctx.workspace_io)
                ctx.refresh_chrome()
                _refresh_active_workspace()
                msg = f"Saved '{sl.doc.name}' to {written.name}"
                if unresolved:
                    ui.notify(f"{msg} (unresolved: {', '.join(unresolved)})", type="warning")
                else:
                    ui.notify(msg, type="positive")
            else:
                _download_copy()
        except Exception as exc:
            ui.notify(f"Save error: {exc}", type="negative")

    def _download_copy() -> None:
        sl = session.active_slot
        if sl is None:
            return
        try:
            raw_json, fname, unresolved = session.save_slot_json(sl.slot_id)
            ui.download(raw_json.encode("utf-8"), filename=fname)
            ctx.refresh_chrome()
            if unresolved:
                ui.notify(f"Downloaded with unresolved assets: {', '.join(unresolved)}", type="warning")
            else:
                ui.notify(f"Downloaded {fname}.", type="positive")
        except Exception as exc:
            ui.notify(f"Download error: {exc}", type="negative")

    def _fork_active_slot() -> None:
        sl = session.active_slot
        if sl is None:
            return
        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
            ui.label("Save as New Design (Fork)").classes("text-base font-bold text-slate-900 mb-2")
            name_in = ui.input("New Design Name", value=f"{sl.doc.name} (Fork)").props("outlined dense").classes("w-full mb-3")

            def _do_fork() -> None:
                forked = session.fork_slot(sl.slot_id, new_name=str(name_in.value or "").strip() or None)
                dlg.close()
                _activate_slot(forked.slot_id, False)
                ui.notify(f"Forked '{forked.doc.name}' (lineage preserved).", type="positive")

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Create Fork", icon="call_split", on_click=_do_fork).props("unelevated color=primary dense")
        dlg.open()

    def _confirm_close_slot(slot_id: str) -> None:
        sl = session.slots.get(slot_id)
        if sl is None:
            return
        if not sl.is_dirty:
            session.close_slot(slot_id)
            _refresh_all(rebuild_drawer=True)
            return
        with ui.dialog() as dlg, ui.card().classes("w-80 p-4"):
            ui.label(f"Close unsaved '{sl.doc.name}'?").classes("text-sm font-bold mb-2")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button(
                    "Discard & Close",
                    color="negative",
                    on_click=lambda: (session.close_slot(slot_id), dlg.close(), _refresh_all(rebuild_drawer=True)),
                ).props("unelevated dense")
        dlg.open()

    def _confirm_close_suite_slot(suite_slot_id: str) -> None:
        ssl = session.suite_slots.get(suite_slot_id)
        if ssl is None:
            return
        def _close_suite() -> None:
            session.close_suite_slot(suite_slot_id)
            ctx.suite_finding_returns.pop(suite_slot_id, None)

        if not ssl.is_dirty:
            _close_suite()
            if ctx.active_workspace == "suite" and session.active_suite_slot is None:
                ctx.on_switch_workspace("design")
            _refresh_all(rebuild_drawer=True)
            return
        with ui.dialog() as dlg, ui.card().classes("w-80 p-4"):
            ui.label(f"Close unsaved suite '{ssl.suite.name}'?").classes("text-sm font-bold mb-2")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button(
                    "Discard & Close",
                    color="negative",
                    on_click=lambda: (
                        _close_suite(),
                        dlg.close(),
                        ctx.on_switch_workspace("design") if session.active_suite_slot is None else None,
                        _refresh_all(rebuild_drawer=True),
                    ),
                ).props("unelevated dense")
        dlg.open()

    def _rename_suite_slot() -> None:
        ssl = session.authoritative_suite_for_context(ctx.active_workspace)
        if ssl is None:
            ui.notify("Open a SystemSuite to rename it.", type="info")
            return
        with ui.dialog() as dlg, ui.card().classes("w-80 p-4"):
            ui.label("Rename SystemSuite").classes("text-sm font-bold mb-2")
            name_in = ui.input("Suite Name", value=ssl.suite.name).props("outlined dense").classes("w-full mb-3")

            def _do_rename() -> None:
                try:
                    session.rename_suite(ssl.slot_id, str(name_in.value or ""))
                    dlg.close()
                    _schedule_suite_eval(ssl.slot_id)
                    _refresh_all(rebuild_drawer=False)
                except Exception as exc:
                    ui.notify(str(exc), type="negative")

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Rename", on_click=_do_rename).props("unelevated color=primary dense")
        dlg.open()

    def _export_member_copy() -> None:
        sl = session.active_slot
        if sl is not None and sl.parent_suite_slot_id and sl.parent_definition_id:
            raw_json, fname = session.export_suite_member_copy(sl.parent_suite_slot_id, sl.parent_definition_id)
            ui.download(raw_json.encode("utf-8"), filename=fname)
            ui.notify(f"Exported member copy {fname}.", type="positive")
            return
        _download_copy()

    def _do_undo() -> None:
        changed, s_sid, d_sid = session.undo_context(ctx.active_workspace)
        if not changed:
            return
        if s_sid:
            _schedule_suite_eval(s_sid)
        if d_sid and d_sid in session.slots:
            _schedule_slot_eval(d_sid)
        _refresh_all(rebuild_drawer=True)
        ui.notify("Undid last edit.", type="info")

    def _do_redo() -> None:
        changed, s_sid, d_sid = session.redo_context(ctx.active_workspace)
        if not changed:
            return
        if s_sid:
            _schedule_suite_eval(s_sid)
        if d_sid and d_sid in session.slots:
            _schedule_slot_eval(d_sid)
        _refresh_all(rebuild_drawer=True)
        ui.notify("Redid edit.", type="info")

    def _download_report() -> None:
        sl = session.active_slot
        if sl is None:
            return
        try:
            html_doc, fname = session.build_slot_report_html(sl.slot_id, ensure_signoff=True)
            ui.download(html_doc.encode("utf-8"), filename=fname)
            ui.notify(f"Downloaded {fname}", type="positive")
        except Exception as exc:
            ui.notify(f"Report generation error: {exc}", type="negative", timeout=8000)

    # Wire context callbacks
    ctx.on_activate_slot = _activate_slot
    ctx.on_slot_mutated = _on_slot_mutated
    ctx.on_ensure_domain_async = _ensure_domain_async
    ctx.on_open_new_design = _open_new_design
    ctx.on_open_new_suite = _open_new_suite
    ctx.on_go_hub = _go_hub
    ctx.on_open_file_dialog = _open_file_dialog
    ctx.on_open_workspace_picker = _open_workspace_picker
    ctx.on_commit_prepared_open = lambda prep, rel=None: _apply_prepared_open(prep, ws_rel_path=rel)
    ctx.on_save_active_slot = _save_active_slot
    ctx.on_save_suite_as = _save_suite_as
    ctx.on_rename_suite_slot = _rename_suite_slot
    ctx.on_export_member_copy = _export_member_copy
    ctx.on_download_copy = _download_copy
    ctx.on_fork_active_slot = _fork_active_slot
    ctx.on_confirm_close_slot = _confirm_close_slot
    ctx.on_confirm_close_suite_slot = _confirm_close_suite_slot
    ctx.on_undo = _do_undo
    ctx.on_redo = _do_redo
    ctx.on_select_stage = _select_stage
    ctx.on_download_report = _download_report
    ctx.on_schedule_suite_eval = _schedule_suite_eval
    ctx.on_drill_into_suite_member = _drill_into_suite_member
    ctx.on_activate_suite_slot = _activate_suite_slot

    # Keyboard Ctrl+S / Cmd+S shortcut
    ui.keyboard(
        on_key=lambda e: (
            _save_active_slot()
            if (e.action.keydown and e.key == "s" and (e.modifiers.ctrl or e.modifiers.meta))
            else None
        )
    )

    # ------------------------------------------------------------------
    # Page Shell: Header, Open Docs, Scenario Bar & 5 Workspaces
    # ------------------------------------------------------------------
    build_header_and_scenario_bar(ctx)

    with ui.column().classes("w-full max-w-[1600px] mx-auto px-2 py-1.5 gap-1.5"):
        # Opt-in legacy localStorage restore banner (never auto-clobbers fresh sessions)
        pending_legacy: dict[str, str | None] = {"raw": None}
        legacy_banner = ui.row().classes(
            "w-full items-center justify-between bg-amber-50 border border-amber-300 rounded px-3 py-1.5"
        )
        legacy_banner.set_visibility(False)

        def _apply_legacy_local_storage() -> None:
            raw = pending_legacy.get("raw")
            legacy_banner.set_visibility(False)
            if not raw:
                return
            try:
                conv = import_legacy_workspace(raw)
                opened = session.open_legacy_workspace_conversion(conv)
                _activate_slot(opened[0].slot_id, False)
                ui.notify("Restored legacy browser workspace as OpenDesignSlot.", type="positive")
            except Exception as exc:
                ui.notify(f"Could not restore legacy workspace: {exc}", type="warning")

        def _discard_legacy_local_storage() -> None:
            pending_legacy["raw"] = None
            legacy_banner.set_visibility(False)
            ui.run_javascript(f"localStorage.removeItem({json.dumps(_WORKSPACE_STORAGE_KEY)})")

        with legacy_banner:
            ui.label("A legacy browser-saved workspace draft was found in localStorage.").classes("text-xs text-amber-900")
            with ui.row().classes("items-center gap-2"):
                ui.button("Restore Legacy Workspace", on_click=_apply_legacy_local_storage).props("unelevated color=amber-8 dense size=sm no-caps")
                ui.button("Discard", on_click=_discard_legacy_local_storage).props("flat color=slate dense size=sm no-caps")

        async def _check_legacy_local_storage() -> None:
            try:
                saved_raw = await ui.run_javascript(f"localStorage.getItem({json.dumps(_WORKSPACE_STORAGE_KEY)})")
                if isinstance(saved_raw, str) and saved_raw.strip():
                    pending_legacy["raw"] = saved_raw
                    legacy_banner.set_visibility(True)
            except Exception:
                pass

        # Mode 1: Clean Project Hub
        hub_panel = ui.column().classes("w-full")
        with hub_panel:
            ctx.workspace_refreshers["hub"] = build_project_hub(ctx)

        # Mode 2: SystemSuite 5-Workspace Project Shell (Brief, System, Receivers, Evaluate, Review)
        suite_shell = ui.column().classes("w-full gap-1.5")
        with suite_shell:
            with ui.tabs(value="evaluate").props(
                "dense inline-label outside-arrows mobile-arrows align=left"
            ).classes("w-full bg-white rounded shadow-sm") as suite_tabs:
                st_brief = ui.tab("brief", label="Brief", icon="assignment")
                st_system = ui.tab("system", label="System", icon="account_tree")
                st_receivers = ui.tab("receivers", label="Receivers", icon="memory")
                st_evaluate = ui.tab("evaluate", label="Evaluate", icon="assessment")
                st_review = ui.tab("review", label="Review", icon="fact_check")

            with ui.tab_panels(suite_tabs, value=st_evaluate).props("animated=false").classes("w-full bg-white rounded shadow-sm p-2.5"):
                with ui.tab_panel(st_brief).classes("p-1"):
                    ctx.workspace_refreshers["suite_brief"] = build_suite_brief_workspace(ctx)
                with ui.tab_panel(st_system).classes("p-1"):
                    ctx.workspace_refreshers["suite_system"] = build_suite_system_workspace(ctx)
                with ui.tab_panel(st_receivers).classes("p-1"):
                    @ui.refreshable
                    def _suite_receivers_selector() -> None:
                        s_slot = session.active_suite_slot
                        if s_slot is None:
                            return
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap bg-slate-50 border border-slate-200 rounded p-2"):
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.label("Embedded Receivers:").classes("text-xs font-bold text-slate-700")
                                if not s_slot.suite.designs:
                                    ui.label("No receiver definitions in this suite yet.").classes("text-xs text-slate-500")
                                for d_obj in s_slot.suite.designs:
                                    is_cur = s_slot.drilled_definition_id == d_obj.definition_id
                                    ui.button(
                                        f"{d_obj.label} ({d_obj.definition_id})",
                                        on_click=lambda did=d_obj.definition_id: _drill_into_suite_member(s_slot.slot_id, did),
                                    ).props(
                                        f"{'unelevated color=indigo' if is_cur else 'outline color=primary'} dense size=sm no-caps"
                                    )
                            ui.button(
                                "New Receiver",
                                icon="add",
                                on_click=lambda: open_new_receiver_in_suite_dialog(ctx, s_slot.slot_id),
                            ).props("unelevated color=primary dense size=sm no-caps")

                    _suite_receivers_selector()
                    ctx.workspace_refreshers["suite_receivers"] = _suite_receivers_selector.refresh
                with ui.tab_panel(st_evaluate).classes("p-1"):
                    eval_ref = build_suite_evaluate_workspace(ctx)
                    ctx.workspace_refreshers["suite_evaluate"] = eval_ref
                    ctx.workspace_refreshers["suite"] = eval_ref
                with ui.tab_panel(st_review).classes("p-1"):
                    ctx.workspace_refreshers["suite_review"] = build_suite_review_workspace(ctx)

        # Mode 3 (shared with Suite -> Receivers): Single 5-Tab Receiver Workbench
        receiver_workbench_panel = ui.column().classes("w-full gap-1.5")
        with receiver_workbench_panel:
            with ui.tabs(value="design").props(
                "dense inline-label outside-arrows mobile-arrows align=left"
            ).classes("w-full bg-white rounded shadow-sm") as ws_tabs:
                tab_design = ui.tab("design", label="Design & Ladder", icon="stacked_line_chart")
                tab_freq_plan = ui.tab("freq_plan", label="Frequency Plan", icon="tune")
                tab_optimize = ui.tab("optimize", label="Optimize & Compare", icon="compare_arrows")
                tab_audits = ui.tab("audits", label="RF Integrity Audits", icon="shield")
                tab_coherence = ui.tab("coherence", label="Coherence & Array", icon="radar")
                tab_signoff = ui.tab("signoff", label="Sign-Off & Export", icon="verified")

            with ui.tab_panels(ws_tabs, value=tab_design).classes("w-full bg-white rounded shadow-sm p-2.5"):
                with ui.tab_panel(tab_design).classes("p-1"):
                    refresh_design_full, refresh_design_disp, _ = build_design_workspace(
                        ctx, drawer=drawer, drawer_content_ref=drawer_content_ref
                    )
                    ctx.workspace_refreshers["design"] = refresh_design_full
                    ctx.on_refresh_display = refresh_design_disp
                with ui.tab_panel(tab_freq_plan).classes("p-1"):
                    ctx.workspace_refreshers["freq_plan"] = build_freq_plan_workspace(ctx)
                with ui.tab_panel(tab_optimize).classes("p-1"):
                    ctx.workspace_refreshers["optimize"] = build_optimize_workspace(ctx)
                with ui.tab_panel(tab_audits).classes("p-1"):
                    ctx.workspace_refreshers["audits"] = build_audits_workspace(ctx)
                with ui.tab_panel(tab_coherence).classes("p-1"):
                    ctx.workspace_refreshers["coherence"] = build_coherence_workspace(ctx)
                with ui.tab_panel(tab_signoff).classes("p-1"):
                    ctx.workspace_refreshers["signoff"] = build_signoff_workspace(ctx)

        def _sync_mode_visibility() -> None:
            hub_panel.set_visibility(ctx.ui_mode == "hub")
            suite_shell.set_visibility(ctx.ui_mode == "suite")
            receiver_workbench_panel.set_visibility(
                ctx.ui_mode == "standalone" or (ctx.ui_mode == "suite" and ctx.suite_tab == "receivers")
            )

        def _switch_ws(ws_name: str) -> None:
            if ws_name == "suite":
                ctx.ui_mode = "suite"
                _switch_suite_tab(ctx.suite_tab)
                return
            if ws_name not in ("design", "freq_plan", "optimize", "audits", "coherence", "signoff"):
                return
            ctx.receiver_tab = ws_name  # type: ignore[assignment]
            ctx.active_workspace = ws_name
            if ws_tabs.value != ws_name:
                ws_tabs.set_value(ws_name)
            _sync_mode_visibility()
            _refresh_active_workspace()
            ui.timer(0.06, _refresh_active_workspace, once=True)

        def _switch_suite_tab(tab_name: str, *, refresh_workspace: bool = True) -> None:
            if tab_name not in ("brief", "system", "receivers", "evaluate", "review"):
                return
            ctx.ui_mode = "suite"
            ctx.suite_tab = tab_name  # type: ignore[assignment]
            if suite_tabs.value != tab_name:
                suite_tabs.set_value(tab_name)
            if tab_name == "receivers":
                s_slot = session.active_suite_slot
                if s_slot is not None and s_slot.suite.designs and s_slot.drilled_definition_id is None:
                    m_slot = session.drill_into_suite_member(
                        s_slot.slot_id, s_slot.suite.designs[0].definition_id, evaluate=False
                    )
                    _schedule_slot_eval(m_slot.slot_id)
                ctx.active_workspace = ctx.receiver_tab
                if "suite_receivers" in ctx.workspace_refreshers:
                    ctx.workspace_refreshers["suite_receivers"]()
            else:
                drawer.value = False
                ctx.active_workspace = f"suite_{tab_name}"
            _sync_mode_visibility()
            ctx.refresh_chrome()
            if refresh_workspace:
                _refresh_active_workspace()

        def _focus_suite_object(target: str, meta: dict[str, Any]) -> None:
            s_slot = session.active_suite_slot
            if s_slot is None:
                return
            if meta.get("case_id") or meta.get("service_id"):
                session.set_suite_active_context(
                    s_slot.slot_id,
                    case_id=meta.get("case_id"),
                    service_id=meta.get("service_id"),
                )
            if target in ("receivers", "system") and meta.get("finding_id"):
                ctx.suite_finding_returns[s_slot.slot_id] = {
                    **meta, "target": target, "anchor": "suite-finding-inspector",
                }
            if target == "receivers" and meta.get("definition_id"):
                _drill_into_suite_member(
                    s_slot.slot_id,
                    str(meta["definition_id"]),
                    case_id=meta.get("case_id"),
                    service_id=meta.get("service_id"),
                    instance_id=meta.get("instance_id"),
                    interface_id=meta.get("interface_id"),
                    stage_id=meta.get("stage_id"),
                    target_freq_hz=meta.get("freq_hz"),
                    target_temp_c=meta.get("temp_c"),
                    sub_tab=str(meta.get("sub_tab") or "design"),
                )
                return
            selects_finding = target == "evaluate" and bool(meta.get("finding_id"))
            _switch_suite_tab(target, refresh_workspace=not selects_finding)
            if selects_finding:
                ctx.on_select_suite_finding(str(meta["finding_id"]))
            anchor = meta.get("anchor")
            if anchor:
                ui.run_javascript(f"window.__coredeFocusSuite({json.dumps(anchor)})")

        ctx.on_switch_workspace = _switch_ws
        ctx.on_switch_suite_tab = _switch_suite_tab
        ctx.on_focus_suite_object = _focus_suite_object
        ctx.refresh_hooks.append(_sync_mode_visibility)
        ws_tabs.on_value_change(lambda e: _switch_ws(str(e.value)) if e.value != ctx.receiver_tab else None)
        suite_tabs.on_value_change(lambda e: _switch_suite_tab(str(e.value)) if e.value != ctx.suite_tab else None)

        _sync_mode_visibility()
        _refresh_all(rebuild_drawer=True)
        ui.timer(0, _check_legacy_local_storage, once=True)
        ui.timer(0.05, lambda: ui.run_javascript("window.__coredeInitStageThreads?.()"), once=True)


def main(
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    show: bool = False,
    workspace_dir: Path | str | None = None,
) -> None:
    """Launch the NiceGUI RF-as-Code workbench server."""
    global _ACTIVE_WORKSPACE_DIR
    if workspace_dir is not None:
        mgr = WorkspaceDirManager(workspace_dir)
        _ACTIVE_WORKSPACE_DIR = mgr.root
    else:
        _ACTIVE_WORKSPACE_DIR = None
    ui.run(host=host, port=port, title="corede RF Workbench", show=show, reload=False)


if __name__ == "__main__":
    main(show=True)
