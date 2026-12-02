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
import secrets
from pathlib import Path
from collections.abc import Callable
from typing import Any

from nicegui import app, background_tasks, run, ui
from starlette.responses import FileResponse

from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import evaluate_design_with_details, evaluate_suite, import_legacy_workspace
from corede.ui.freq_plan_view import build_freq_plan_workspace
from corede.ui.project_hub import build_project_hub
from corede.ui.session import OpenDesignSlot, OpenSuiteSlot, WorkbenchSession
from corede.ui.stage_editor import open_new_receiver_in_suite_dialog
from corede.ui.suite_brief import build_suite_brief_workspace
from corede.ui.suite_evaluate import build_suite_evaluate_workspace
from corede.ui.suite_receivers import build_suite_receivers_workspace
from corede.ui.suite_review import build_suite_review_workspace
from corede.ui.suite_system import build_suite_system_workspace
from corede.ui.suite_wizard import open_new_suite_wizard
from corede.ui.tabs_audits import build_audits_workspace
from corede.ui.tabs_coherence import build_coherence_workspace
from corede.ui.tabs_design import EDITABLE_STAGE_FIELDS, build_design_workspace
from corede.ui.tabs_optimize import build_optimize_workspace
from corede.ui.tabs_signoff import build_signoff_workspace
from corede.ui.toolbar import (
    WorkbenchUIContext,
    build_header_and_scenario_bar,
    build_receiver_context_and_scenario_bar,
    build_suite_context_selectors,
)
from corede.ui.wizard import open_new_design_wizard
from corede.ui.workspace_io import WorkspaceDirManager, safe_filename

_WORKSPACE_STORAGE_KEY = "corede.workspace.v1"
WORKBENCH_WORKSPACES: tuple[str, ...] = ("design", "optimize", "audits", "coherence", "signoff", "suite")
_EDITABLE_STAGE_FIELDS = EDITABLE_STAGE_FIELDS
_safe_filename = safe_filename
_ACTIVE_WORKSPACE_DIR: Path | None = None
_ENABLE_SESSION_RECOVERY: bool = False
_LIVE_SESSIONS: dict[str, tuple[WorkbenchSession, dict[str, Any]]] = {}
_MAX_LIVE_SESSIONS = 16
_GUIDE_DIR = Path(__file__).with_name("guide")


@app.get("/guide/")
async def workflow_guide() -> FileResponse:
    """Serve the browser guide without creating a workbench session."""
    return FileResponse(_GUIDE_DIR / "index.html")


app.add_static_files("/guide", _GUIDE_DIR)

_HEAD_CSS_AND_JS = """
<style>
  .q-menu {
    background-color: #ffffff !important;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14) !important;
  }
  .corede-save-action:disabled, .corede-save-action.disabled {
    opacity: 0.4 !important;
    filter: grayscale(0.8);
  }
  .q-notifications__list--bottom {
    bottom: 12px;
    right: 16px;
    left: auto !important;
    transform: none !important;
    align-items: flex-end !important;
  }
  .corede-stage-table :is(th, td):first-child {
    position: sticky; left: 0; z-index: 1; background: #fff; box-shadow: 1px 0 #e2e8f0;
  }
  .corede-stage-table th:first-child { background: #f8fafc; }
  .corede-stage-table tr:has(.corede-row-selected) td { background: #dbeafe; }
  #corede-stage-wrap { position: relative; padding: 8px; }
  #corede-stage-cards { display: flex; flex-wrap: wrap; gap: 10px; position: relative; z-index: 2; }
  #corede-stage-cards [role="button"]:focus-visible { outline: 2px solid #1d4ed8; outline-offset: 3px; }
  .corede-stage-threads-host { position: absolute; inset: 0; pointer-events: none; z-index: 1; }
  svg.corede-stage-threads { width: 100%; height: 100%; display: block; }
  .corede-suite-nav { position: sticky; top: var(--corede-header-offset, 105px); z-index: 5; }
  table.corede-rail-table { border-collapse: collapse; width: 100%; font-size: 12px; }
  table.corede-rail-table th, table.corede-rail-table td {
    border: 1px solid #e2e8f0; padding: 6px 10px; white-space: nowrap; text-align: right;
  }
  table.corede-rail-table th:first-child, table.corede-rail-table td:first-child,
  table.corede-rail-table th:last-child, table.corede-rail-table td:last-child { text-align: left; }
  table.corede-rail-table th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
  table.corede-rail-table tr.row-total td { font-weight: 700; background: #f1f5f9; }
  table.corede-rail-table tr.row-overcurrent td { background: #fef2f2; color: #991b1b; font-weight: 600; }
  @media (min-width: 681px) {
    .corede-mobile-file-actions { display: none !important; }
  }
  @media (min-width: 1280px) {
    .suite-findings-grid { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); align-items: start; }
    .suite-findings-grid > :not(.suite-findings-table, .suite-finding-inspector) { grid-column: 1 / -1; }
    .suite-finding-inspector { position: sticky; top: calc(var(--corede-header-offset, 105px) + var(--corede-suite-nav-height, 0px) + 8px); }
    .suite-findings-table .suite-finding-note { display: none; }
  }
  @media (max-width: 680px) {
    .corede-desktop-file-actions { display: none !important; }
    .suite-findings-grid:has(.suite-inspector-selected) > .suite-findings-table { order: 1; }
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
  document.addEventListener('keydown', event => {
    if (event.key.toLowerCase() !== 's' || !(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey) return;
    event.preventDefault();
    if (!event.repeat && !Array.from(document.querySelectorAll('.q-dialog')).some(dialog => dialog.getClientRects().length)) {
      document.querySelector('.corede-save-action:not(:disabled)')?.click();
    }
  });
  window.__coredeObserveSuiteNavigation = function () {
    const header = document.querySelector('.q-header');
    const nav = document.querySelector('.corede-suite-nav');
    if (!header || !nav) return;
    const observer = new ResizeObserver(() => {
      document.documentElement.style.setProperty('--corede-header-offset', `${header.offsetHeight}px`);
      document.documentElement.style.setProperty('--corede-suite-nav-height', `${nav.offsetHeight}px`);
    });
    observer.observe(header);
    observer.observe(nav);
  };
  window.__coredeFocusSuite = function (id, scroll = true, waitForDialog = false) {
    function focusWhenRendered(attempts) {
      if (waitForDialog && Array.from(document.querySelectorAll('.q-dialog')).some(dialog => dialog.getClientRects().length)) {
        if (attempts > 0) requestAnimationFrame(() => focusWhenRendered(attempts - 1));
        return;
      }
      const target = Array.from(document.querySelectorAll(`[data-suite-anchor="${CSS.escape(id)}"]`))
        .find(element => element.getClientRects().length);
      if (!target) {
        if (attempts > 0) requestAnimationFrame(() => focusWhenRendered(attempts - 1));
        return;
      }
      const header = document.querySelector('.q-header');
      const nav = document.querySelector('.corede-suite-nav');
      const focusable = target.matches('input, button, [tabindex]')
        ? target : target.querySelector('input[role="combobox"], input:not([type="hidden"]), button');
      focusable?.focus({preventScroll: true});
      if (scroll) window.scrollBy({top: target.getBoundingClientRect().top - (header?.getBoundingClientRect().bottom || 0) - (nav?.offsetHeight || 0) - 8});
    }
    requestAnimationFrame(() => focusWhenRendered(waitForDialog ? 60 : 12));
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
    ui.page_title("corede — Coherent RF System & Receiver Workbench")
    ui.query("body").classes("bg-slate-50")
    ui.add_head_html(_HEAD_CSS_AND_JS)

    ws_io: WorkspaceDirManager | None = None
    if _ACTIVE_WORKSPACE_DIR is not None:
        ws_io = WorkspaceDirManager(_ACTIVE_WORKSPACE_DIR)

    session: WorkbenchSession | None = None
    recovered_nav: dict[str, Any] = {}
    if _ENABLE_SESSION_RECOVERY:
        try:
            browser_sid = str(app.storage.browser.get("corede_session_id") or "")
            if not browser_sid:
                browser_sid = secrets.token_hex(12)
                app.storage.browser["corede_session_id"] = browser_sid
            cached = _LIVE_SESSIONS.get(browser_sid)
            if cached is not None:
                session, recovered_nav = cached
            else:
                if len(_LIVE_SESSIONS) >= _MAX_LIVE_SESSIONS:
                    oldest_key = next(iter(_LIVE_SESSIONS))
                    _LIVE_SESSIONS.pop(oldest_key, None)
                session = WorkbenchSession()
                recovered_nav = {}
                _LIVE_SESSIONS[browser_sid] = (session, recovered_nav)
        except Exception:
            session = None
            recovered_nav = {}
    if session is None:
        session = WorkbenchSession()
    page_client = ui.context.client
    init_ui_mode = recovered_nav.get("ui_mode", "hub")
    if init_ui_mode == "suite" and session.active_suite_slot is None:
        init_ui_mode = "hub"
    elif init_ui_mode == "standalone" and session.active_slot is None:
        init_ui_mode = "hub"
    init_suite_tab = recovered_nav.get("suite_tab", "evaluate")
    init_receiver_tab = recovered_nav.get("receiver_tab", "design")
    init_active_ws = recovered_nav.get("active_workspace", "hub") if init_ui_mode != "hub" else "hub"
    ctx = WorkbenchUIContext(
        session=session,
        workspace_io=ws_io,
        ui_mode=init_ui_mode,
        suite_tab=init_suite_tab,
        receiver_tab=init_receiver_tab,
        active_workspace=init_active_ws,
    )
    receiver_tabs: dict[str, str] = {}
    receiver_workspaces = {"design", "freq_plan", "optimize", "audits", "coherence", "signoff"}
    drawer_content_ref: dict[str, Any] = {}
    drawer = ui.right_drawer(value=False, bordered=True).props("width=380 breakpoint=1024 no-swipe-open").classes("bg-white p-3")
    drawer.set_visibility(False)
    stale_retry_counts: dict[str, int] = {}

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
        eval_doc_snap, scen_ov_snap, forced_grid_snap, _ = session.build_suite_member_eval_inputs(slot_id)
        mode_snap = slot.eval_mode

        async def _worker() -> None:
            outcome = None
            err: str | None = None
            try:
                outcome = await run.io_bound(
                    evaluate_design_with_details,
                    eval_doc_snap,
                    scenario_override=scen_ov_snap,
                    forced_eval_grid_hz=forced_grid_snap,
                    mode=mode_snap,
                )
            except Exception as exc:
                err = str(exc)
            if getattr(page_client, "is_deleted", False):
                return
            with page_client:
                committed = session.commit_evaluation(ticket, outcome, error=err)
                if not committed:
                    cur_slot = session.slots.get(slot_id)
                    if cur_slot is not None and cur_slot.result_stale and not cur_slot.is_evaluating:
                        retries = stale_retry_counts.get(slot_id, 0)
                        if retries < 2:
                            stale_retry_counts[slot_id] = retries + 1
                            _schedule_slot_eval(slot_id)
                            return
                    if session.active_slot_id == slot_id:
                        _refresh_all(rebuild_drawer=False)
                    else:
                        ctx.refresh_chrome()
                    return
                stale_retry_counts.pop(slot_id, None)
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
        if evaluate_if_needed and not slot.is_evaluating and (slot.last_record is None or slot.result_stale):
            _schedule_slot_eval(slot_id)
        ctx.reviewing_suite_artifact = False
        if slot.parent_suite_slot_id and slot.parent_suite_slot_id in session.suite_slots:
            session.switch_suite_slot(slot.parent_suite_slot_id)
            ctx.on_switch_suite_tab("receivers")
        else:
            ctx.ui_mode = "standalone"
            ctx.on_switch_workspace(receiver_tabs.get(slot_id, "design"))
        drawer_should_open = bool(
            slot.selected_stage_id
            and ctx.active_workspace == "design"
            and ctx.ui_mode in ("standalone", "member_drill")
        )
        drawer.set_visibility(drawer_should_open)
        drawer.value = drawer_should_open
        if drawer_should_open:
            drawer.show()
        else:
            drawer.hide()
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
                if ctx.ui_mode in ("suite", "member_drill") and session.active_suite_slot_id == suite_slot_id:
                    _refresh_active_workspace()
                    if ctx.ui_mode == "suite" and ctx.suite_tab != "review":
                        ctx.workspace_refreshers["suite_review"]()

        background_tasks.create(_worker(), name=f"suite-eval-{suite_slot_id}")

    def _activate_suite_slot(suite_slot_id: str) -> None:
        session.switch_suite_slot(suite_slot_id)
        was_reviewing = ctx.reviewing_suite_artifact
        ctx.reviewing_suite_artifact = False
        ctx.ui_mode = "suite"
        if was_reviewing:
            ctx.suite_tab = "evaluate"
        for workspace in ("system", "receivers", "review"):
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
        condition_id: str | None = None,
        target_freq_hz: float | None = None,
        target_temp_c: float | None = None,
        sub_tab: str | None = None,
    ) -> None:
        session.switch_suite_slot(suite_slot_id)
        ctx.reviewing_suite_artifact = False
        m_slot = session.drill_into_suite_member(
            suite_slot_id,
            definition_id,
            case_id=case_id,
            service_id=service_id,
            instance_id=instance_id,
            interface_id=interface_id,
            stage_id=stage_id,
            condition_id=condition_id,
            target_freq_hz=target_freq_hz,
            target_temp_c=target_temp_c,
            evaluate=False,
        )
        drawer.value = False
        drawer.hide()
        _schedule_slot_eval(m_slot.slot_id)
        ctx.ui_mode = "member_drill"
        tab_key = f"{suite_slot_id}:{definition_id}"
        if sub_tab in receiver_workspaces:
            receiver_tabs[tab_key] = sub_tab
        target_tab = receiver_tabs.get(tab_key, "design")
        ctx.receiver_tab = target_tab  # type: ignore[assignment]
        ctx.active_workspace = target_tab
        ws_tabs.set_value(target_tab)
        _sync_mode_visibility()
        _refresh_all(rebuild_drawer=True)
        if stage_id is not None and m_slot.selected_stage_id == stage_id:
            _select_stage(stage_id)

    def _exit_member_drill() -> None:
        s_slot = session.active_suite_slot
        drawer.value = False
        drawer.hide()
        drawer.set_visibility(False)
        if s_slot is None:
            _go_hub()
            return
        ctx.ui_mode = "suite"
        target_suite_tab = ctx.suite_tab if ctx.suite_tab in ("brief", "system", "receivers", "evaluate", "review") else "evaluate"
        ctx.on_switch_suite_tab(target_suite_tab)

    def _on_slot_mutated(slot_id: str) -> None:
        sl = session.slots.get(slot_id)
        if sl is None:
            return
        if sl.parent_suite_slot_id and sl.parent_suite_slot_id in session.suite_slots:
            _schedule_suite_eval(sl.parent_suite_slot_id)
        _schedule_slot_eval(slot_id)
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
        should_show = bool(
            reveal
            and stage_id is not None
            and ctx.active_workspace == "design"
            and ctx.ui_mode in ("standalone", "member_drill")
        )
        drawer.set_visibility(should_show)
        drawer.value = should_show
        if should_show:
            drawer.show()
        else:
            drawer.hide()
        if "refresh" in drawer_content_ref:
            drawer_content_ref["refresh"]()
        _refresh_active_workspace()

    def _open_new_design() -> None:
        open_new_design_wizard(
            session,
            on_created=lambda sl: _activate_slot(sl.slot_id, False),
        )

    def _open_new_suite(*, modeled: bool = False) -> None:
        def _open_created_suite(ssl: OpenSuiteSlot) -> None:
            ctx.suite_tab = "evaluate"
            _activate_suite_slot(ssl.slot_id)

        open_new_suite_wizard(
            session,
            workspace_io=ctx.workspace_io,
            on_created=_open_created_suite,
            on_evaluate=_schedule_suite_eval,
            modeled=modeled,
        )

    def _go_hub() -> None:
        ctx.reviewing_suite_artifact = False
        ctx.ui_mode = "hub"
        ctx.active_workspace = "hub"
        drawer.value = False
        drawer.hide()
        drawer.set_visibility(False)
        _refresh_all(rebuild_drawer=False)

    def _apply_prepared_open(prepared: dict[str, Any], *, ws_rel_path: str | None = None) -> None:
        res = session.commit_prepared_open(prepared, ws_rel_path=ws_rel_path)
        kind = res["kind"]
        if kind == "suite":
            ssl = res["slot"]
            _activate_suite_slot(ssl.slot_id)
            if res.get("already_open"):
                ui.notify(f"Focused the open editor for '{ssl.suite.name}'.", type="info")
            elif ssl.last_error:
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
            if res.get("already_open"):
                ui.notify(f"Focused the open editor for '{sl.doc.name}'.", type="info")
            else:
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
            ctx.reviewing_suite_artifact = True
            ctx.ui_mode = "suite"
            review_tab, anchor = {
                "suite_result": ("artifacts", "suite-review-result"),
                "suite_comparison": ("compare", "suite-review-comparison"),
                "suite_replay": ("replay", "suite-review-replay"),
            }[kind]
            ctx.on_open_suite_review(review_tab)
            ctx.on_switch_suite_tab("review")
            ui.run_javascript(f"window.__coredeFocusSuite({json.dumps(anchor)}, true, true)")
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

    async def _open_workspace_file(rel_path: str, *, on_opened: Callable[[], None] | None = None) -> None:
        workspace = ctx.workspace_io
        if workspace is None:
            return
        try:
            target = workspace.resolve_safe_path(rel_path)
            relative_path = target.relative_to(workspace.root).as_posix()
            if existing := session.find_open_workspace_suite(relative_path):
                _activate_suite_slot(existing.slot_id)
                ui.notify(f"Focused the open editor for '{existing.suite.name}'.", type="info")
                if on_opened:
                    on_opened()
                return
            if existing_design := session.find_open_workspace_design(relative_path):
                _activate_slot(existing_design.slot_id, False)
                ui.notify(f"Focused the open editor for '{existing_design.doc.name}'.", type="info")
                if on_opened:
                    on_opened()
                return
            raw = await run.io_bound(workspace.read_text, relative_path)
            prepared = await run.io_bound(session.prepare_open_json_payload, raw, filename=target.name)
            if page_client.is_deleted:
                return
            with page_client:
                ws_rel = relative_path if prepared["kind"] == "suite" or rel_path.endswith((".corede.json", ".corede-suite.json")) else None
                _apply_prepared_open(prepared, ws_rel_path=ws_rel)
                if on_opened:
                    on_opened()
        except Exception as exc:
            if not page_client.is_deleted:
                with page_client:
                    ui.notify(f"Open failed: {exc}", type="negative")

    def _open_workspace_picker() -> None:
        if ctx.workspace_io is None:
            return
        files = ctx.workspace_io.list_workspace_files()
        with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
            ui.label(f"Workspace Files ({ctx.workspace_io.root})").classes("text-sm font-bold mb-2")
            if not files:
                ui.label("No JSON files found in workspace directory.").classes("text-xs text-slate-500")
            else:
                search = ui.input("Search workspace files").props("dense outlined clearable").classes("w-full")
                with ui.column().classes("w-full max-h-[55vh] overflow-auto"):
                    for entry in files:
                        async def _open_ws_entry(rel_p: str = entry.rel_path) -> None:
                            await _open_workspace_file(rel_p, on_opened=dlg.close)

                        searchable = f"{entry.rel_path} {entry.kind}".casefold()
                        with ui.row().classes("w-full items-center justify-between border-b border-slate-100 py-1").bind_visibility_from(
                            search, "value", lambda value, text=searchable: str(value or "").strip().casefold() in text,
                        ):
                            ui.label(f"{entry.rel_path} ({entry.kind})").classes("text-xs text-slate-800 break-all flex-1")
                            ui.button("Open", on_click=_open_ws_entry).props(
                                "flat dense size=sm no-caps color=primary"
                            ).props.update({"aria-label": f"Open {entry.rel_path}"})
            with ui.row().classes("w-full justify-end mt-2"):
                ui.button("Close", on_click=dlg.close).props("flat dense")
        dlg.on("hide", dlg.delete)
        dlg.open()

    def _request_suite_save(
        ssl: OpenSuiteSlot, *, rel_path: str | None = None, on_saved: Callable[[], None] | None = None,
    ) -> None:
        workspace = ctx.workspace_io
        try:
            if workspace is None:
                raw_json, fname, checkpoint = session.prepare_suite_save(ssl.slot_id)
                session.mark_suite_saved(ssl.slot_id, checkpoint, filename=fname)
                ui.download(raw_json.encode("utf-8"), filename=fname)
                ctx.refresh_chrome()
                ui.notify(f"Downloaded {fname}.", type="positive")
                return
            destination, exists, needs_confirmation = session.suite_save_target_info(
                ssl.slot_id, workspace, rel_path=rel_path,
            )
        except (OSError, ValueError, KeyError) as exc:
            ui.notify(f"Suite save error: {exc}", type="negative")
            return

        def _write(*, replace_existing: bool) -> None:
            async def _worker() -> None:
                try:
                    written = await session.save_suite_to_workspace_async(
                        ssl.slot_id, workspace, rel_path=destination, replace_existing=replace_existing,
                    )
                except FileExistsError:
                    if not page_client.is_deleted:
                        with page_client:
                            ui.notify(f"'{destination}' appeared while saving. Review the destination and retry.", type="warning")
                    return
                except Exception as exc:
                    if not page_client.is_deleted:
                        with page_client:
                            ui.notify(f"Suite save error: {exc}", type="negative")
                    return
                if not page_client.is_deleted:
                    with page_client:
                        if on_saved:
                            on_saved()
                        ctx.refresh_chrome()
                        for refresh in ctx.suite_status_refreshers:
                            refresh()
                        ui.notify(
                            f"Saved suite '{ssl.suite.name}' to {written.relative_to(workspace.root).as_posix()}",
                            type="positive",
                        )

            background_tasks.create(_worker(), name=f"suite-save-{ssl.slot_id}")

        if not needs_confirmation:
            _write(replace_existing=exists)
            return

        with ui.dialog() as confirm, ui.card().classes("w-96 p-4"):
            ui.label(f"Overwrite '{destination}'?").classes("text-sm font-bold break-all")
            ui.label(f"Replace the existing workspace file with {ssl.suite.name}.").classes("text-xs text-slate-600")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=confirm.close).props("flat dense")
                if rel_path is None:
                    ui.button("Save As...", on_click=lambda: (confirm.close(), _save_suite_as(ssl))).props("outline dense")
                ui.button(
                    "Overwrite", color="warning",
                    on_click=lambda: (confirm.close(), _write(replace_existing=True)),
                ).props("unelevated dense")
        confirm.open()

    def _save_suite_as(ssl: OpenSuiteSlot | None = None) -> None:
        if ssl is None:
            if not ctx.can_edit_current:
                return
            ssl = session.authoritative_suite_for_context(ctx.edit_workspace)
        if ssl is None or ctx.workspace_io is None:
            return
        default_fname = session.suite_save_filename(ssl.slot_id)
        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
            ui.label("Save SystemSuite As...").classes("text-base font-bold text-slate-900 mb-2")
            fname_in = ui.input("Workspace Filename", value=ssl.workspace_rel_path or default_fname).props(
                "outlined dense"
            ).classes("w-full mb-3")

            def _do_save_as() -> None:
                rel = str(fname_in.value or "").strip()
                if not rel:
                    ui.notify("Filename cannot be empty.", type="warning")
                    return
                if not rel.endswith(".corede-suite.json"):
                    rel = f"{rel}.corede-suite.json"
                _request_suite_save(ssl, rel_path=rel, on_saved=dlg.close)

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Save", icon="save", on_click=_do_save_as).props("unelevated color=positive dense")
        dlg.open()

    def _save_active_slot() -> None:
        if not ctx.can_edit_current:
            return
        ssl = session.authoritative_suite_for_context(ctx.edit_workspace)
        if ssl is not None:
            if ssl.last_error:
                with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
                    ui.label("Save Draft with Evaluation Error?").classes("text-sm font-bold text-amber-900")
                    ui.label(
                        f"Current evaluation failed ({ssl.last_error}). The saved draft will reopen in editable repair mode."
                    ).classes("text-xs text-slate-700")
                    with ui.row().classes("w-full justify-end gap-2"):
                        ui.button("Cancel", on_click=dlg.close).props("flat dense")
                        ui.button(
                            "Save Draft Anyway", color="warning",
                            on_click=lambda: (dlg.close(), _request_suite_save(ssl)),
                        ).props("unelevated dense")
                dlg.open()
            else:
                _request_suite_save(ssl)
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
        except FileExistsError as exc:
            with ui.dialog() as dlg, ui.card().classes("w-96"):
                ui.label("Receiver file changed").classes("font-semibold")
                ui.label(str(exc)).classes("text-sm")
                name = ui.input("New workspace filename").props("outlined dense").classes("w-full")

                def save_copy() -> None:
                    if not name.value or not name.value.strip().endswith(".corede.json"):
                        ui.notify("Enter a new filename ending in .corede.json.", type="warning")
                        return
                    try:
                        written, unresolved = session.save_slot_to_workspace(
                            sl.slot_id, ctx.workspace_io, filename=name.value.strip(),
                        )
                    except (ValueError, OSError) as error:
                        ui.notify(str(error), type="negative")
                        return
                    dlg.close()
                    ctx.refresh_chrome()
                    _refresh_active_workspace()
                    ui.notify(
                        f"Saved {written.name}" + (f" with unresolved assets: {', '.join(unresolved)}" if unresolved else "."),
                        type="warning" if unresolved else "positive",
                    )

                with ui.row().classes("w-full justify-end"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Save As", on_click=save_copy).props("unelevated dense")
            dlg.open()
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
        def _close() -> None:
            was_active = ctx.ui_mode == "standalone" and session.active_slot_id == slot_id
            session.close_slot(slot_id)
            receiver_tabs.pop(slot_id, None)
            if was_active:
                next_slot = next((item for item in session.slots.values() if not item.parent_suite_slot_id), None)
                if next_slot:
                    _activate_slot(next_slot.slot_id, True)
                else:
                    _go_hub()
            else:
                _refresh_all(rebuild_drawer=True)

        if not sl.is_dirty:
            _close()
            return
        with ui.dialog() as dlg, ui.card().classes("w-80 p-4"):
            ui.label(f"Close unsaved '{sl.doc.name}'?").classes("text-sm font-bold mb-2")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button(
                    "Discard & Close",
                    color="negative",
                    on_click=lambda: (dlg.close(), _close()),
                ).props("unelevated dense")
        dlg.open()

    def _confirm_close_suite_slot(suite_slot_id: str) -> None:
        ssl = session.suite_slots.get(suite_slot_id)
        if ssl is None:
            return
        def _close_suite() -> None:
            was_active = ctx.ui_mode in ("suite", "member_drill") and session.active_suite_slot_id == suite_slot_id
            session.close_suite_slot(suite_slot_id)
            ctx.suite_finding_returns.pop(suite_slot_id, None)
            for k in [key for key in receiver_tabs if key == suite_slot_id or key.startswith(f"{suite_slot_id}:")]:
                receiver_tabs.pop(k, None)
            if was_active and not ctx.reviewing_suite_artifact:
                if session.active_suite_slot_id:
                    _activate_suite_slot(session.active_suite_slot_id)
                else:
                    _go_hub()
            else:
                _refresh_all(rebuild_drawer=True)

        if not ssl.is_dirty:
            _close_suite()
            return
        with ui.dialog() as dlg, ui.card().classes("w-80 p-4"):
            ui.label(f"Close unsaved suite '{ssl.suite.name}'?").classes("text-sm font-bold mb-2")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button(
                    "Discard & Close",
                    color="negative",
                    on_click=lambda: (dlg.close(), _close_suite()),
                ).props("unelevated dense")
        dlg.open()

    def _rename_suite_slot() -> None:
        if not ctx.can_edit_current:
            return
        ssl = session.authoritative_suite_for_context(ctx.edit_workspace)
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
        if not ctx.can_edit_current:
            return
        changed, s_sid, d_sid = session.undo_context(ctx.edit_workspace)
        if not changed:
            return
        if s_sid:
            _schedule_suite_eval(s_sid)
        if d_sid and d_sid in session.slots:
            _schedule_slot_eval(d_sid)
        _refresh_all(rebuild_drawer=True)
        ui.notify("Undid last edit.", type="info")

    def _do_redo() -> None:
        if not ctx.can_edit_current:
            return
        changed, s_sid, d_sid = session.redo_context(ctx.edit_workspace)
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
            ui.download(html_doc.encode("utf-8"), filename=fname, media_type="text/html; charset=utf-8")
            ui.notify(f"Downloaded {fname}", type="positive")
        except Exception as exc:
            ui.notify(f"Report generation error: {exc}", type="negative", timeout=8000)

    # Wire context callbacks
    ctx.on_activate_slot = _activate_slot
    ctx.on_slot_mutated = _on_slot_mutated
    ctx.on_ensure_domain_async = _ensure_domain_async
    ctx.on_open_new_design = _open_new_design
    ctx.on_open_new_suite = _open_new_suite
    ctx.on_open_modeled_suite = lambda: _open_new_suite(modeled=True)
    ctx.on_go_hub = _go_hub
    ctx.on_open_file_dialog = _open_file_dialog
    ctx.on_open_workspace_picker = _open_workspace_picker
    ctx.on_open_workspace_file = _open_workspace_file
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
    ctx.on_eval_member_slot = _schedule_slot_eval
    ctx.on_drill_into_suite_member = _drill_into_suite_member
    ctx.on_exit_member_drill = _exit_member_drill
    ctx.on_activate_suite_slot = _activate_suite_slot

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
            with ui.row().classes(
                "w-full items-center justify-between gap-2 px-2 py-1 bg-white rounded shadow-sm flex-wrap"
            ):
                with ui.tabs(value="evaluate").props(
                    "dense inline-label outside-arrows mobile-arrows align=left"
                ).classes("corede-suite-nav bg-white") as suite_tabs:
                    st_brief = ui.tab("brief", label="Brief", icon="assignment")
                    st_system = ui.tab("system", label="System", icon="account_tree")
                    st_receivers = ui.tab("receivers", label="Receivers", icon="memory")
                    st_evaluate = ui.tab("evaluate", label="Evaluate", icon="assessment")
                    st_review = ui.tab("review", label="Review", icon="fact_check")
                build_suite_context_selectors(ctx)

            with ui.tab_panels(suite_tabs, value=st_evaluate).props("animated=false").classes("w-full bg-white rounded shadow-sm p-2.5 overflow-hidden"):
                with ui.tab_panel(st_brief).classes("p-1"):
                    ctx.workspace_refreshers["suite_brief"] = build_suite_brief_workspace(ctx)
                with ui.tab_panel(st_system).classes("p-1"):
                    ctx.workspace_refreshers["suite_system"] = build_suite_system_workspace(ctx)
                with ui.tab_panel(st_receivers).classes("p-1"):
                    ctx.workspace_refreshers["suite_receivers"] = build_suite_receivers_workspace(ctx)
                with ui.tab_panel(st_evaluate).classes("p-1"):
                    eval_ref = build_suite_evaluate_workspace(ctx)
                    ctx.workspace_refreshers["suite_evaluate"] = eval_ref
                    ctx.workspace_refreshers["suite"] = eval_ref
                with ui.tab_panel(st_review).classes("p-1"):
                    ctx.workspace_refreshers["suite_review"] = build_suite_review_workspace(ctx)

        # Mode 3: Receiver workbench shared by standalone and embedded designs
        receiver_workbench_panel = ui.column().classes("w-full gap-1.5")
        with receiver_workbench_panel:
            build_receiver_context_and_scenario_bar(ctx)
            with ui.tabs(value="design").props(
                "dense inline-label outside-arrows mobile-arrows align=left no-caps"
            ).classes("w-full bg-white rounded shadow-sm text-xs") as ws_tabs:
                tab_design = ui.tab("design", label="Design & Ladder", icon="stacked_line_chart").classes("px-1.5")
                tab_freq_plan = ui.tab("freq_plan", label="Frequency Plan", icon="tune").classes("px-1.5")
                tab_optimize = ui.tab("optimize", label="Optimize & Compare", icon="compare_arrows").classes("px-1.5")
                tab_audits = ui.tab("audits", label="RF Integrity Audits", icon="shield").classes("px-1.5")
                tab_coherence = ui.tab("coherence", label="Coherence & Array", icon="radar").classes("px-1.5")
                tab_signoff = ui.tab("signoff", label="Sign-Off & Export", icon="verified").classes("px-1.5")

            with ui.tab_panels(ws_tabs, value=tab_design).props("animated=false").classes("w-full bg-white rounded shadow-sm p-2.5 overflow-hidden"):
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
            recovered_nav["ui_mode"] = ctx.ui_mode
            recovered_nav["suite_tab"] = ctx.suite_tab
            recovered_nav["receiver_tab"] = ctx.receiver_tab
            recovered_nav["active_workspace"] = ctx.active_workspace
            hub_panel.set_visibility(ctx.ui_mode == "hub")
            suite_shell.set_visibility(ctx.ui_mode == "suite")
            member_visible = (
                ctx.ui_mode in ("standalone", "member_drill") and session.active_slot is not None
            )
            receiver_workbench_panel.set_visibility(member_visible)
            design_drawer_allowed = member_visible and ctx.active_workspace == "design"
            cur_sl = session.active_slot
            drawer_open = bool(design_drawer_allowed and cur_sl is not None and cur_sl.selected_stage_id is not None and drawer.value)
            drawer.set_visibility(drawer_open)
            if not drawer_open:
                drawer.value = False
                drawer.hide()

        def _switch_ws(ws_name: str) -> None:
            if ws_name == "suite":
                ctx.ui_mode = "suite"
                _switch_suite_tab(ctx.suite_tab)
                return
            if ws_name not in receiver_workspaces:
                return
            if ctx.ui_mode == "member_drill":
                s_slot = session.active_suite_slot
                if s_slot is not None and s_slot.drilled_definition_id:
                    receiver_tabs[f"{s_slot.slot_id}:{s_slot.drilled_definition_id}"] = ws_name
            elif session.active_slot_id and ctx.ui_mode != "hub":
                receiver_tabs[session.active_slot_id] = ws_name
            ctx.receiver_tab = ws_name  # type: ignore[assignment]
            ctx.active_workspace = ws_name
            if ws_name != "design":
                drawer.value = False
                drawer.hide()
                drawer.set_visibility(False)
            if ws_tabs.value != ws_name:
                ws_tabs.set_value(ws_name)
            _sync_mode_visibility()
            _refresh_active_workspace()
            ui.timer(0.06, _refresh_active_workspace, once=True)

        def _switch_suite_tab(tab_name: str, *, refresh_workspace: bool = True) -> None:
            if tab_name not in ("brief", "system", "receivers", "evaluate", "review"):
                return
            ctx.ui_mode = "suite"
            if tab_name != "review":
                ctx.reviewing_suite_artifact = False
            ctx.suite_tab = tab_name  # type: ignore[assignment]
            if suite_tabs.value != tab_name:
                suite_tabs.set_value(tab_name)
            drawer.value = False
            drawer.hide()
            drawer.set_visibility(False)
            ctx.active_workspace = f"suite_{tab_name}"
            _sync_mode_visibility()
            ctx.refresh_chrome()
            if refresh_workspace:
                _refresh_active_workspace()

        def _focus_suite_object(target: str, meta: dict[str, Any]) -> None:
            s_slot = session.active_suite_slot
            if s_slot is None:
                return
            if target in ("receivers", "system", "brief") and meta.get("finding_id"):
                ctx.suite_finding_returns[s_slot.slot_id] = {
                    **meta, "target": target, "anchor": "suite-finding-inspector",
                    "return_case_id": s_slot.active_case_id, "return_service_id": s_slot.active_service_id,
                }
            returning = target == "evaluate" and "return_case_id" in meta
            case_id = meta.get("return_case_id" if returning else "case_id")
            service_id = meta.get("return_service_id" if returning else "service_id")
            if case_id or service_id:
                session.set_suite_active_context(
                    s_slot.slot_id, case_id=case_id, service_id=service_id,
                )
            if target == "receivers" and meta.get("definition_id"):
                _drill_into_suite_member(
                    s_slot.slot_id,
                    str(meta["definition_id"]),
                    case_id=meta.get("case_id"),
                    service_id=meta.get("service_id"),
                    instance_id=meta.get("instance_id"),
                    interface_id=meta.get("interface_id"),
                    stage_id=meta.get("stage_id"),
                    condition_id=meta.get("condition_id"),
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
            if target == "system" and isinstance(anchor, str):
                if anchor.startswith(("suite-power", "suite-window", "suite-joint", "evidence")):
                    ctx.on_select_suite_system_subtab("evidence")
                elif anchor.startswith(("suite-plane", "plane")):
                    ctx.on_select_suite_system_subtab("planes")
                else:
                    ctx.on_select_suite_system_subtab("routing")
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
        ui.timer(0, lambda: ui.run_javascript("window.__coredeObserveSuiteNavigation()"), once=True)
        ui.timer(0.05, lambda: ui.run_javascript("window.__coredeInitStageThreads?.()"), once=True)


def main(
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    show: bool = False,
    workspace_dir: Path | str | None = None,
) -> None:
    """Launch the NiceGUI RF-as-Code workbench server."""
    global _ACTIVE_WORKSPACE_DIR, _ENABLE_SESSION_RECOVERY
    _ENABLE_SESSION_RECOVERY = True
    if workspace_dir is not None:
        mgr = WorkspaceDirManager(workspace_dir)
        _ACTIVE_WORKSPACE_DIR = mgr.root
    else:
        _ACTIVE_WORKSPACE_DIR = None
    ui.run(
        host=host,
        port=port,
        title="corede RF Workbench",
        show=show,
        reload=False,
        reconnect_timeout=30.0,
        storage_secret=secrets.token_urlsafe(32),
    )


if __name__ == "__main__":
    main(show=True)
