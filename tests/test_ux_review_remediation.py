"""Regression tests for all P0–P2 defects and UI/UX architectural reworks from the
independent hands-on RF systems engineer review (ESM-2Ch-100M-6G).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

import corede.engine as rf
from corede.designs.presets.sub6_baseline import direct_rf_shelter_chain, get_presets
from corede.engine import (
    Allocation,
    CaseAssignment,
    ChassisBoundary,
    ChassisPowerEntry,
    ChassisPowerRequirement,
    ComplianceStatus,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    FreqGridRange,
    FreqIntervalHz,
    Handoff,
    LNA,
    OperatingCase,
    OperatingCondition,
    OperatingConfiguration,
    PhysicalRFPlane,
    ReceiverDefinition,
    ReceiverInstance,
    RequirementSpec,
    SampleGridSpec,
    SampledTargetRequirement,
    Service,
    SourceNoiseBasis,
    StaticHandoffRequirement,
    SuiteBrief,
    SystemInterface,
    SystemSuite,
    evaluate_suite,
    generate_override_snippet,
)
from corede.render import (
    plot_suite_chassis_power,
    plot_suite_comparison_metric,
    plot_suite_sampled_metric,
    render_suite_svg,
)
from corede.ui.arch_picker import apply_starter_estimated_lna_noise_params, preset_option_labels
from corede.ui.session import WorkbenchSession
from corede.ui.wizard import _WizardDraft


def _make_review_suite(
    *,
    mds_limit_dbm: float = -116.0,
    noise_mode: str = "member_antenna",
    direct_map: bool = True,
    power_entries: list[ChassisPowerEntry] | None = None,
) -> SystemSuite:
    spec_lo = RequirementSpec(
        name="Low Band",
        f_min_hz=100e6,
        f_max_hz=1200e6,
        rtbw_hz=20e6,
        rbw_hz=10e3,
        ref_snr_db=10.0,
        target_mds_dbm=mds_limit_dbm,
    )
    ch1 = apply_starter_estimated_lna_noise_params(rf.suggest_architectures(spec_lo)[0].chain)
    # Ensure residential T_ant on antenna when testing external noise dominance
    if ch1.antenna is not None:
        ch1 = ch1.model_copy(update={"antenna": ch1.antenna.model_copy(update={"t_ant_mode": "residential"})})
    doc1 = DesignDocument(
        name="Direct-RF Low",
        chain=ch1,
        scenario=EvaluationScenario(f_min_hz=100e6, f_max_hz=1200e6, rbw_hz=10e3, rtbw_hz=20e6, snr_min_db=10.0),
        requirements=DesignRequirements(spec=spec_lo, enabled_targets=[]),
    )

    spec_hi = RequirementSpec(
        name="High Band",
        f_min_hz=1200e6,
        f_max_hz=3000e6,
        rtbw_hz=20e6,
        rbw_hz=10e3,
        ref_snr_db=10.0,
        target_mds_dbm=mds_limit_dbm,
    )
    ch2 = apply_starter_estimated_lna_noise_params(rf.suggest_architectures(spec_hi)[-1].chain)
    doc2 = DesignDocument(
        name="Superhet High",
        chain=ch2,
        scenario=EvaluationScenario(f_min_hz=1200e6, f_max_hz=3000e6, rbw_hz=10e3, rtbw_hz=20e6, snr_min_db=10.0),
        requirements=DesignRequirements(spec=spec_hi, enabled_targets=[]),
    )

    corr1 = {"p_nat_1": "p_ant"} if direct_map else {}
    corr2 = {"p_nat_2": "p_ant"} if direct_map else {}

    brief = SuiteBrief(
        brief_id="br_review",
        engineering_question="Can two receivers satisfy 100-3000 MHz MDS and 35 W chassis power?",
        source_revision="Rev A",
        physical_planes=[PhysicalRFPlane(plane_id="p_ant", label="Antenna Launch Port")],
        chassis_boundary=ChassisBoundary(boundary_id="b_chassis", label="28V Chassis Inlet"),
        cases=[
            OperatingCase(
                case_id="c_main",
                label="Steady Acquisition",
                sampled_temp_corners_c=[25.0],
                conditions=[OperatingCondition(condition_id="dwell_nom", label="Nominal Steady Dwell", temp_c=25.0)],
            )
        ],
        services=[
            Service(
                service_id="svc_main",
                case_id="c_main",
                label="Primary Acquisition Service",
                required_plane_id="p_ant",
                required_intervals_hz=[FreqIntervalHz(f_min_hz=100e6, f_max_hz=3000e6)],
                sample_grid=SampleGridSpec(
                    ranges=[FreqGridRange(f_min_hz=100e6, f_max_hz=3000e6, n_points=7)]
                ),
                rbw_hz=10e3,
                rtbw_hz=20e6,
                ref_snr_db=10.0,
                linearity_mode="coherent",
                source_noise_basis=SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode=noise_mode),
            )
        ],
        requirements=[
            SampledTargetRequirement(
                requirement_id="req_mds",
                label="Primary Acquisition Service MDS",
                service_id="svc_main",
                metric="MDS",
                limit=mds_limit_dbm,
                admit_estimated=True,
            ),
            StaticHandoffRequirement(
                requirement_id="req_handoff",
                label="Crossover MDS step",
                service_id="svc_main",
                handoff_scope="every_change",
                check_kind="metric_step",
                metric="MDS",
                max_abs_step=2.0,
                admit_estimated=True,
            ),
            ChassisPowerRequirement(
                requirement_id="req_power",
                label="Chassis <= 35 W",
                boundary_id="b_chassis",
                case_condition_scopes={"c_main": ["dwell_nom"]},
                max_power_w=35.0,
                measured_only=False,
            ),
        ],
    )

    suite = SystemSuite(
        suite_id="ste_review_01",
        lineage_id="lin_review_01",
        name="ESM-2Ch-Review",
        brief=brief,
        designs=[
            ReceiverDefinition(definition_id="def_rx1", label="Direct-RF Low", design=doc1),
            ReceiverDefinition(definition_id="def_rx2", label="Superhet High", design=doc2),
        ],
        instances=[
            ReceiverInstance(
                instance_id="inst_rx1",
                label="Low-Band Board",
                definition_id="def_rx1",
                native_plane_id="p_nat_1",
                chassis_membership="included",
            ),
            ReceiverInstance(
                instance_id="inst_rx2",
                label="High-Band Board",
                definition_id="def_rx2",
                native_plane_id="p_nat_2",
                chassis_membership="included",
            ),
        ],
        interfaces=[
            SystemInterface(
                interface_id="if_rx1",
                label="Low Input",
                target_instance_id="inst_rx1",
                exposed_plane_ids=["p_nat_1"],
                direct_plane_correspondence=corr1,
            ),
            SystemInterface(
                interface_id="if_rx2",
                label="High Input",
                target_instance_id="inst_rx2",
                exposed_plane_ids=["p_nat_2"],
                direct_plane_correspondence=corr2,
            ),
        ],
        configurations=[
            OperatingConfiguration(
                config_id="cfg_steady",
                label="Steady Config",
                instance_modes={"inst_rx1": "active", "inst_rx2": "active"},
                interface_availability={"if_rx1": "available", "if_rx2": "available"},
            )
        ],
        case_assignments=[CaseAssignment(case_id="c_main", config_id="cfg_steady")],
        allocations=[
            Allocation(
                allocation_id="al_1",
                service_id="svc_main",
                instance_id="inst_rx1",
                interface_id="if_rx1",
                eligible_intervals_hz=[FreqIntervalHz(f_min_hz=100e6, f_max_hz=1200e6)],
                priority=1,
            ),
            Allocation(
                allocation_id="al_2",
                service_id="svc_main",
                instance_id="inst_rx2",
                interface_id="if_rx2",
                eligible_intervals_hz=[FreqIntervalHz(f_min_hz=1200e6, f_max_hz=3000e6)],
                priority=2,
            ),
        ],
        handoffs=[
            Handoff(
                handoff_id="ho_1",
                service_id="svc_main",
                seam_freq_hz=1200e6,
                from_allocation_id="al_1",
                to_allocation_id="al_2",
            )
        ],
    )
    if power_entries:
        suite = suite.model_copy(
            update={"verification_inputs": suite.verification_inputs.model_copy(update={"chassis_power_entries": power_entries})}
        )
    return suite


# ---------------------------------------------------------------------------
# P0-1: Member 1D Sweep enforces active Suite governing targets
# ---------------------------------------------------------------------------
def test_p0_1_member_1d_sweep_enforces_suite_governing_targets_and_standalone_margin_label() -> None:
    suite = _make_review_suite(mds_limit_dbm=-116.0, noise_mode="member_antenna", direct_map=True)
    sess = WorkbenchSession()
    ssl = sess.create_new_suite(suite, evaluate=True)
    m_slot = sess.drill_into_suite_member(ssl.slot_id, "def_rx1", evaluate=True)

    eval_doc, _scen_ov, _fg, ctx_summary = sess.build_suite_member_eval_inputs(m_slot.slot_id)
    assert "MDS" in eval_doc.requirements.enabled_targets
    assert eval_doc.requirements.spec.target_mds_dbm == pytest.approx(-116.0)
    assert ctx_summary is not None and ctx_summary["plane_mapped"] is True

    # Diagnostic domains (budget & signoff) must accept Suite-Context overlaid eval_doc revision cleanly
    caches_budget = sess.ensure_domain(m_slot.slot_id, "budget", evaluate_if_needed=False)
    assert caches_budget.budget is not None and "budget" not in caches_budget.errors
    caches_signoff = sess.ensure_domain(m_slot.slot_id, "signoff", evaluate_if_needed=False)
    assert caches_signoff.signoff_compliance is not None and "signoff" not in caches_signoff.errors

    # Sweep DSA attenuation 0..12 dB -> at 100 MHz residential T_ant (~16,000 K), MDS fails -116 dBm everywhere!
    dsa = next(s for s in m_slot.doc.chain.stages if s.kind == "dsa")
    sw, _ = sess.run_guided_sweep_1d(m_slot.slot_id, dsa.id, "attenuation_db", np.linspace(0.0, 12.0, 5))
    assert sw.feasible_mask is not None
    assert not np.any(np.all(sw.feasible_mask, axis=1)), "1D sweep must report 0/5 band-feasible while failing Suite MDS (-116 dBm)"
    assert sw.min_constraint_violation_summary and "0/5 feasible" in sw.min_constraint_violation_summary

    preview, findings, _ = sess.preview_guided_sweep_point(m_slot.slot_id, 0)
    assert any(not f.passed for f in findings)
    assert "FAIL" in preview["description"]
    assert "Evaluated band: PASS" not in preview["description"]

    # Standalone design with enabled_targets=[] must label Operating margins only (never unqualified PASS)
    st_slot = sess.open_document(m_slot.doc, evaluate=True)
    assert st_slot.doc.requirements.enabled_targets == []
    sess.run_guided_sweep_1d(st_slot.slot_id, dsa.id, "attenuation_db", np.linspace(0.0, 6.0, 3))
    st_preview, _, _ = sess.preview_guided_sweep_point(st_slot.slot_id, 0)
    assert "Operating margins only" in st_preview["description"]
    assert "PASS" not in st_preview["description"]


# ---------------------------------------------------------------------------
# P1-2: Modeled chassis power entry with Interval bound gives explicit diagnostic
# ---------------------------------------------------------------------------
def test_p1_2_modeled_interval_power_entry_reports_explicit_reason_with_human_labels() -> None:
    from corede.engine.suite_eval import compute_power_basis_revision

    base_suite = _make_review_suite(noise_mode="nominal_290k")
    rev1 = compute_power_basis_revision(
        base_suite, boundary_id="b_chassis", config_id="cfg_steady",
        scope_kind="owner", owner_id="inst_rx1", covered_owner_ids=[],
        condition_ids=["dwell_nom"], case_id="c_main",
    )
    rev2 = compute_power_basis_revision(
        base_suite, boundary_id="b_chassis", config_id="cfg_steady",
        scope_kind="owner", owner_id="inst_rx2", covered_owner_ids=[],
        condition_ids=["dwell_nom"], case_id="c_main",
    )
    entries = [
        ChassisPowerEntry(
            entry_id="pe_rx1",
            boundary_id="b_chassis",
            scope_kind="owner",
            owner_id="inst_rx1",
            config_id="cfg_steady",
            case_id="c_main",
            condition_ids=["dwell_nom"],
            bound_kind="interval",
            lower_w=7.0,
            upper_w=11.0,
            origin="modeled",
            source_ref="Thermal model Rev A",
            basis_revision=rev1,
        ),
        ChassisPowerEntry(
            entry_id="pe_rx2",
            boundary_id="b_chassis",
            scope_kind="owner",
            owner_id="inst_rx2",
            config_id="cfg_steady",
            case_id="c_main",
            condition_ids=["dwell_nom"],
            bound_kind="nominal",
            power_w=14.0,
            uncertainty_plus_minus_w=2.0,
            origin="modeled",
            source_ref="Thermal model Rev A",
            basis_revision=rev2,
        ),
    ]
    suite = _make_review_suite(noise_mode="nominal_290k", power_entries=entries)
    rec = evaluate_suite(suite)
    p_row = next(r for r in rec.governing_rows if r.method == "chassis_power")
    assert p_row.status == ComplianceStatus.UNEVALUATED
    assert "Modeled origin" in p_row.reason
    assert "Nominal value" in p_row.reason
    assert "Low-Band Board" in p_row.reason
    # Unconsumed modeled-interval entry must not be silently marked referenced
    assert "pe_rx1" not in p_row.evidence_refs


# ---------------------------------------------------------------------------
# P2-2 & P2-6: Plot ergonomics, human-readable labels, non-overlapping seams
# ---------------------------------------------------------------------------
def test_p2_2_suite_plots_and_diagram_use_human_labels_and_clean_layouts() -> None:
    suite = _make_review_suite(noise_mode="nominal_290k", direct_map=True)
    rec_a = evaluate_suite(suite)

    # 1. Sampled MDS plot: human service title & horizontal bottom legend
    fig_mds = plot_suite_sampled_metric(rec_a, "svc_main", "MDS", include_exploratory=True)
    assert "Primary Acquisition Service" in (fig_mds.layout.title.text or "")
    assert "svc_main" not in (fig_mds.layout.title.text or "")
    assert fig_mds.layout.legend.orientation == "h"
    assert float(fig_mds.layout.legend.y) < 0

    # 2. Chassis Power plot: human x-axis labels & textposition="none" (no vertical bar text)
    fig_pwr = plot_suite_chassis_power(rec_a)
    bar_traces = [t for t in fig_pwr.data if t.type == "bar"]
    assert bar_traces
    for bt in bar_traces:
        assert bt.textposition == "none"
        assert all("c_main:dwell_nom" not in str(x) for x in (bt.x or ()))
        assert any("Steady Acquisition" in str(x) for x in (bt.x or ()))

    # 3. A vs B comparison overlay: both seam annotations placed at top (never colliding with bottom x-axis)
    forked = rf.fork_system_suite(suite, new_name="ESM-2Ch-Review B")
    # Move seam on fork from 1200 MHz to 1500 MHz
    forked = forked.model_copy(
        update={
            "allocations": [
                forked.allocations[0].model_copy(update={"eligible_intervals_hz": [FreqIntervalHz(f_min_hz=100e6, f_max_hz=1500e6)]}),
                forked.allocations[1].model_copy(update={"eligible_intervals_hz": [FreqIntervalHz(f_min_hz=1500e6, f_max_hz=3000e6)]}),
            ],
            "handoffs": [forked.handoffs[0].model_copy(update={"seam_freq_hz": 1500e6})],
        }
    )
    rec_b = evaluate_suite(forked)
    fig_cmp = plot_suite_comparison_metric(rec_a, rec_b, "svc_main", "MDS")
    seam_annots = [a for a in (fig_cmp.layout.annotations or ()) if "seam" in str(a.text or "")]
    assert len(seam_annots) >= 2
    for ann in seam_annots:
        assert float(ann.y) >= 0.9, f"Seam annotation should sit at top of plot, got y={ann.y} ({ann.text})"

    # 4. SystemSuite SVG header shows human suite name without raw (ste_...) clutter in main text
    svg = render_suite_svg(rec_a)
    assert "ESM-2Ch-Review" in svg
    assert "ESM-2Ch-Review (ste_review_01)" not in svg


# ---------------------------------------------------------------------------
# P2-4: Embedded member .model_copy override emits actual stage edits
# ---------------------------------------------------------------------------
def test_p2_4_embedded_member_override_snippet_emits_stage_delta() -> None:
    suite = _make_review_suite(noise_mode="nominal_290k")
    sess = WorkbenchSession()
    ssl = sess.create_new_suite(suite, evaluate=False)
    m_slot = sess.drill_into_suite_member(ssl.slot_id, "def_rx1", evaluate=False)
    dsa = next(s for s in m_slot.doc.chain.stages if s.kind == "dsa")
    old_att = float(dsa.attenuation_db)
    sess.update_stage_fields(m_slot.slot_id, dsa.id, {"attenuation_db": old_att + 2.0})

    assert m_slot.pinned_baseline_chain is not None
    snippet = generate_override_snippet(m_slot.pinned_baseline_chain, m_slot.doc.chain)
    assert "# No changes relative to baseline." not in snippet
    assert "attenuation_db" in snippet


# ---------------------------------------------------------------------------
# P2-5 & P1-3 helper: Wizard linearity default & preset scalar-NF labels
# ---------------------------------------------------------------------------
def test_p2_5_wizard_linearity_default_and_preset_labels() -> None:
    assert _WizardDraft().linearity_mode == "coherent"
    labels = preset_option_labels(get_presets())
    assert any("scalar NF" in lbl for lbl in labels.values())


# ---------------------------------------------------------------------------
# Browser E2E: P0-3 persistent wizard, P1-1 async refresh, P1-5 drawer isolation,
# P1-6 contextual member_drill & RECEIVERS inventory
# ---------------------------------------------------------------------------
def test_browser_drilldown_persistent_wizard_drawer_isolation_and_stage_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exceptions: list[BaseException] = []

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as app_mod

        suite = _make_review_suite(noise_mode="nominal_290k")
        sess = WorkbenchSession()
        monkeypatch.setattr(app_mod, "WorkbenchSession", lambda: sess)
        monkeypatch.setattr(app_mod, "_ACTIVE_WORKSPACE_DIR", None)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions.append(exc))

        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")

                    # P0-3: New SystemSuite wizard modal is persistent (won't silently close on Escape)
                    user.find(kind=ui.button, content="New SystemSuite").click()
                    await user.should_see("New SystemSuite — Project Setup Wizard", retries=15)
                    dlgs = [d for d in user.find(kind=ui.dialog).elements if d.value]
                    assert dlgs and dlgs[-1].props.get("persistent") is True
                    user.find(kind=ui.button, content="Cancel").click()

                    # Open suite directly into session via hub action & verify RECEIVERS inventory + member_drill
                    ssl = sess.create_new_suite(suite, evaluate=True)
                    # Navigate into suite via Hub -> open created suite
                    await user.open("/")
                    await user.should_see("ESM-2Ch-Review", retries=15)
                    user.find(kind=ui.button, content="ESM-2Ch-Review").click()
                    await user.should_see("Manage Power & Evidence in System", retries=15)

                    # P1-6: Receivers tab shows System-Altitude Inventory (not stacked Member Workbench)
                    user.find(kind=ui.tab, content="Receivers").click()
                    await user.should_see("Installed & Embedded Receivers", retries=15)
                    await user.should_see("Direct-RF Low", retries=15)
                    await user.should_see("Superhet High", retries=15)

                    # Drill into Direct-RF Low -> member_drill mode with compact breadcrumb
                    open_lo = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("aria-label") == "Open Direct-RF Low in Member Workbench"
                    )
                    with open_lo:
                        next(e for e in open_lo._event_listeners.values() if e.type == "click").handler(None)
                    await user.should_see("Back to ESM-2Ch-Review", retries=15)
                    await user.should_see("Suite Member: ESM-2Ch-Review › Direct-RF Low", retries=15)

                    # P1-1: Mutating stage inside member_drill commits cleanly without staying stuck stale
                    m_slot = sess.active_slot
                    assert m_slot is not None
                    dsa = next(s for s in m_slot.doc.chain.stages if s.kind == "dsa")
                    await asyncio.sleep(0.4)
                    # Trigger mutation through the UI handler path (edit DSA + click Apply Changes)
                    stage_card = next(
                        c for c in user.find(kind=ui.card).elements
                        if c.props.get("data-stage-id") == dsa.id
                    )
                    with stage_card:
                        next(e for e in stage_card._event_listeners.values() if e.type == "click").handler()
                    await user.should_see(f"Edit Stage: {dsa.id}", retries=15)
                    att_in = next(
                        n for n in user.find(kind=ui.number).elements
                        if n.props.get("aria-label") == "DSA Attenuation (dB)"
                    )
                    att_in.set_value(float(dsa.attenuation_db) + 2.0)
                    user.find(kind=ui.button, content="Apply Changes").click()
                    for _ in range(40):
                        if not m_slot.result_stale and not m_slot.is_evaluating:
                            break
                        await asyncio.sleep(0.1)
                    assert not m_slot.result_stale and not m_slot.is_evaluating, (
                        "Member slot remained stuck stale/evaluating after stage edit!"
                    )

                    # P1-5: Exit drill-down and switch to BRIEF -> right drawer must be hidden!
                    user.find(kind=ui.button, content="Back to ESM-2Ch-Review").click()
                    await user.should_see("Installed & Embedded Receivers", retries=15)
                    user.find(kind=ui.tab, content="Brief").click()
                    await user.should_not_see("Click any stage card or table link to inspect & edit.")
                    drawers = [
                        el for el in user.client.elements.values()
                        if isinstance(el, ui.right_drawer)
                    ]
                    assert drawers and all(not d.visible and not d.value for d in drawers)
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled exceptions: {exceptions}"
