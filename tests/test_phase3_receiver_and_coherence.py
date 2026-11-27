"""Phase 3 tests — In-Suite Receiver Construction, Frequency Plan, Coherence & Block Evidence."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from corede import engine as rf
from corede.ui.session import WorkbenchSession


def _make_phase3_suite() -> rf.SystemSuite:
    return rf.SystemSuite(
        name="Phase 3 Wideband Suite",
        brief=rf.SuiteBrief(
            physical_planes=[
                rf.PhysicalRFPlane(plane_id="plane_ant", label="Antenna Plane"),
            ],
            cases=[
                rf.OperatingCase(
                    case_id="c_sim",
                    label="Simultaneous Wideband",
                    acquisition_mode="simultaneous_independent",
                    sampled_temp_corners_c=[25.0],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc_wb",
                    case_id="c_sim",
                    label="2–8 GHz WB",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=8.0e9)],
                    required_plane_id="plane_ant",
                    rtbw_hz=40.0e6,
                    rbw_hz=10.0e3,
                    ref_snr_db=10.0,
                )
            ],
        ),
    )


def test_in_suite_translating_receiver_switched_bank_cots_and_section_grouping() -> None:
    """Build translating superhet inside a suite, add COTS/SwitchedBank/Surge/BiasTee/Placeholder & duplicate section."""
    sess = WorkbenchSession()
    ssl = sess.create_new_suite(_make_phase3_suite(), evaluate=False)

    # 1. Starter receiver from suggest_architectures
    spec = rf.RequirementSpec(
        name="Superhet Starter",
        f_min_hz=2.0e9,
        f_max_hz=8.0e9,
        rtbw_hz=40.0e6,
        rbw_hz=10.0e3,
        ref_snr_db=10.0,
    )
    sugs = rf.suggest_architectures(spec)
    assert len(sugs) >= 1
    starter_doc = rf.DesignDocument(
        name="Superhet Starter",
        chain=sugs[0].chain,
        scenario=rf.EvaluationScenario(f_min_hz=2.0e9, f_max_hz=8.0e9, rtbw_hz=40e6, rbw_hz=10e3),
        requirements=rf.DesignRequirements(spec=spec),
    )
    _, did_starter = sess.create_receiver_in_suite(
        ssl.slot_id,
        mode="starter",
        label="Superhet Starter",
        starter_doc=starter_doc,
        direct_map_to_plane_id="plane_ant",
    )
    assert any(d.definition_id == did_starter for d in ssl.suite.designs)
    assert len(ssl.suite.interfaces) == 1
    assert "plane_ant" in ssl.suite.interfaces[0].direct_plane_correspondence.values()

    # 2. Empty receiver built manually with SwitchedBank, SurgeArrestor, BiasTee, COTS, Placeholder
    _, did_empty = sess.create_receiver_in_suite(
        ssl.slot_id,
        mode="empty",
        label="Manual Superhet",
        include_adc=True,
        direct_map_to_plane_id="plane_ant",
    )
    m_slot = sess.drill_into_suite_member(ssl.slot_id, did_empty, evaluate=False)

    sess.add_stage(m_slot.slot_id, "surge_arrestor")
    sess.add_stage(m_slot.slot_id, "bias_tee")
    _, sb = sess.add_stage(m_slot.slot_id, "switched_bank")
    assert isinstance(sb, rf.SwitchedBank)
    assert len(sb.branches) == 2

    # Add sub-stage to branch b1 & reorder branches
    sess.add_stage_to_bank_branch(m_slot.slot_id, sb.id, "b1", "lna")
    sb_now = next(s for s in m_slot.doc.chain.stages if s.id == sb.id)
    assert isinstance(sb_now, rf.SwitchedBank)
    assert len(sb_now.branches[0].stages) == 2
    sess.update_switched_bank(
        m_slot.slot_id,
        sb.id,
        lambda b: b.model_copy(update={"branches": [b.branches[1], b.branches[0]]}),
    )
    sb_reordered = next(s for s in m_slot.doc.chain.stages if s.id == sb.id)
    assert isinstance(sb_reordered, rf.SwitchedBank)
    assert sb_reordered.branches[0].branch_id == "b2"

    # COTS catalog part & opaque placeholder
    cots = rf.list_packaged_cots_parts()
    assert len(cots) >= 1
    _, cots_node = sess.add_cots_catalog_stage(m_slot.slot_id, cots[0]["yaml_path"])
    assert cots_node.id in {s.id for s in m_slot.doc.chain.stages}

    ph = rf.create_generic_stage("placeholder", "ph_1")
    _, ph_added = sess.add_custom_stage(m_slot.slot_id, ph)
    assert ph_added.get_param_provenance("s_params").origin == "opaque_placeholder"

    # Add Mixer & IF Filter
    _, mx = sess.add_stage(m_slot.slot_id, "mixer")
    assert isinstance(mx, rf.Mixer)
    sess.add_stage(m_slot.slot_id, "filter")

    # Stage section grouping & duplicate section
    first_two = [m_slot.doc.chain.stages[0].id, m_slot.doc.chain.stages[1].id]
    _, dup_ids = sess.duplicate_stage_section(m_slot.slot_id, first_two, group_label="FE Copy")
    assert len(dup_ids) == 2
    assert set(dup_ids).isdisjoint(set(first_two))
    d_obj = next(d for d in ssl.suite.designs if d.definition_id == did_empty)
    assert len(d_obj.stage_groups) == 1
    assert d_obj.stage_groups[0].stage_ids == dup_ids


def test_unknown_stage_rating_authoring_and_clear_with_provenance() -> None:
    """Unset IIP3 reports Unknown, can be authored with provenance, and cleared back to Unknown."""
    from corede.designs.presets.sub6_baseline import get_presets

    sess = WorkbenchSession()
    sl = sess.open_preset(next(iter(get_presets().keys())), evaluate=False)
    lna = next(s for s in sl.doc.chain.stages if isinstance(s, rf.LNA))

    # Clear IIP3 -> Unknown
    sess.update_stage_scalar_datasheet(sl.slot_id, lna.id, {}, clear_fields=["iip3_dbm"])
    lna_unk = next(s for s in sl.doc.chain.stages if s.id == lna.id)
    assert getattr(lna_unk, "iip3_dbm") is None
    assert lna_unk.get_param_provenance("iip3").source == "unknown"

    # Author IIP3 with measured provenance + note
    sess.update_stage_scalar_datasheet(
        sl.slot_id,
        lna.id,
        {"iip3_dbm": 18.5},
        source="evb_measured",
        note="Two-tone bench measurement at 25C",
    )
    lna_set = next(s for s in sl.doc.chain.stages if s.id == lna.id)
    assert getattr(lna_set, "iip3_dbm") == 18.5
    prov = lna_set.get_param_provenance("iip3")
    assert prov.source == "evb_measured"
    assert prov.note == "Two-tone bench measurement at 25C"


def test_frequency_plan_summary_if_plan_sweep_and_adopt_undo() -> None:
    """compute_frequency_plan_summary, sweep_if_plan, adopt_if_plan_candidate, and undo."""
    sess = WorkbenchSession()
    spec = rf.RequirementSpec(
        name="Superhet Plan",
        f_min_hz=2.0e9,
        f_max_hz=2.4e9,
        rtbw_hz=40.0e6,
        rbw_hz=10.0e3,
        ref_snr_db=10.0,
    )
    sugs = rf.suggest_architectures(spec)
    sh_sug = next(s for s in sugs if any(isinstance(st, rf.Mixer) for st in s.chain.stages))
    doc = rf.DesignDocument(
        name="Superhet Plan",
        chain=sh_sug.chain,
        scenario=rf.EvaluationScenario(f_min_hz=2.0e9, f_max_hz=2.4e9, rtbw_hz=40e6, rbw_hz=10e3),
        requirements=rf.DesignRequirements(spec=spec),
    )
    sl = sess.open_document(doc, evaluate=False)
    rf_freqs = np.linspace(2.0e9, 2.4e9, 9)
    summary = rf.compute_frequency_plan_summary(sl.doc.chain, rf_freqs, rtbw_hz=40e6)
    assert summary["has_mixers"] is True
    assert len(summary["mixers"]) >= 1
    assert summary["adc"] is not None

    m1 = next(s for s in sl.doc.chain.stages if isinstance(s, rf.Mixer))
    orig_lo = float(m1.lo_freq_hz)
    orig_side = m1.lo_side

    cands = rf.sweep_if_plan(sl.doc.chain, rf_freqs, [700e6, 900e6], lo_sides=("high", "low"))
    assert len(cands) >= 1
    best = cands[0]

    sess.adopt_if_plan_candidate(sl.slot_id, m1.id, lo_freq_hz=best.lo1_freq_hz, lo_side=best.lo_side)
    m1_new = next(s for s in sl.doc.chain.stages if s.id == m1.id)
    assert isinstance(m1_new, rf.Mixer)
    assert m1_new.lo_freq_hz == best.lo1_freq_hz

    assert sess.undo(sl.slot_id) is True
    m1_restored = next(s for s in sl.doc.chain.stages if s.id == m1.id)
    assert isinstance(m1_restored, rf.Mixer)
    assert m1_restored.lo_freq_hz == orig_lo
    assert m1_restored.lo_side == orig_side


def test_per_channel_coherence_table_trees_and_suite_undo() -> None:
    """Nonuniform signed per-channel delays, LO/Cal trees, channel add/remove preview, and suite undo."""
    from corede.designs.presets.sub6_baseline import get_presets

    sess = WorkbenchSession()
    ssl = sess.create_new_suite(_make_phase3_suite(), evaluate=False)
    _, did = sess.create_receiver_in_suite(
        ssl.slot_id, mode="preset", label="DF RX", preset_name=next(iter(get_presets().keys()))
    )
    m_slot = sess.drill_into_suite_member(ssl.slot_id, did, evaluate=False)

    # Increase n_antennas to 5, resize to 3 channels and set nonuniform signed vectors
    sess.update_doc(
        m_slot.slot_id,
        lambda d: d.model_copy(update={"coherence": d.coherence.model_copy(update={"n_antennas": 5})}),
    )
    sess.resize_coherence_channels(m_slot.slot_id, 3)
    sess.update_coherence_vectors(
        m_slot.slot_id,
        rf_delay_s=[0.0, -0.15e-9, 0.25e-9],
        if1_delay_s=[0.0, 0.4e-9, -0.2e-9],
        if2_delay_s=[0.0, 0.05e-9, 0.1e-9],
        clock_skew_ps=[0.0, -3.5, 4.2],
        dsa_step_delta_db=[0.0, 0.15, -0.1],
    )
    lo1 = rf.LOTree(
        id="lo1_t",
        lo_id="lo1",
        source=rf.GenericLO("lo1_src", freq_hz=4.0e9, power_dbm=13.0),
        branches=[rf.LOBranch(channel_id=f"CH{i+1}", path_delay_s=i * 5e-12) for i in range(3)],
    )
    cal = rf.CalTree(id="cal_t", coupler=rf.GenericCoupler("cpl1", coupling_db=20.0))
    sess.update_coherence_tree(m_slot.slot_id, "lo1_tree", lo1)
    sess.update_coherence_tree(m_slot.slot_id, "cal_tree", cal)

    rm_prev = sess.preview_coherence_channel_removal(m_slot.slot_id, [1])
    assert rm_prev["removed_channel_labels"] == ["CH2"]
    assert rm_prev["dropped_tree_branches"]["lo1_tree"] == ["CH2"]

    # Add 4th channel then undo via context
    sess.resize_coherence_channels(m_slot.slot_id, 4)
    assert m_slot.doc.coherence.n_channels == 4
    changed, s_sid, d_sid = sess.undo_context("coherence")
    assert changed is True
    assert s_sid == ssl.slot_id
    assert d_sid == m_slot.slot_id
    assert m_slot.doc.coherence.n_channels == 3
    assert m_slot.doc.coherence.per_channel_rf_delay_s == [0.0, -0.15e-9, 0.25e-9]
    assert m_slot.doc.coherence.per_channel_if1_delay_s == [0.0, 0.4e-9, -0.2e-9]
    assert m_slot.doc.coherence.lo1_tree is not None
    assert m_slot.doc.coherence.cal_tree is not None

    # Suite member definition matches member slot
    d_obj = next(d for d in ssl.suite.designs if d.definition_id == did)
    assert d_obj.design.coherence.per_channel_clock_skew_ps == [0.0, -3.5, 4.2]


def test_evidence_origin_if_mapped_rf_span_and_suite_replacement_impact() -> None:
    """IF-domain block reports mapped RF span; evidence_origin persists; suite replacement impact lists stale items."""
    from corede.designs.presets.elint_dual_superhet import get_elint_presets

    sess = WorkbenchSession()
    suite = _make_phase3_suite()
    ssl = sess.create_new_suite(suite, evaluate=False)
    _, did = sess.create_receiver_in_suite(
        ssl.slot_id,
        mode="preset",
        label="ELINT Superhet",
        preset_name=next(iter(get_elint_presets().keys())),
        direct_map_to_plane_id="plane_ant",
    )
    inst_id = ssl.suite.instances[0].instance_id
    # Add power + window observations to verify replacement impact preview
    iface_id = ssl.suite.interfaces[0].interface_id
    sess.upsert_suite_power_entry(
        ssl.slot_id,
        rf.ChassisPowerEntry(
            entry_id="pwr_1",
            scope_kind="owner",
            boundary_id="chassis_main",
            owner_id=inst_id,
            config_id="cfg_default",
            bound_kind="upper",
            power_w=12.0,
            basis_revision="rev0",
        ),
    )
    sess.upsert_suite_window_observation(
        ssl.slot_id,
        rf.WindowObservation(
            observation_id="win_1",
            instance_id=inst_id,
            interface_id=iface_id,
            config_id="cfg_default",
            plane_id="plane_ant",
            criterion="in_band_flatness",
            support_mode="usable_rf_intervals",
            intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=8.0e9)],
            basis_revision="rev0",
        ),
    )

    m_slot = sess.drill_into_suite_member(ssl.slot_id, did, evaluate=False)
    # Find an IF-domain stage (after Mixer 1)
    mixers = [i for i, s in enumerate(m_slot.doc.chain.stages) if isinstance(s, rf.Mixer)]
    if_stage = next(s for s in m_slot.doc.chain.stages[mixers[0] + 1 :] if isinstance(s, rf.LNA))
    span = rf.resolve_stage_local_eval_span(m_slot.doc, if_stage.id)
    assert span.domain in ("IF1", "IF2")
    assert span.mapped_rf_span_hz is not None

    _, prev = sess.apply_stage_bench_nf(
        m_slot.slot_id,
        if_stage.id,
        [(100e6, 2.1), (5000e6, 2.4)],
        source_condition="matched_50ohm",
        note="Chamber sweep at 25C",
        evidence_origin="measured",
    )
    assert prev.local_span.mapped_rf_span_hz is not None
    bnd = next(b for b in m_slot.doc.evidence_bindings if b.stage_id == if_stage.id and b.param_group == "nf")
    assert bnd.evidence_origin == "measured"

    impact = sess.preview_suite_member_replacement_impact(m_slot.slot_id, if_stage.id)
    assert impact is not None
    assert inst_id in impact["affected_instance_ids"]
    assert "pwr_1" in impact["stale_power_entry_ids"]
    assert "win_1" in impact["stale_window_observation_ids"]


def test_phase3_ui_modules_import_cleanly() -> None:
    """All Phase 3 UI modules import without error."""
    import corede.ui.app  # noqa: F401
    import corede.ui.coherence_trees  # noqa: F401
    import corede.ui.evidence_dialog  # noqa: F401
    import corede.ui.freq_plan_view  # noqa: F401
    import corede.ui.stage_editor  # noqa: F401
    import corede.ui.tabs_coherence  # noqa: F401
    import corede.ui.tabs_design  # noqa: F401
