"""Milestone 3 tests: guided narrow 1D sweep, target-scope filtering, and staleness guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

import corede.engine as rf
from corede.ui.session import WorkbenchSession


def _make_sweep_doc(*, enabled_targets: list[str], target_mds_dbm: float = -130.0) -> rf.DesignDocument:
    chain = rf.Chain(
        name="Sweep Test Chain",
        antenna=rf.Antenna(id="ant", vswr=1.0, gain_db=0.0, t_ant_mode="ieee_290k"),
        stages=[
            rf.GenericLNA("lna1", gain_db=18.0, nf_db=1.5, iip3_dbm=14.0, p1db_dbm=2.0),
            rf.GenericDSA("dsa1", attenuation_db=4.0, iip3_dbm=None),
        ],
        adc=rf.create_generic_adc("adc1", fs_hz=4.0e9),
        rbw_hz=1e3,
        rtbw_hz=10e6,
        snr_min_db=10.0,
    )
    spec = rf.RequirementSpec(
        name="Sweep Spec",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=target_mds_dbm if "MDS" in enabled_targets else None,
        sfdr3_db=85.0,
    )
    return rf.DesignDocument(
        name="Sweep Design",
        chain=chain,
        requirements=rf.DesignRequirements(spec=spec, enabled_targets=enabled_targets),
        scenario=rf.EvaluationScenario(
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            n_points=5,
            grid_mode="fixed",
            rbw_hz=1e3,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=25.0,
            max_blocker_dbm=-30.0,
            linearity_mode="incoherent",
            conservatism=rf.ConservatismConfig.nominal().model_copy(update={"linearity_mode": "incoherent"}),
        ),
    )


def test_guided_sweep_zero_and_one_target_constraints_and_sources() -> None:
    """Zero enabled targets excludes SFDR2/SFDR3 defaults; one enabled target checks only that target."""
    sess = WorkbenchSession()
    slot0 = sess.open_document(_make_sweep_doc(enabled_targets=[]), evaluate=True)
    sw0, specs0 = sess.run_guided_sweep_1d(slot0.slot_id, "dsa1", "attenuation_db", [0.0, 4.0, 8.0])
    assert [s.name for s in specs0] == ["Valid cascade noise figure", "Stage P1dB headroom"]
    assert all(s.source in ("model_validity", "operating_constraint") for s in specs0)
    _, findings0, _ = sess.preview_guided_sweep_point(slot0.slot_id, 1)
    assert {f.name for f in findings0} == {"Stage P1dB headroom"}

    slot1 = sess.open_document(_make_sweep_doc(enabled_targets=["MDS"], target_mds_dbm=-130.0), evaluate=True)
    sw1, specs1 = sess.run_guided_sweep_1d(slot1.slot_id, "dsa1", "attenuation_db", [0.0, 4.0, 8.0])
    assert [s.name for s in specs1] == ["Valid cascade noise figure", "Stage P1dB headroom", "RBW sensitivity"]
    assert specs1[-1].source == "enabled_target"
    assert sw1.feasible_mask is not None


def test_guided_sweep_point_ref_pass_band_fail_and_missing_iip3() -> None:
    """Detects a point passing at reference frequency but failing elsewhere, and blocks missing-IIP3 SFDR3 pass."""
    # LNA with 1.5 dB NF at 2.1 GHz and 20 dB NF at 2.3 GHz -> passes at 2.1 GHz, fails at 2.3 GHz
    doc = _make_sweep_doc(enabled_targets=["MDS"], target_mds_dbm=-128.0)
    lna_slope = doc.chain.stages[0].model_copy(
        update={"nf_vs_freq_hz": [(2.1e9, 1.5), (2.2e9, 1.5), (2.3e9, 20.0)]}
    )
    doc = doc.model_copy(
        update={
            "chain": rf.replace_stage_preserving_id(doc.chain, "lna1", lna_slope),
            "reference_view": rf.ReferenceViewSelection(freq_idx=0),
        }
    )
    sess = WorkbenchSession()
    slot = sess.open_document(doc, evaluate=True)
    sw, _ = sess.run_guided_sweep_1d(slot.slot_id, "dsa1", "attenuation_db", [0.0, 2.0])
    assert sw.feasible_mask is not None
    assert bool(sw.feasible_mask[0, 0]) is True
    assert bool(sw.feasible_mask[0, -1]) is False
    prev, findings, _ = sess.preview_guided_sweep_point(slot.slot_id, 0)
    assert "Ref (2100 MHz): PASS" in prev["description"]
    assert "FAIL" in prev["description"]
    assert any(not f.passed and math.isclose(f.freq_hz, 2.3e9) for f in findings)

    # Missing IIP3 on LNA with SFDR3 enabled -> cannot be feasible
    doc_iip3 = _make_sweep_doc(enabled_targets=["SFDR3"])
    lna_no_iip3 = doc_iip3.chain.stages[0].model_copy(update={"iip3_dbm": None})
    doc_iip3 = doc_iip3.model_copy(update={"chain": rf.replace_stage_preserving_id(doc_iip3.chain, "lna1", lna_no_iip3)})
    slot_i = sess.open_document(doc_iip3, evaluate=True)
    sw_i, _ = sess.run_guided_sweep_1d(slot_i.slot_id, "dsa1", "attenuation_db", [0.0, 2.0])
    assert sw_i.feasible_mask is not None
    assert not np.any(sw_i.feasible_mask)


def test_guided_sweep_preview_discard_adopt_stale_block_and_2d_smoke() -> None:
    """Preview/adopt matches direct reevaluation; editing an input blocks stale adoption; 2D Pareto smoke works."""
    sess = WorkbenchSession()
    slot = sess.open_document(_make_sweep_doc(enabled_targets=["MDS"], target_mds_dbm=-125.0), evaluate=True)
    sw, _ = sess.run_guided_sweep_1d(slot.slot_id, "dsa1", "attenuation_db", [0.0, 2.0, 6.0])

    # Preview & discard leaves doc unchanged
    sess.preview_guided_sweep_point(slot.slot_id, 2)
    slot.pending_preview = None
    assert slot.doc.chain.stages[1].attenuation_db == 4.0  # type: ignore[union-attr]

    # Preview then edit scenario -> stale adoption rejected
    sess.preview_guided_sweep_point(slot.slot_id, 2)
    sess.update_operating_temp(slot.slot_id, 85.0)
    assert not sess.is_preview_current(slot.slot_id)
    assert not sess.adopt_preview(slot.slot_id)

    # Re-run sweep, preview, adopt, and verify parity with direct reevaluation
    sw2, _ = sess.run_guided_sweep_1d(slot.slot_id, "dsa1", "attenuation_db", [0.0, 2.0, 6.0])
    sess.preview_guided_sweep_point(slot.slot_id, 2)
    assert sess.adopt_preview(slot.slot_id)
    sess.evaluate_slot_sync(slot.slot_id)
    assert slot.last_record is not None
    assert np.allclose(slot.last_record.metrics["MDS"].values, sw2.mds_rbw_dbm[2], atol=1e-9)

    # Existing 2D Pareto sweep smoke check
    sw2d = rf.sweep_2d(
        slot.doc.chain,
        ("lna1", "gain_db"),
        [15.0, 18.0],
        ("dsa1", "attenuation_db"),
        [0.0, 4.0],
        np.linspace(2.1e9, 2.3e9, 5),
        spec=slot.doc.requirements.spec,
    )
    assert sw2d.pareto_mask.shape == (2, 2, 5)
