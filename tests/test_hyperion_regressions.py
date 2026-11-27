"""Regression tests for bugs uncovered during the HYPERION-32 stress trial."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from corede.engine import (
    ADC,
    Antenna,
    Chain,
    CoherenceSetup,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    GenericDSA,
    GenericLNA,
    LPIAuditResult,
    RequirementSpec,
    SupplyRail,
    level_chain_gain,
)
from corede.engine.cascade import LPIStateEmission
from corede.render import plot_lpi_spectrum
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_import_s2p_cli_no_circular_import(tmp_path: Path) -> None:
    """`corede import-s2p` must run directly without circular ImportError."""
    s2p = REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p"
    out_yaml = tmp_path / "lna_test.yaml"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "corede.cli",
            "import-s2p",
            str(s2p),
            "--output",
            str(out_yaml),
            "--kind",
            "lna",
            "--id",
            "lna_test",
            "--nf-db",
            "1.5",
            "--iip3-dbm",
            "14.0",
            "--non-interactive",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_yaml.exists()


def test_tabs_optimize_uses_target_adc_loading_db() -> None:
    """Workspace 2 Gain Leveler must pass target_adc_loading_db, not target_gain_db."""
    src = (REPO_ROOT / "src/corede/ui/tabs_optimize.py").read_text(encoding="utf-8")
    assert "target_gain_db=" not in src
    assert "target_adc_loading_db=" in src

    chain = Chain(
        name="Lvl-Test",
        antenna=Antenna(id="ant1"),
        stages=[
            GenericLNA("lna1", gain_db=38.0, nf_db=1.5),
            GenericDSA("dsa1", attenuation_db=4.0),
        ],
        adc=ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-155.0),
    )
    res = level_chain_gain(chain, "dsa1", np.linspace(1.0e9, 2.0e9, 5), target_adc_loading_db=8.0)
    assert res.converged
    assert np.isfinite(res.new_value)


def test_rail_rollup_scales_by_n_channels_and_invalidates_cache() -> None:
    """WorkbenchSession rail_rollup must scale by doc.coherence.n_channels and invalidate on change."""
    chain = Chain(
        name="Rail-16Ch",
        antenna=Antenna(id="ant1"),
        stages=[
            GenericLNA("lna1", gain_db=18.0, nf_db=1.5).model_copy(
                update={"power_rails": [SupplyRail(rail_name="VDD_5V", voltage_v=5.0, current_ma=100.0, max_current_ma=2000.0)]}
            )
        ],
        adc=ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-155.0, dc_power_w=1.0),
    )
    doc = DesignDocument(
        name="Rail-16Ch",
        chain=chain,
        coherence=CoherenceSetup(n_antennas=16, n_channels=16),
        requirements=DesignRequirements(spec=RequirementSpec(name="S", f_min_hz=1e9, f_max_hz=2e9, rtbw_hz=100e6, rbw_hz=1e3)),
        scenario=EvaluationScenario(f_min_hz=1e9, f_max_hz=2e9, n_points=5),
    )
    sess = WorkbenchSession()
    slot = sess.open_document(doc, evaluate=True)
    caches = sess.ensure_domain(slot.slot_id, "rail_rollup")
    assert caches.rail_rollup is not None
    assert caches.rail_rollup.channel_multiplier == 16
    assert caches.rail_rollup.total_load_power_w == pytest.approx(16.0 * (0.5 + 1.0))

    sess.update_doc(
        slot.slot_id,
        lambda d: d.model_copy(update={"coherence": d.coherence.model_copy(update={"n_channels": 4})}),
    )
    sess.evaluate_slot_sync(slot.slot_id)
    assert not sess.is_domain_fresh(slot.slot_id, "rail_rollup")
    caches_4 = sess.ensure_domain(slot.slot_id, "rail_rollup")
    assert caches_4.rail_rollup is not None
    assert caches_4.rail_rollup.channel_multiplier == 4


def test_plot_lpi_spectrum_places_unevaluated_note_at_bottom() -> None:
    """LPI chart note for unevaluated emitters must sit below x-axis rather than y=1.08."""
    lpi = LPIAuditResult(
        max_lpi_dbm=-95.0,
        pcb_isolation_floor_db=-55.0,
        emissions=[
            LPIStateEmission(
                state_name="high_gain",
                emitter_id="lo1",
                emitter_kind="lo",
                freq_hz=10e9,
                source_power_dbm=13.0,
                reverse_iso_db=73.0,
                oob_s12_clamped=False,
                antenna_emission_dbm=-60.0,
                margin_db=-35.0,
            )
        ],
        worst_case_emission_dbm=-60.0,
        worst_case_state_name="high_gain",
        worst_case_emitter_id="lo1",
        worst_case_freq_hz=10e9,
        margin_db=-35.0,
        compliant=False,
        audit_status="evaluated",
        unevaluated_emitters=["adc1 (clock_kickback_dbm unset)"],
    )
    fig = plot_lpi_spectrum(lpi)
    anns = list(fig.layout.annotations or ())
    note_ann = next(a for a in anns if "unevaluated" in (a.text or ""))
    assert note_ann.yref == "paper"
    assert note_ann.y < 0.0
    assert fig.layout.margin.b >= 100


def test_coherence_ui_allows_above_16_antennas() -> None:
    """Wizard and Coherence workspace must permit >16 antenna arrays."""
    coh_src = (REPO_ROOT / "src/corede/ui/tabs_coherence.py").read_text(encoding="utf-8")
    wiz_src = (REPO_ROOT / "src/corede/ui/wizard.py").read_text(encoding="utf-8")
    assert "max=16" not in coh_src
    assert "max=16" not in wiz_src


def test_compare_seed_common_scenario_tracking() -> None:
    """seed_common_scenario_from resets customized flag and records seed source."""
    sess = WorkbenchSession()
    sl_a = sess.open_preset("Direct-RF Shelter LNA (L/S-Band)", evaluate=False)
    sl_b = sess.open_preset("Direct-RF Mast-Head LNA (L/S-Band)", evaluate=False)
    sess.compare.source_a = f"doc:{sl_a.slot_id}"
    sess.compare.source_b = f"doc:{sl_b.slot_id}"
    sess.compare.common_scenario_customized = True
    sess.seed_common_scenario_from("a")
    assert not sess.compare.common_scenario_customized
    assert sess.compare.common_scenario_seed_source == f"doc:{sl_a.slot_id}"
