"""Archetype B — Wideband Microwave SIGINT & Pulsed-ELINT Dual-Superhet Preset (Phase 2).

Minerva / Gekata-class 2-18 GHz Dual-Superheterodyne receiver with:
- Sub-octave SwitchedBank preselector (4 branches, SPnT C_junc & isolation caveat)
- COTS .s2p-backed LNA & IF1 filter loaded via load_cots_yaml()
- High-side LO1 (with x2 Multiplier & fractional-N PLL metadata) -> 6 GHz IF1
- Low-side LO2 -> 350-1150 MHz IF2 -> 1:2 Balun -> complex R||C 2.5 GSPS IF ADC
- Pulsed-ELINT matched-filter spec (100 ns pulse, Pd=0.9, Pfa=1e-6, Np=10)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from corede.engine import (
    ADC,
    Antenna,
    BandSpec,
    ButterworthFilter,
    Chain,
    FilterBranch,
    GenericBalun,
    GenericDSA,
    GenericLimiter,
    GenericLNA,
    GenericMixer,
    GenericMultiplier,
    GenericSurgeArrestor,
    GenericSwitchedBank,
    RequirementSpec,
    load_cots_yaml,
)

_COTS_DIR = Path(__file__).resolve().parents[2] / "parts" / "cots"


def elint_dual_superhet_spec() -> RequirementSpec:
    """Archetype B wideband microwave SIGINT / Pulsed-ELINT spec (2-18 GHz)."""
    return RequirementSpec(
        name="Microwave SIGINT / Pulsed-ELINT (2-18 GHz)",
        f_min_hz=2.0e9,
        f_max_hz=18.0e9,
        rtbw_hz=400e6,
        rbw_hz=30e3,
        target_mds_dbm=-120.0,
        target_elint_mds_dbm=-92.0,
        ref_snr_db=10.0,
        sfdr3_db=72.0,
        sfdr2_db=65.0,
        fixed_spur_sfdr_db=74.0,
        image_rejection_db=70.0,
        max_lpi_dbm=-90.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        max_dc_power_w=18.0,
        pulse_width_s=100e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=10,
    )


def elint_default_bands() -> list[BandSpec]:
    """Sub-octave Ku-band high-IF1 window and wideband 2-18 GHz reference bands."""
    return [
        BandSpec(band_id="band_17_18g", f_low_hz=17.2e9, f_high_hz=18.0e9, max_blocker_dbm=-25.0, n_points=9),
        BandSpec(band_id="band_2_6g", f_low_hz=2.0e9, f_high_hz=6.0e9, max_blocker_dbm=-20.0, n_points=9),
    ]


def elint_dual_superhet_chain() -> Chain:
    """Archetype B Dual-Superheterodyne chain (2-18 GHz front end, 6 GHz IF1, 0.35-1.15 GHz IF2)."""
    ant = Antenna(
        id="ant1",
        name="2-18 GHz Spiral/Horn",
        vswr=2.1,
        gain_type="ieee",
        gain_db=3.0,
        t_ant_mode="ieee_290k",
    )
    adc = ADC(
        id="adc1",
        name="2.5 GSPS IF2 ADC",
        fs_hz=2.5e9,
        v_fs_pp_v=2.0,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.25e-12,
        nsd_dbfs_hz=-154.0,
        enob=10.8,
        sigma_t_int_s=45e-15,
        f_adc_bw_hz=3.5e9,
        sfdr_db=76.0,
        n_interleave=2,
        offset_spur_dbfs=-78.0,
        gain_mismatch_db=0.05,
        timing_skew_rms_s=120e-15,
        dither_power_dbfs=-22.0,
        dither_crest_db=6.0,
        dither_band_hz=(1.18e9, 1.24e9),
        dc_power_w=2.2,
    )

    lna_rf = (
        load_cots_yaml(_COTS_DIR / "lna_wb_2_18g.yaml")
        if (_COTS_DIR / "lna_wb_2_18g.yaml").exists()
        else GenericLNA("lna_wb_2_18g", gain_db=17.0, nf_db=1.5, iip3_dbm=13.0, p1db_dbm=2.0, dc_power_w=0.55)
    )
    if1_bpf = (
        load_cots_yaml(_COTS_DIR / "bpf_if1_6g.yaml")
        if (_COTS_DIR / "bpf_if1_6g.yaml").exists()
        else ButterworthFilter("bpf_if1_6g", f_low_hz=5.2e9, f_high_hz=6.8e9, order=5, insertion_loss_db=1.8)
    )
    if2_amp = (
        load_cots_yaml(_COTS_DIR / "lna_if_driver.yaml")
        if (_COTS_DIR / "lna_if_driver.yaml").exists()
        else GenericLNA("lna_if_driver", gain_db=18.0, nf_db=2.4, iip3_dbm=26.0, p1db_dbm=15.0, dc_power_w=0.8)
    )

    presel_bank = GenericSwitchedBank(
        "presel_bank",
        name="2-18 GHz Sub-Octave Bank",
        branches=[
            FilterBranch(
                branch_id="b1_2_3p5",
                f_low_hz=2.0e9,
                f_high_hz=3.5e9,
                stages=[ButterworthFilter("bpf_b1", f_low_hz=1.9e9, f_high_hz=3.6e9, order=5, insertion_loss_db=1.5)],
            ),
            FilterBranch(
                branch_id="b2_3p5_6p2",
                f_low_hz=3.5e9,
                f_high_hz=6.2e9,
                stages=[ButterworthFilter("bpf_b2", f_low_hz=3.4e9, f_high_hz=6.3e9, order=5, insertion_loss_db=1.6)],
            ),
            FilterBranch(
                branch_id="b3_6p2_10p8",
                f_low_hz=6.2e9,
                f_high_hz=10.8e9,
                stages=[ButterworthFilter("bpf_b3", f_low_hz=6.0e9, f_high_hz=11.0e9, order=5, insertion_loss_db=1.8)],
            ),
            FilterBranch(
                branch_id="b4_10p8_18",
                f_low_hz=10.8e9,
                f_high_hz=18.0e9,
                stages=[ButterworthFilter("bpf_b4", f_low_hz=10.5e9, f_high_hz=18.2e9, order=5, insertion_loss_db=2.0)],
            ),
        ],
        switch_loss_db=0.8,
        switch_isolation_db=48.0,
        c_junc_f=0.04e-12,
    )

    mix1 = GenericMixer(
        "mix1",
        name="RF->IF1 Mixer (High-Side LO1)",
        lo_freq_hz=24.0e9,
        lo_side="high",
        conversion_gain_db=-7.5,
        nf_db=8.0,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=22.0,
        iip2_dbm=52.0,
        p1db_dbm=12.0,
        vswr_rf=1.35,
        vswr_if=1.35,
    ).model_copy(
        update={
            "lo_multiplier": GenericMultiplier("lo1_x2", factor=2, subharmonic_rejection_dbc=28.0),
            "pll_ref_hz": 100e6,
            "pll_is_fractional": True,
            "group_delay_s": 0.2e-9,
        }
    )

    mix2 = GenericMixer(
        "mix2",
        name="IF1->IF2 Mixer (Low-Side LO2)",
        lo_freq_hz=5.65e9,
        lo_side="low",
        conversion_gain_db=-7.0,
        nf_db=7.5,
        nf_spec_type="ssb",
        r_irm_db=20.0,
        iip3_dbm=24.0,
        iip2_dbm=55.0,
        p1db_dbm=13.0,
        vswr_rf=1.3,
        vswr_if=1.3,
    ).model_copy(update={"group_delay_s": 0.2e-9})

    stages = [
        GenericSurgeArrestor("sa1", name="EMP Arrestor", insertion_loss_db=0.3, vswr=1.2),
        GenericLimiter("lim1", name="Ku-Band PIN Limiter", insertion_loss_db=0.7, clamping_threshold_dbm=10.0),
        lna_rf,
        presel_bank,
        mix1,
        if1_bpf,
        GenericLNA("if1_amp", name="IF1 Gain Block", gain_db=14.0, nf_db=2.2, iip3_dbm=22.0, p1db_dbm=12.0, dc_power_w=0.5),
        mix2,
        ButterworthFilter("bpf_if2", name="IF2 Roofing Filter", f_low_hz=250e6, f_high_hz=1.2e9, order=5, insertion_loss_db=1.3),
        GenericDSA("dsa1", name="IF2 AGC DSA", attenuation_db=4.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
        if2_amp,
        GenericBalun("bal1", name="1:2 IF2 ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
    ]

    return Chain(
        name="Dual-Superhet ELINT (17.2-18 GHz -> 6 GHz IF1 -> IF2)",
        stages=stages,
        antenna=ant,
        adc=adc,
        rbw_hz=30e3,
        rtbw_hz=400e6,
        snr_min_db=12.0,
    )


def get_elint_presets() -> dict[str, tuple[Chain, RequirementSpec, np.ndarray]]:
    """Return Archetype B Dual-Superhet preset paired with RequirementSpec and RF grid."""
    spec = elint_dual_superhet_spec()
    freqs = np.linspace(17.2e9, 17.95e9, 11)
    return {
        "Dual-Superhet ELINT (2-18 GHz Ku-Window)": (elint_dual_superhet_chain(), spec, freqs),
    }
