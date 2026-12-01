"""Reference sub-6 GHz COMINT / DF receiver presets (Phase 1 baseline).

Domain presets live strictly under designs/presets/ so engine/ remains
100% generic and free of vendor/program hardcoding.
"""

from __future__ import annotations

import numpy as np

from corede.engine import (
    ADC,
    Antenna,
    BandSpec,
    ButterworthFilter,
    Chain,
    CoaxCable,
    GenericBalun,
    GenericBiasTee,
    GenericDSA,
    GenericLimiter,
    GenericLNA,
    GenericMixer,
    GenericSurgeArrestor,
    RequirementSpec,
)


def sub6_comint_spec() -> RequirementSpec:
    """Archetype A tactical COMINT/DF baseline spec (VHF through 3 GHz)."""
    return RequirementSpec(
        name="Sub-6 GHz COMINT/DF Baseline",
        f_min_hz=25e6,
        f_max_hz=3.0e9,
        rtbw_hz=20e6,
        rbw_hz=1e3,
        target_mds_dbm=-118.0,
        ref_snr_db=10.0,
        sfdr3_db=75.0,
        sfdr2_db=70.0,
        fixed_spur_sfdr_db=75.0,
        image_rejection_db=70.0,
        max_lpi_dbm=-90.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        max_dc_power_w=12.0,
    )


def sub6_default_bands() -> list[BandSpec]:
    """VHF external-noise-limited corner + L/S-band sensitivity corner."""
    return [
        BandSpec(band_id="vhf_70_100", f_low_hz=70e6, f_high_hz=100e6, max_blocker_dbm=-25.0, n_points=9),
        BandSpec(band_id="ls_1000_2600", f_low_hz=1.0e9, f_high_hz=2.6e9, max_blocker_dbm=-30.0, n_points=13),
    ]


def direct_rf_shelter_chain() -> Chain:
    """Sub-6 GHz Direct-RF chain with LNA located inside the shelter behind 15 m coax."""
    ant = Antenna(
        id="ant1",
        name="Mast Discone",
        vswr=2.0,
        gain_type="ieee",
        gain_db=2.0,
        t_ant_mode="residential",
    )
    adc = ADC(
        id="adc1",
        name="3 GSPS Direct-RF ADC",
        fs_hz=3.0e9,
        p_fs_dbm=10.0,
        z_in_diff_ohm=100.0,
        nsd_dbfs_hz=-153.0,
        enob=10.5,
        f_adc_bw_hz=4.0e9,
        sfdr_db=76.0,
        dc_power_w=2.8,
    )
    lna1 = GenericLNA(
        "lna1",
        name="LNA-1 (Low-NF)",
        gain_db=22.0,
        nf_db=1.3,
        iip3_dbm=14.0,
        iip2_dbm=42.0,
        p1db_dbm=2.0,
        p_max_cw_dbm=17.0,
        vswr_in=1.35,
        vswr_out=1.25,
        s12_db=-38.0,
        dc_power_w=0.45,
    ).model_copy(update={"gain_tempco_db_per_c": -0.015, "nf_tempco_db_per_c": 0.005})
    lna2 = GenericLNA(
        "lna2",
        name="RF/IF Gain Block",
        gain_db=32.0,
        nf_db=2.2,
        iip3_dbm=24.0,
        iip2_dbm=52.0,
        p1db_dbm=16.0,
        p_max_cw_dbm=24.0,
        vswr_in=1.25,
        vswr_out=1.25,
        s12_db=-38.0,
        dc_power_w=0.85,
    ).model_copy(update={"gain_tempco_db_per_c": -0.012, "nf_tempco_db_per_c": 0.004})

    stages = [
        GenericSurgeArrestor("sa1", name="EMP Arrestor", insertion_loss_db=0.2, vswr=1.15),
        CoaxCable(
            "coax15",
            name="15 m Mast Coax",
            length_m=15.0,
            alpha_skin_db_per_m_sqrt_ghz=0.24,
            alpha_diel_db_per_m_ghz=0.05,
            dc_resistance_ohm_per_m=0.025,
        ),
        GenericBiasTee("bt1", name="Bias-Tee", insertion_loss_db=0.45, vswr=1.22, f_low_cutoff_hz=10e6),
        ButterworthFilter(
            "bpf1",
            name="Sub-6 Preselector",
            f_low_hz=50e6,
            f_high_hz=2.8e9,
            order=5,
            insertion_loss_db=1.5,
            vswr=1.3,
        ),
        GenericLimiter("lim1", name="PIN Limiter", insertion_loss_db=0.5, vswr=1.2, clamping_threshold_dbm=10.0),
        lna1,
        GenericDSA("dsa1", name="AGC DSA", attenuation_db=4.0, min_loss_db=0.8, step_db=0.5, vswr=1.2, iip3_dbm=52.0),
        lna2,
        GenericBalun("bal1", name="1:2 ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
    ]
    return Chain(
        name="Direct-RF Shelter LNA",
        stages=stages,
        antenna=ant,
        adc=adc,
        rbw_hz=1e3,
        rtbw_hz=20e6,
        snr_min_db=10.0,
    )


def direct_rf_masthead_chain() -> Chain:
    """ID-aligned structural variant moving limiter + LNA-1 to the mast-head before coax."""
    shelter = direct_rf_shelter_chain()
    by_id = {st.id: st for st in shelter.stages}
    masthead_order = ["sa1", "lim1", "lna1", "coax15", "bt1", "bpf1", "dsa1", "lna2", "bal1"]
    return shelter.model_copy(
        update={
            "name": "Direct-RF Mast-Head LNA",
            "stages": [by_id[sid] for sid in masthead_order],
        }
    )


def single_superhet_chain() -> Chain:
    """Sub-6 GHz Single-Superheterodyne chain with high-side tuned LO (150 MHz IF)."""
    ant = Antenna(
        id="ant1",
        name="Mast Discone",
        vswr=2.0,
        gain_type="ieee",
        gain_db=2.0,
        t_ant_mode="residential",
    )
    adc = ADC(
        id="adc1",
        name="500 MSPS IF ADC",
        fs_hz=500e6,
        p_fs_dbm=10.0,
        z_in_diff_ohm=100.0,
        nsd_dbfs_hz=-156.0,
        enob=11.5,
        f_adc_bw_hz=600e6,
        sfdr_db=80.0,
        dc_power_w=1.8,
    )
    stages = [
        GenericSurgeArrestor("sa1", name="EMP Arrestor", insertion_loss_db=0.2, vswr=1.15),
        GenericLimiter("lim1", name="PIN Limiter", insertion_loss_db=0.5, vswr=1.2, clamping_threshold_dbm=10.0),
        GenericLNA(
            "lna1",
            name="Mast-Head LNA",
            gain_db=18.0,
            nf_db=1.3,
            iip3_dbm=14.0,
            iip2_dbm=42.0,
            p1db_dbm=2.0,
            dc_power_w=0.45,
        ),
        CoaxCable(
            "coax15",
            name="15 m Mast Coax",
            length_m=15.0,
            alpha_skin_db_per_m_sqrt_ghz=0.24,
            dc_resistance_ohm_per_m=0.025,
        ),
        ButterworthFilter(
            "rf_bpf",
            name="RF Preselector",
            f_low_hz=800e6,
            f_high_hz=2.6e9,
            order=5,
            insertion_loss_db=1.6,
        ),
        GenericMixer(
            "mix1",
            name="RF->IF Mixer",
            lo_freq_hz=1.9e9,
            lo_mode="tuned_if",
            if_freq_hz=150e6,
            lo_side="high",
            conversion_gain_db=-7.0,
            nf_db=7.5,
            nf_spec_type="ssb",
            r_irm_db=20.0,
            iip3_dbm=22.0,
            iip2_dbm=55.0,
            p1db_dbm=12.0,
        ),
        ButterworthFilter(
            "if_bpf",
            name="IF Filter",
            f_low_hz=120e6,
            f_high_hz=180e6,
            order=4,
            insertion_loss_db=1.2,
        ),
        GenericDSA("dsa1", name="IF AGC DSA", attenuation_db=2.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
        GenericLNA(
            "if_amp",
            name="IF Driver",
            gain_db=18.0,
            nf_db=2.5,
            iip3_dbm=24.0,
            iip2_dbm=52.0,
            p1db_dbm=14.0,
            dc_power_w=0.6,
        ),
        GenericBalun("bal1", name="1:2 ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
    ]
    return Chain(
        name="Single-Superhet (Tuned 150 MHz IF)",
        stages=stages,
        antenna=ant,
        adc=adc,
        rbw_hz=1e3,
        rtbw_hz=20e6,
        snr_min_db=10.0,
    )


def get_presets() -> dict[str, tuple[Chain, RequirementSpec, np.ndarray]]:
    """Return Phase 1 baseline preset chains paired with RequirementSpec and grid."""
    spec = sub6_comint_spec()
    ls_freqs = np.linspace(1.0e9, 2.5e9, 11)
    vhf_freqs = np.linspace(70e6, 100e6, 7)
    return {
        "Direct-RF Mast-Head LNA (L/S-Band)": (direct_rf_masthead_chain(), spec, ls_freqs),
        "Direct-RF Shelter LNA (L/S-Band)": (direct_rf_shelter_chain(), spec, ls_freqs),
        "Direct-RF Shelter LNA (VHF 70-100 MHz)": (direct_rf_shelter_chain(), spec, vhf_freqs),
        "Single-Superhet (L/S-Band)": (single_superhet_chain(), spec, ls_freqs),
    }
