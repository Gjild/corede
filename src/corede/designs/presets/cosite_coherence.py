"""Domain-specific Co-Site EW & Multi-Channel Coherence presets (Phase 3).

Keeps engine/ 100% generic while anchoring real-world tactical COMINT/DF
(Plastun/Khortytsia/Infovector) and wideband ELINT (Minerva/Gekata)
co-site EW (Choven-2 / Strikha / Pastka) reference profiles under designs/presets/.
"""

from __future__ import annotations

from corede.designs.presets.elint_dual_superhet import elint_dual_superhet_chain
from corede.designs.presets.sub6_baseline import direct_rf_masthead_chain, single_superhet_chain
from corede.engine.models import (
    BlankingState,
    BlockerProfile,
    CalTree,
    ChannelArray,
    CWBlocker,
    GenericCoupler,
    GenericLO,
    GenericLOBuffer,
    GenericMultiplier,
    GenericSplitter,
    LOBranch,
    LOTree,
    ParametricPLL,
    SweptChirpBlocker,
    SwitchedNotchState,
    TwoToneBlockerPair,
    WidebandBarrageBlocker,
)


def tactical_cosite_unmitigated_profile() -> BlockerProfile:
    """Severe modular co-site EW barrage + multi-band CW + swept chirp + TX PA harmonics."""
    return BlockerProfile(
        name="Tactical Multi-Band Co-Site EW (Unmitigated)",
        cosite_coupling_db=-38.0,
        cw_blockers=[
            CWBlocker(
                id="tx_vhf_50w",
                freq_hz=450e6,
                tx_power_dbm=47.0,
                tx_hd2_dbc=-26.0,
                tx_hd3_dbc=-32.0,
            ),
            CWBlocker(
                id="tx_uhf_50w",
                freq_hz=900e6,
                tx_power_dbm=47.0,
                tx_hd2_dbc=-25.0,
                tx_hd3_dbc=-30.0,
            ),
            CWBlocker(
                id="tx_lband_50w",
                freq_hz=1.22e9,
                tx_power_dbm=47.0,
                tx_hd2_dbc=-28.0,
                tx_hd3_dbc=-35.0,
            ),
        ],
        two_tone_pairs=[
            TwoToneBlockerPair(
                id="oob_pair_900_920",
                f1_hz=900e6,
                f2_hz=1.35e9,
                p1_tx_dbm=47.0,
                p2_tx_dbm=47.0,
            ),
        ],
        swept_chirps=[
            SweptChirpBlocker(
                id="cuas_chirp_2400",
                f_start_hz=2.30e9,
                f_stop_hz=2.50e9,
                tx_power_dbm=47.0,
                sweep_rate_hz_s=2.0e12,
                retrace_time_s=5e-6,
            ),
        ],
        barrage_blockers=[
            WidebandBarrageBlocker(
                id="barrage_850_950",
                f_low_hz=850e6,
                f_high_hz=950e6,
                tx_total_power_dbm=48.0,
            ),
        ],
        tx_noise_floor_dbm_hz=-112.0,
        notch_state=SwitchedNotchState(enabled=False),
        blanking_state=BlankingState(enabled=False),
    )


def tactical_cosite_c2_blanked_profile() -> BlockerProfile:
    """C2-synchronized (Pastka-class) blanking + switched front-end notch mitigation."""
    base = tactical_cosite_unmitigated_profile()
    return base.model_copy(
        update={
            "name": "Tactical Co-Site EW (C2 Blanked + Notched)",
            "notch_state": SwitchedNotchState(
                enabled=True,
                notch_freqs_hz=[900e6, 1.22e9],
                notch_bw_hz=25e6,
                notch_depth_db=35.0,
                passband_loss_db=0.8,
            ),
            "blanking_state": BlankingState(
                enabled=True,
                blanking_duty_cycle=0.08,
                blanking_isolation_db=45.0,
                blanking_rate_hz=1e4,
            ),
        }
    )


def get_cosite_profiles() -> dict[str, BlockerProfile]:
    """Return Phase 3 domain co-site EW blocker profiles."""
    return {
        "Tactical Multi-Band Co-Site EW (Unmitigated)": tactical_cosite_unmitigated_profile(),
        "Tactical Co-Site EW (C2 Blanked + Notched)": tactical_cosite_c2_blanked_profile(),
    }


def sub6_df_channel_array() -> ChannelArray:
    """5-channel Sub-6 GHz Coherent Interferometric DF Array (Plastun/Khortytsia + Infovector class)."""
    base_ch = direct_rf_masthead_chain()
    clk_lo = GenericLO(
        "adc_clk_lo",
        name="3 GSPS Reference Clock PLL",
        freq_hz=3.0e9,
        power_dbm=10.0,
        f_loop_hz=120e3,
        fom_dbc_hz=-230.0,
        vco_pn_1mhz_dbc_hz=-132.0,
    )
    adc_upd = base_ch.adc.model_copy(
        update={
            "clock_lo": clk_lo,
            "clock_skew_ps": 3.5,
            "clock_skew_tempco_ps_per_c": 0.03,
            "f_clk_bw_hz": 1.5e9,
        }
    )
    base_ch = base_ch.model_copy(update={"adc": adc_upd})

    clk_tree = LOTree(
        id="clk_tree_5ch",
        name="5-Way ADC Clock Distribution",
        lo_id="adc_clk",
        source=clk_lo,
        splitter=GenericSplitter("clk_split_5", n_ways=5, excess_loss_db=1.0, port_isolation_db=24.0),
        branches=[
            LOBranch(
                channel_id=f"ch{i+1}",
                stages=[GenericLOBuffer(f"clk_buf_{i+1}", gain_db=10.0, p_sat_dbm=16.0)],
                path_delay_s=0.15e-9 + i * 2.0e-12,
            )
            for i in range(5)
        ],
    )
    cal_tree = CalTree(
        id="cal_df_5ch",
        name="5-Ch Internal Cal Injection",
        coupler=GenericCoupler("cal_cpl", coupling_db=20.0, directivity_db=20.0, thru_loss_db=0.4),
        antenna_isolated_during_cal=True,
        cal_term_vswr=1.15,
        antenna_iso_switch_db=45.0,
        switch_repeatability_deg=0.25,
        cal_cable_skew_ps=2.5,
        cal_snr_db=42.0,
        antenna_manifold_error_deg=1.4,
        antenna_to_coupler_cable_m=0.6,
        antenna_to_coupler_tempco_ppm_per_c=30.0,
        platform_heading_error_deg=0.2,
    )
    return ChannelArray(
        id="df_array_5ch",
        name="5-Ch Tactical COMINT/DF Array (Sub-6 GHz)",
        base_chain=base_ch,
        n_antennas=5,
        n_channels=5,
        baseline_m=0.45,
        array_geometry="uca",
        agc_mode="ganged",
        rf_switch_matrix_iso_db=72.0,
        channel_amplitude_disparity_db=3.0,
        per_channel_rf_delay_s=[0.0, 20e-12, -15e-12, 10e-12, -10e-12],
        per_channel_clock_skew_ps=[0.0, 2.5, 1.0, 3.5, 1.8],
        clock_skew_tempco_ps_per_c=0.03,
        adc_clk_tree=clk_tree,
        cal_tree=cal_tree,
        dwell_time_s=2e-3,
        tdoa_clock_sync_ns=60.0,
        tdoa_signal_bw_hz=20e6,
    )


def elint_dual_superhet_array() -> ChannelArray:
    """2-channel 2-18 GHz Dual-Superhet ELINT Array with Ping-Pong LO1 & ParametricPLL."""
    base_ch = elint_dual_superhet_chain()
    lo1 = GenericLO(
        "lo1_synth",
        name="12 GHz Ping-Pong LO1 Synth",
        freq_hz=12.0e9,
        power_dbm=14.0,
        f_loop_hz=450e3,
        fom_dbc_hz=-229.0,
        vco_pn_1mhz_dbc_hz=-126.0,
        ping_pong_lo=True,
    )
    lo2 = GenericLO(
        "lo2_synth",
        name="5.65 GHz LO2 Synth",
        freq_hz=5.65e9,
        power_dbm=13.0,
        f_loop_hz=250e3,
        fom_dbc_hz=-228.0,
        vco_pn_1mhz_dbc_hz=-128.0,
    )
    # Attach LO sources to Mixer 1 and Mixer 2
    new_stages = []
    for st in base_ch.stages:
        if st.id == "mix1":
            new_stages.append(st.model_copy(update={"lo_source": lo1}))
        elif st.id == "mix2":
            new_stages.append(st.model_copy(update={"lo_source": lo2}))
        else:
            new_stages.append(st)
    base_ch = base_ch.model_copy(update={"stages": new_stages})

    lo1_tree = LOTree(
        id="lo1_tree_2ch",
        name="LO1 2-Way x2 Distribution",
        lo_id="lo1",
        source=lo1,
        splitter=GenericSplitter("lo1_split", n_ways=2, excess_loss_db=0.8, port_isolation_db=22.0),
        branches=[
            LOBranch(
                channel_id="ch1",
                stages=[
                    GenericLOBuffer("lo1_buf1", gain_db=13.0, p_sat_dbm=19.0),
                    GenericMultiplier("lo1_mult1", factor=2, conversion_loss_db=9.0),
                    GenericLOBuffer("lo1_pa1", gain_db=11.0, p_sat_dbm=17.0),
                ],
                path_delay_s=0.30e-9,
            ),
            LOBranch(
                channel_id="ch2",
                stages=[
                    GenericLOBuffer("lo1_buf2", gain_db=13.0, p_sat_dbm=19.0),
                    GenericMultiplier("lo1_mult2", factor=2, conversion_loss_db=9.0),
                    GenericLOBuffer("lo1_pa2", gain_db=11.0, p_sat_dbm=17.0),
                ],
                path_delay_s=0.31e-9,
            ),
        ],
        mixer_lo_drive_nom_dbm=13.0,
    )
    lo2_tree = LOTree(
        id="lo2_tree_2ch",
        name="LO2 2-Way Distribution",
        lo_id="lo2",
        source=lo2,
        splitter=GenericSplitter("lo2_split", n_ways=2, excess_loss_db=0.6, port_isolation_db=24.0),
        branches=[
            LOBranch(
                channel_id="ch1",
                stages=[GenericLOBuffer("lo2_buf1", gain_db=6.0, p_sat_dbm=17.0)],
                path_delay_s=0.20e-9,
            ),
            LOBranch(
                channel_id="ch2",
                stages=[GenericLOBuffer("lo2_buf2", gain_db=6.0, p_sat_dbm=17.0)],
                path_delay_s=0.205e-9,
            ),
        ],
        mixer_lo_drive_nom_dbm=13.0,
    )
    cal_tree = CalTree(
        id="cal_elint_2ch",
        name="2-Ch Microwave Cal Injection",
        coupler=GenericCoupler("cal_cpl_mw", coupling_db=20.0, directivity_db=18.0, thru_loss_db=0.5),
        antenna_isolated_during_cal=True,
        switch_repeatability_deg=0.4,
        cal_cable_skew_ps=1.5,
        cal_snr_db=40.0,
        antenna_manifold_error_deg=2.0,
        platform_heading_error_deg=0.2,
    )
    return ChannelArray(
        id="elint_array_2ch",
        name="2-Ch 2-18 GHz Dual-Superhet ELINT Array",
        base_chain=base_ch,
        n_antennas=2,
        n_channels=2,
        baseline_m=0.35,
        array_geometry="ula",
        agc_mode="ganged",
        rf_switch_matrix_iso_db=70.0,
        channel_amplitude_disparity_db=2.0,
        per_channel_rf_delay_s=[0.0, 15e-12],
        per_channel_if1_delay_s=[0.0, -5e-12],
        per_channel_if2_delay_s=[0.0, 2e-12],
        lo1_tree=lo1_tree,
        lo2_tree=lo2_tree,
        cal_tree=cal_tree,
        dwell_time_s=50e-6,
        tdoa_clock_sync_ns=60.0,
        tdoa_signal_bw_hz=400e6,
    )


def single_superhet_with_lo_chain() -> object:
    """Sub-6 GHz Single-Superhet chain wired with a ParametricPLL LO for co-site trades."""
    ch = single_superhet_chain()
    lo1 = GenericLO(
        "lo1_sub6",
        name="3.1 GHz LO1 Synth",
        freq_hz=3.1e9,
        power_dbm=13.0,
        f_loop_hz=150e3,
        fom_dbc_hz=-228.0,
        vco_pn_1mhz_dbc_hz=-128.0,
    )
    new_stages = [
        st.model_copy(update={"lo_source": lo1, "lo_mode": "fixed_lo", "lo_freq_hz": 3.1e9}) if st.id == "mix1" else st
        for st in ch.stages
    ]
    return ch.model_copy(update={"stages": new_stages})
