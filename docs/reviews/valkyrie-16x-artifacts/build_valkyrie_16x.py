"""Build the Valkyrie-16X high-stress coherent receiver designs and save .corede.json files."""

from __future__ import annotations

import csv
from pathlib import Path

from corede.engine import (
    ADC,
    AGCState,
    Antenna,
    AuditSettings,
    Balun,
    CalTree,
    Chain,
    CoherenceSetup,
    ConservatismConfig,
    Coupler,
    DSA,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    Fidelity,
    Filter,
    FilterBranch,
    LNA,
    LO,
    LOBuffer,
    LOBranch,
    LOTree,
    Limiter,
    Mixer,
    Multiplier,
    ParametricPLL,
    ParameterProvenance,
    RequirementSpec,
    Splitter,
    SupplyRail,
    SurgeArrestor,
    SwitchedBank,
    TransmissionLine,
    evaluate_design,
    fork_design,
    save_design_document,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent

S2P_LNA = REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p"
CSV_LNA_NF = REPO_ROOT / "src/corede/parts/evb/lna_wb_2_18g_nf.csv"
S2P_IF1_BPF = REPO_ROOT / "src/corede/parts/cots/bpf_if1_6g.s2p"
S2P_IF2_AMP = REPO_ROOT / "src/corede/parts/cots/lna_if_driver.s2p"
S1P_ADC_LOAD = REPO_ROOT / "tests/fixtures/adc_load_rc.s1p"


def _load_nf_csv(path: Path) -> list[tuple[float, float]]:
    rows: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((float(r["freq_ghz"]) * 1e9, float(r["nf_db"])))
    return rows


def _make_8ch_lo_tree(
    tree_id: str,
    lo_id: str,
    freq_hz: float,
    *,
    f_loop_hz: float = 400e3,
    ping_pong: bool = True,
    with_mult: bool = False,
) -> LOTree:
    src = LO(
        id=f"{tree_id}_src",
        name=f"{lo_id.upper()} Synthesizer",
        freq_hz=freq_hz / 2.0 if with_mult else freq_hz,
        power_dbm=14.0,
        ping_pong_lo=ping_pong,
        parametric_pll=ParametricPLL(
            f_loop_hz=f_loop_hz,
            fom_dbc_hz=-229.0,
            f_pfd_hz=100e6,
            ref_floor_dbc_hz=-156.0,
            vco_pn_1mhz_dbc_hz=-128.0,
            vco_flicker_corner_hz=100e3,
            broadband_floor_dbc_hz=-162.0,
        ),
        dc_power_w=0.8,
    )
    common = (
        [
            Multiplier(
                id=f"{tree_id}_x2",
                name="Common x2 Multiplier",
                factor=2,
                conversion_loss_db=9.0,
                dc_power_w=0.2,
            ),
            LOBuffer(
                id=f"{tree_id}_prebuf",
                name="Common LO Pre-Buffer",
                gain_db=12.0,
                p_sat_dbm=20.0,
                reverse_isolation_db=35.0,
                dc_power_w=0.3,
            ),
        ]
        if with_mult
        else []
    )
    splitter = Splitter(
        id=f"{tree_id}_split8",
        name="8-Way Wilkinson Splitter",
        n_ways=8,
        excess_loss_db=1.2,
        port_isolation_db=22.0,
        phase_imbalance_deg=1.0,
        amp_imbalance_db=0.2,
    )
    branches = [
        LOBranch(
            channel_id=f"ch{i+1}",
            stages=[
                LOBuffer(
                    id=f"{tree_id}_buf_{i+1}",
                    name=f"LO Buffer Ch{i+1}",
                    gain_db=12.0,
                    p_sat_dbm=18.0,
                    reverse_isolation_db=35.0,
                    dc_power_w=0.25,
                )
            ],
            path_delay_s=0.25e-9 + i * 1.5e-12,
        )
        for i in range(8)
    ]
    return LOTree(
        id=tree_id,
        name=f"{lo_id.upper()} 8-Ch Distribution Tree",
        lo_id=lo_id,  # type: ignore[arg-type]
        source=src,
        common_stages=common,
        splitter=splitter,
        branches=branches,
        mixer_lo_drive_nom_dbm=13.0,
        lo_underdrive_margin_db=-2.0,
    )


def _make_cal_tree(tree_id: str, *, isolated: bool = True) -> CalTree:
    return CalTree(
        id=tree_id,
        name="8-Ch Internal Cal Injection",
        coupler=Coupler(
            id=f"{tree_id}_cpl",
            name="20 dB Cal Coupler",
            coupling_db=20.0,
            thru_loss_db=0.4,
            directivity_db=20.0,
            vswr=1.2,
        ),
        antenna_isolated_during_cal=isolated,
        cal_term_vswr=1.15,
        antenna_iso_switch_db=45.0,
        switch_repeatability_deg=0.15,
        cal_cable_skew_ps=1.5,
        cal_snr_db=42.0,
        residual_amp_db=0.1,
        antenna_manifold_error_deg=1.0,
        antenna_to_coupler_cable_m=0.5,
        antenna_to_coupler_tempco_ppm_per_c=25.0,
        platform_heading_error_deg=0.2,
    )


def _make_lb_presel_bank() -> SwitchedBank:
    return SwitchedBank(
        id="lb_presel",
        name="LB 4-Band Sub-Octave Preselector",
        fidelity=Fidelity.DATASHEET,
        switch_loss_db=0.7,
        switch_vswr=1.25,
        switch_isolation_db=55.0,
        off_path_leakage_floor_db=-65.0,
        c_junc_f=50e-15,
        branches=[
            FilterBranch(
                branch_id="b1_30_120",
                f_low_hz=30e6,
                f_high_hz=120e6,
                stages=[
                    Filter(
                        id="lb_bpf1",
                        name="30-120 MHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=28e6,
                        f_high_hz=130e6,
                        insertion_loss_db=1.2,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
            FilterBranch(
                branch_id="b2_120_450",
                f_low_hz=120e6,
                f_high_hz=450e6,
                stages=[
                    Filter(
                        id="lb_bpf2",
                        name="120-450 MHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=115e6,
                        f_high_hz=470e6,
                        insertion_loss_db=1.3,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
            FilterBranch(
                branch_id="b3_450_1100",
                f_low_hz=450e6,
                f_high_hz=1100e6,
                stages=[
                    Filter(
                        id="lb_bpf3",
                        name="450-1100 MHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=430e6,
                        f_high_hz=1150e6,
                        insertion_loss_db=1.4,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
            FilterBranch(
                branch_id="b4_1100_2500",
                f_low_hz=1100e6,
                f_high_hz=2500e6,
                stages=[
                    Filter(
                        id="lb_bpf4",
                        name="1.1-2.5 GHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=1050e6,
                        f_high_hz=2600e6,
                        insertion_loss_db=1.6,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
        ],
    )


def _make_hb_presel_bank() -> SwitchedBank:
    return SwitchedBank(
        id="hb_presel",
        name="HB 4-Band Sub-Octave Preselector",
        fidelity=Fidelity.DATASHEET,
        switch_loss_db=1.1,
        switch_vswr=1.35,
        switch_isolation_db=52.0,
        off_path_leakage_floor_db=-65.0,
        c_junc_f=30e-15,
        branches=[
            FilterBranch(
                branch_id="hb_2_4",
                f_low_hz=2.0e9,
                f_high_hz=4.0e9,
                stages=[
                    Filter(
                        id="hb_bpf1",
                        name="2-4 GHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=1.9e9,
                        f_high_hz=4.15e9,
                        insertion_loss_db=1.6,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
            FilterBranch(
                branch_id="hb_4_8",
                f_low_hz=4.0e9,
                f_high_hz=8.0e9,
                stages=[
                    Filter(
                        id="hb_bpf2",
                        name="4-8 GHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=3.85e9,
                        f_high_hz=8.2e9,
                        insertion_loss_db=1.8,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
            FilterBranch(
                branch_id="hb_8_12",
                f_low_hz=8.0e9,
                f_high_hz=12.0e9,
                stages=[
                    Filter(
                        id="hb_bpf3",
                        name="8-12 GHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=7.8e9,
                        f_high_hz=12.3e9,
                        insertion_loss_db=2.0,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
            FilterBranch(
                branch_id="hb_12_18",
                f_low_hz=12.0e9,
                f_high_hz=18.0e9,
                stages=[
                    Filter(
                        id="hb_bpf4",
                        name="12-18 GHz BPF",
                        filter_response="bandpass",
                        topology="chebyshev",
                        order=5,
                        f_low_hz=11.7e9,
                        f_high_hz=18.4e9,
                        insertion_loss_db=2.3,
                        stopband_floor_db=-65.0,
                        fc_tolerance_frac=0.004,
                    )
                ],
            ),
        ],
    )


def _lb_coherence() -> CoherenceSetup:
    return CoherenceSetup(
        n_antennas=16,
        n_channels=8,
        baseline_m=0.45,
        array_geometry="uca",
        agc_mode="ganged",
        rf_switch_matrix_iso_db=72.0,
        channel_amplitude_disparity_db=0.5,
        per_channel_rf_delay_s=[0.0, 4e-12, -3e-12, 6e-12, -5e-12, 8e-12, -4e-12, 12e-12],
        per_channel_clock_skew_ps=[0.0, 0.5, 1.0, 0.8, 1.2, 1.5, 1.8, 2.0],
        clock_skew_tempco_ps_per_c=0.025,
        adc_clk_tree=_make_8ch_lo_tree("lb_adc_clk", "adc_clk", 6.4e9, f_loop_hz=150e3, ping_pong=False),
        cal_tree=_make_cal_tree("lb_cal", isolated=True),
        dwell_time_s=1e-3,
        mux_switch_time_s=10e-6,
        target_doppler_hz=1500.0,
        tdoa_clock_sync_ns=15.0,
        tdoa_signal_bw_hz=500e6,
        signal_power_dbm=-100.0,
        blocker_power_dbm=-10.0,
    )


def _hb_coherence(*, dual: bool = True) -> CoherenceSetup:
    return CoherenceSetup(
        n_antennas=8,
        n_channels=8,
        baseline_m=0.35,
        array_geometry="uca",
        agc_mode="ganged",
        rf_switch_matrix_iso_db=72.0,
        channel_amplitude_disparity_db=0.5,
        per_channel_rf_delay_s=[0.0, 3e-12, -4e-12, 5e-12, -3e-12, 7e-12, -5e-12, 12e-12],
        per_channel_clock_skew_ps=[0.0, 0.4, 0.9, 1.1, 1.3, 1.6, 1.8, 2.0],
        clock_skew_tempco_ps_per_c=0.025,
        lo1_tree=_make_8ch_lo_tree("hb_lo1", "lo1", 16.0e9, f_loop_hz=400e3, ping_pong=True, with_mult=True),
        lo2_tree=_make_8ch_lo_tree("hb_lo2", "lo2", 5.0e9, f_loop_hz=250e3, ping_pong=False) if dual else None,
        adc_clk_tree=_make_8ch_lo_tree("hb_adc_clk", "adc_clk", 3.2e9 if dual else 6.0e9, f_loop_hz=150e3, ping_pong=False),
        cal_tree=_make_cal_tree("hb_cal", isolated=True),
        dwell_time_s=1e-3,
        tdoa_clock_sync_ns=15.0,
        tdoa_signal_bw_hz=1.0e9,
        signal_power_dbm=-100.0,
        blocker_power_dbm=-10.0,
    )


def build_lb_direct_rf() -> DesignDocument:
    chain = Chain(
        name="Valkyrie-LB-DirectRF",
        antenna=Antenna(id="ant1", name="LB 16-Elem UCA", vswr=2.0, gain_db=2.0, t_ant_mode="residential"),
        stages=[
            SurgeArrestor(id="surge1", name="Coax Surge Arrestor", insertion_loss_db=0.2, vswr=1.15),
            Limiter(
                id="lim1",
                name="PIN Limiter",
                fidelity=Fidelity.DATASHEET,
                insertion_loss_db=0.5,
                vswr=1.2,
                clamping_threshold_dbm=12.0,
                flat_leakage_dbm=15.0,
                p_max_cw_dbm=40.0,
                iip3_dbm=42.0,
                p1db_dbm=20.0,
            ),
            LNA(
                id="lna1",
                name="Mast-Head LNA (30M-2.5G)",
                fidelity=Fidelity.DATASHEET,
                gain_db=18.0,
                nf_db=1.3,
                iip3_dbm=20.0,
                iip2_dbm=48.0,
                p1db_dbm=8.0,
                p_max_cw_dbm=20.0,
                vswr_in=1.4,
                vswr_out=1.3,
                bypass_loss_db=1.5,
                gain_tempco_db_per_c=-0.015,
                nf_tempco_db_per_c=0.004,
                gain_tol_db=0.4,
                nf_tol_db=0.2,
                iip3_tol_db=1.0,
                dc_power_w=0.66,
                power_rails=[SupplyRail(rail_name="VDD_5V", voltage_v=5.0, current_ma=132.0, regulator_efficiency=0.90)],
            ),
            TransmissionLine(
                id="coax1",
                name="5 m Mast-to-Shelter Coax",
                fidelity=Fidelity.DATASHEET,
                length_m=5.0,
                velocity_factor=0.82,
                alpha_skin_db_per_m_sqrt_ghz=0.22,
                alpha_diel_db_per_m_ghz=0.06,
                phase_tempco_ppm_per_c=25.0,
            ),
            _make_lb_presel_bank(),
            DSA(
                id="dsa1",
                name="AGC DSA1",
                fidelity=Fidelity.DATASHEET,
                attenuation_db=6.0,
                min_loss_db=1.2,
                max_attenuation_db=31.5,
                vswr=1.2,
                iip3_dbm=45.0,
                p1db_dbm=27.0,
                p_max_cw_dbm=27.0,
            ),
            LNA(
                id="lna2",
                name="ADC Driver Amp",
                fidelity=Fidelity.DATASHEET,
                gain_db=16.0,
                nf_db=2.5,
                iip3_dbm=26.0,
                iip2_dbm=52.0,
                p1db_dbm=14.0,
                p_max_cw_dbm=24.0,
                vswr_in=1.3,
                vswr_out=1.3,
                gain_tempco_db_per_c=-0.012,
                nf_tempco_db_per_c=0.003,
                gain_tol_db=0.35,
                nf_tol_db=0.25,
                iip3_tol_db=1.0,
                dc_power_w=0.85,
                power_rails=[SupplyRail(rail_name="VDD_5V", voltage_v=5.0, current_ma=170.0, regulator_efficiency=0.88)],
            ),
            Balun(
                id="bal1",
                name="1:2 Wideband Balun",
                fidelity=Fidelity.DATASHEET,
                impedance_ratio_nz=2.0,
                insertion_loss_db=1.0,
                vswr=1.25,
                amp_imbalance_db=0.25,
                phase_imbalance_deg=2.5,
            ),
        ],
        adc=ADC(
            id="adc1",
            name="6.4 GSPS Direct-RF ADC (RC Load)",
            fidelity=Fidelity.SPARAM,
            fs_hz=6.4e9,
            p_fs_dbm=11.0,
            z_in_diff_ohm=100.0,
            nsd_dbfs_hz=-155.0,
            enob=10.5,
            f_adc_bw_hz=4.0e9,
            sfdr_db=76.0,
            s1p_path=S1P_ADC_LOAD,
            n_interleave=4,
            offset_spur_dbfs=-78.0,
            gain_mismatch_db=0.05,
            timing_skew_rms_s=150e-15,
            clock_skew_ps=2.0,
            clock_skew_tempco_ps_per_c=0.025,
            dc_power_w=2.4,
            power_rails=[
                SupplyRail(rail_name="AVDD_1V8", voltage_v=1.8, current_ma=900.0, regulator_efficiency=0.85),
                SupplyRail(rail_name="DVDD_1V2", voltage_v=1.2, current_ma=650.0, regulator_efficiency=0.85),
            ],
        ),
        rbw_hz=2e3,
        rtbw_hz=500e6,
        snr_min_db=10.0,
    )
    spec = RequirementSpec(
        name="Valkyrie-LB (30M-2.5G)",
        f_min_hz=30e6,
        f_max_hz=2.5e9,
        rtbw_hz=500e6,
        rbw_hz=2e3,
        ref_snr_db=10.0,
        target_mds_dbm=-122.0,
        sfdr3_db=78.0,
        image_rejection_db=70.0,
        max_lpi_dbm=-90.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
    )
    return DesignDocument(
        name="Valkyrie-LB-DirectRF",
        chain=chain,
        coherence=_lb_coherence(),
        requirements=DesignRequirements(
            spec=spec,
            enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
            target_temp_scopes_c={
                "MDS": (-40.0, 85.0),
                "SFDR3": (-40.0, 85.0),
                "RF_DELAY_PHASE": (-40.0, 85.0),
                "ADC_CLIPPING_HEADROOM": (-40.0, 85.0),
            },
            max_rf_delay_phase_deg=2.5,
            rf_delay_rtbw_hz=500e6,
            min_adc_headroom_db=6.0,
        ),
        scenario=EvaluationScenario(
            grid_mode="adaptive",
            f_min_hz=30e6,
            f_max_hz=2.5e9,
            n_points=61,
            rbw_hz=2e3,
            rtbw_hz=500e6,
            snr_min_db=10.0,
            temp_c=25.0,
            temp_corners_c=(-40.0, 25.0, 85.0),
            max_blocker_dbm=-10.0,
            conservatism=ConservatismConfig.pdr_rss(),
            linearity_mode="incoherent",
            blocker_eval_mode="same_state",
        ),
        agc_states=[
            AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
            AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
            AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
        ],
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
        audit_settings=AuditSettings(
            cosite_profile_name="Tactical Multi-Band Co-Site EW (Unmitigated)",
            cosite_coupling_db=-38.0,
            pll_f_loop_khz=150.0,
            mc_trials=1000,
        ),
    )


def build_lb_tuned_if_superhet() -> DesignDocument:
    lb_drf = build_lb_direct_rf()
    lo1 = _make_8ch_lo_tree("lb_lo1", "lo1", 5.0e9, f_loop_hz=350e3, ping_pong=True).source
    lo2 = LO(id="lb_lo2_src", name="4.8 GHz LO2", freq_hz=4.8e9, power_dbm=13.0)
    stages = list(lb_drf.chain.stages[:-2]) + [
        Mixer(
            id="mix1",
            name="Up-Converter Mixer1 (IF1=3.8G)",
            fidelity=Fidelity.DATASHEET,
            conversion_gain_db=-7.0,
            nf_db=7.5,
            lo_side="high",
            mixing_mode="diff",
            lo_mode="tuned_if",
            if_freq_hz=3.8e9,
            lo_freq_hz=5.0e9,
            iip3_dbm=25.0,
            p1db_dbm=15.0,
            lo_source=lo1,
        ),
        Filter(
            id="if1_bpf",
            name="3.8 GHz IF1 BPF",
            fidelity=Fidelity.DATASHEET,
            filter_response="bandpass",
            topology="chebyshev",
            order=5,
            f_low_hz=3.5e9,
            f_high_hz=4.1e9,
            insertion_loss_db=1.8,
            stopband_floor_db=-70.0,
        ),
        LNA(
            id="if1_amp",
            name="IF1 Gain Block",
            fidelity=Fidelity.DATASHEET,
            gain_db=15.0,
            nf_db=2.2,
            iip3_dbm=26.0,
            p1db_dbm=15.0,
            dc_power_w=0.6,
        ),
        Mixer(
            id="mix2",
            name="Down-Converter Mixer2 (IF2=1.0G)",
            fidelity=Fidelity.DATASHEET,
            conversion_gain_db=-7.0,
            nf_db=7.5,
            lo_side="high",
            mixing_mode="diff",
            lo_mode="fixed_lo",
            lo_freq_hz=4.8e9,
            iip3_dbm=24.0,
            p1db_dbm=14.0,
            lo_source=lo2,
        ),
        Filter(
            id="if2_bpf",
            name="1.0 GHz IF2 BPF",
            fidelity=Fidelity.DATASHEET,
            filter_response="bandpass",
            topology="chebyshev",
            order=5,
            f_low_hz=0.72e9,
            f_high_hz=1.28e9,
            insertion_loss_db=1.5,
            stopband_floor_db=-70.0,
        ),
        LNA(
            id="if2_amp",
            name="IF2 ADC Driver",
            fidelity=Fidelity.DATASHEET,
            gain_db=14.0,
            nf_db=2.4,
            iip3_dbm=27.0,
            p1db_dbm=16.0,
            dc_power_w=0.7,
        ),
        Balun(id="bal1", name="1:2 IF2 Balun", fidelity=Fidelity.DATASHEET, impedance_ratio_nz=2.0, insertion_loss_db=0.9),
    ]
    chain = lb_drf.chain.model_copy(
        update={
            "name": "Valkyrie-LB-TunedIF-Superhet",
            "stages": stages,
            "adc": lb_drf.chain.adc.model_copy(update={"id": "adc1", "name": "3.2 GSPS IF2 ADC", "fs_hz": 3.2e9, "f_adc_bw_hz": 2.5e9}),
        }
    )
    coh = lb_drf.coherence.model_copy(
        update={
            "lo1_tree": _make_8ch_lo_tree("lb_lo1", "lo1", 5.0e9, f_loop_hz=350e3, ping_pong=True),
            "lo2_tree": _make_8ch_lo_tree("lb_lo2", "lo2", 4.8e9, f_loop_hz=250e3, ping_pong=False),
            "adc_clk_tree": _make_8ch_lo_tree("lb_adc_clk", "adc_clk", 3.2e9, f_loop_hz=150e3, ping_pong=False),
        }
    )
    return lb_drf.model_copy(update={"name": "Valkyrie-LB-TunedIF-Superhet", "chain": chain, "coherence": coh})


def build_hb_single_superhet() -> DesignDocument:
    lo1 = _make_8ch_lo_tree("hb_lo1", "lo1", 12.0e9, f_loop_hz=400e3, ping_pong=True, with_mult=True).source
    chain = Chain(
        name="Valkyrie-HB-SingleSuperhet-TunedIF",
        antenna=Antenna(id="ant1", name="HB 8-Elem UCA", vswr=2.0, gain_db=3.0, t_ant_mode="ieee_290k"),
        stages=[
            Limiter(
                id="lim1",
                name="Ku-Band PIN Limiter",
                fidelity=Fidelity.DATASHEET,
                insertion_loss_db=0.8,
                vswr=1.3,
                clamping_threshold_dbm=12.0,
                flat_leakage_dbm=15.0,
                p_max_cw_dbm=40.0,
                iip3_dbm=40.0,
                p1db_dbm=18.0,
            ),
            LNA(
                id="lna1",
                name="2-18 GHz Front-End LNA",
                fidelity=Fidelity.DATASHEET,
                gain_db=17.0,
                nf_db=1.4,
                iip3_dbm=15.0,
                iip2_dbm=45.0,
                p1db_dbm=4.0,
                p_max_cw_dbm=18.0,
                vswr_in=1.5,
                vswr_out=1.35,
                bypass_loss_db=2.0,
                gain_tempco_db_per_c=-0.015,
                nf_tempco_db_per_c=0.004,
                gain_tol_db=0.4,
                nf_tol_db=0.25,
                iip3_tol_db=1.0,
                dc_power_w=0.55,
                power_rails=[SupplyRail(rail_name="VDD_3V3", voltage_v=3.3, current_ma=167.0, regulator_efficiency=0.9)],
            ),
            _make_hb_presel_bank(),
            DSA(
                id="dsa1",
                name="RF AGC DSA1",
                fidelity=Fidelity.DATASHEET,
                attenuation_db=0.0,
                min_loss_db=1.5,
                max_attenuation_db=31.5,
                vswr=1.25,
                iip3_dbm=45.0,
                p1db_dbm=27.0,
                p_max_cw_dbm=27.0,
            ),
            Mixer(
                id="mix1",
                name="Swept-LO Mixer1 (IF=2.2G)",
                fidelity=Fidelity.DATASHEET,
                conversion_gain_db=-7.5,
                nf_db=8.0,
                lo_side="high",
                mixing_mode="diff",
                lo_mode="tuned_if",
                if_freq_hz=2.2e9,
                lo_freq_hz=12.0e9,
                iip3_dbm=23.0,
                p1db_dbm=13.0,
                lo_source=lo1,
            ),
            Filter(
                id="if_bpf",
                name="2.2 GHz IF BPF (1 GHz BW)",
                fidelity=Fidelity.DATASHEET,
                filter_response="bandpass",
                topology="chebyshev",
                order=5,
                f_low_hz=1.65e9,
                f_high_hz=2.75e9,
                insertion_loss_db=1.8,
                stopband_floor_db=-70.0,
            ),
            LNA(
                id="if_amp",
                name="IF Driver Amp",
                fidelity=Fidelity.DATASHEET,
                gain_db=16.0,
                nf_db=2.4,
                iip3_dbm=26.0,
                p1db_dbm=15.0,
                dc_power_w=0.8,
                power_rails=[SupplyRail(rail_name="VDD_5V", voltage_v=5.0, current_ma=160.0, regulator_efficiency=0.88)],
            ),
            Balun(id="bal1", name="1:2 IF Balun", fidelity=Fidelity.DATASHEET, impedance_ratio_nz=2.0, insertion_loss_db=1.0),
        ],
        adc=ADC(
            id="adc1",
            name="6.0 GSPS IF ADC (RC Load)",
            fidelity=Fidelity.SPARAM,
            fs_hz=6.0e9,
            p_fs_dbm=11.0,
            z_in_diff_ohm=100.0,
            nsd_dbfs_hz=-155.0,
            enob=10.5,
            f_adc_bw_hz=4.0e9,
            sfdr_db=76.0,
            s1p_path=S1P_ADC_LOAD,
            n_interleave=4,
            clock_skew_ps=2.0,
            clock_skew_tempco_ps_per_c=0.025,
            dc_power_w=2.4,
            power_rails=[SupplyRail(rail_name="AVDD_1V8", voltage_v=1.8, current_ma=1333.0, regulator_efficiency=0.85)],
        ),
        rbw_hz=2e3,
        rtbw_hz=1.0e9,
        snr_min_db=10.0,
    )
    spec = RequirementSpec(
        name="Valkyrie-HB (2-18 GHz, 1 GHz RTBW)",
        f_min_hz=2.0e9,
        f_max_hz=18.0e9,
        rtbw_hz=1.0e9,
        rbw_hz=2e3,
        ref_snr_db=10.0,
        target_mds_dbm=-124.0,
        sfdr3_db=78.0,
        image_rejection_db=70.0,
        max_lpi_dbm=-90.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        pulse_width_s=50e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
        target_elint_mds_dbm=-82.0,
    )
    return DesignDocument(
        name="Valkyrie-HB-SingleSuperhet-TunedIF",
        chain=chain,
        coherence=_hb_coherence(dual=False),
        requirements=DesignRequirements(
            spec=spec,
            enabled_targets=["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
            target_temp_scopes_c={
                "MDS": (-40.0, 85.0),
                "ELINT_MDS": (-40.0, 85.0),
                "SFDR3": (-40.0, 85.0),
                "RF_DELAY_PHASE": (-40.0, 85.0),
                "ADC_CLIPPING_HEADROOM": (-40.0, 85.0),
            },
            max_rf_delay_phase_deg=2.5,
            rf_delay_rtbw_hz=1.0e9,
            min_adc_headroom_db=6.0,
        ),
        scenario=EvaluationScenario(
            grid_mode="adaptive",
            f_min_hz=2.0e9,
            f_max_hz=18.0e9,
            n_points=61,
            rbw_hz=2e3,
            rtbw_hz=1.0e9,
            snr_min_db=10.0,
            temp_c=25.0,
            temp_corners_c=(-40.0, 25.0, 85.0),
            max_blocker_dbm=-10.0,
            conservatism=ConservatismConfig.pdr_rss(),
            linearity_mode="incoherent",
            blocker_eval_mode="same_state",
        ),
        agc_states=[
            AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
            AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
            AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
        ],
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
        audit_settings=AuditSettings(
            cosite_profile_name="Tactical Multi-Band Co-Site EW (Unmitigated)",
            cosite_coupling_db=-38.0,
            pll_f_loop_khz=400.0,
            ping_pong_lo=True,
            mc_trials=1000,
        ),
    )


def build_hb_dual_superhet() -> DesignDocument:
    single = build_hb_single_superhet()
    lo1 = _make_8ch_lo_tree("hb_lo1", "lo1", 16.0e9, f_loop_hz=400e3, ping_pong=True, with_mult=True).source
    lo2 = _make_8ch_lo_tree("hb_lo2", "lo2", 5.0e9, f_loop_hz=250e3, ping_pong=False).source
    base_stages = list(single.chain.stages[:4])
    dual_stages = base_stages + [
        Mixer(
            id="mix1",
            name="Swept-LO Mixer1 (IF1=6.0G)",
            fidelity=Fidelity.DATASHEET,
            conversion_gain_db=-7.5,
            nf_db=8.0,
            lo_side="high",
            mixing_mode="diff",
            lo_mode="tuned_if",
            if_freq_hz=6.0e9,
            lo_freq_hz=16.0e9,
            iip3_dbm=23.0,
            p1db_dbm=13.0,
            lo_source=lo1,
        ),
        Filter(
            id="if1_bpf",
            name="6.0 GHz IF1 BPF",
            fidelity=Fidelity.DATASHEET,
            filter_response="bandpass",
            topology="chebyshev",
            order=5,
            f_low_hz=5.45e9,
            f_high_hz=6.55e9,
            insertion_loss_db=1.8,
            stopband_floor_db=-70.0,
        ),
        LNA(
            id="if1_amp",
            name="6.0 GHz IF1 Amp",
            fidelity=Fidelity.DATASHEET,
            gain_db=15.0,
            nf_db=2.2,
            iip3_dbm=24.0,
            p1db_dbm=14.0,
            dc_power_w=0.6,
        ),
        Mixer(
            id="mix2",
            name="Fixed-LO Mixer2 (IF2=1.0G)",
            fidelity=Fidelity.DATASHEET,
            conversion_gain_db=-7.0,
            nf_db=7.5,
            lo_side="low",
            mixing_mode="diff",
            lo_mode="fixed_lo",
            lo_freq_hz=5.0e9,
            iip3_dbm=24.0,
            p1db_dbm=14.0,
            lo_source=lo2,
        ),
        Filter(
            id="if2_bpf",
            name="1.0 GHz IF2 BPF",
            fidelity=Fidelity.DATASHEET,
            filter_response="bandpass",
            topology="chebyshev",
            order=5,
            f_low_hz=0.45e9,
            f_high_hz=1.55e9,
            insertion_loss_db=1.5,
            stopband_floor_db=-70.0,
        ),
        LNA(
            id="if2_amp",
            name="IF2 Driver Amp",
            fidelity=Fidelity.DATASHEET,
            gain_db=15.0,
            nf_db=2.4,
            iip3_dbm=26.0,
            p1db_dbm=15.0,
            dc_power_w=0.8,
            power_rails=[SupplyRail(rail_name="VDD_5V", voltage_v=5.0, current_ma=160.0, regulator_efficiency=0.88)],
        ),
        Balun(id="bal1", name="1:2 IF2 Balun", fidelity=Fidelity.DATASHEET, impedance_ratio_nz=2.0, insertion_loss_db=0.9),
    ]
    chain = single.chain.model_copy(
        update={
            "name": "Valkyrie-HB-DualSuperhet-TunedIF",
            "stages": dual_stages,
            "adc": single.chain.adc.model_copy(update={"name": "3.2 GSPS IF2 ADC (RC Load)", "fs_hz": 3.2e9, "f_adc_bw_hz": 2.5e9}),
        }
    )
    return single.model_copy(
        update={
            "name": "Valkyrie-HB-DualSuperhet-TunedIF",
            "chain": chain,
            "coherence": _hb_coherence(dual=True),
        }
    )


def build_hb_dual_rev2(base_doc: DesignDocument) -> DesignDocument:
    rev2 = fork_design(base_doc, new_name="Valkyrie-HB-DualSuperhet-Rev2")
    nf_tbl = _load_nf_csv(CSV_LNA_NF)
    new_stages = []
    for st in rev2.chain.stages:
        if st.id == "lna1":
            new_stages.append(
                st.model_copy(
                    update={
                        "fidelity": Fidelity.EVB_MEASURED,
                        "s2p_path": S2P_LNA,
                        "nf_vs_freq_hz": nf_tbl,
                        "nf_table_source_condition": "matched_50ohm",
                        "nf_table_source_z0_ohm": 50.0,
                        "param_provenance": {
                            "s_params": ParameterProvenance(source="sparam", origin="lna_wb_2_18g.s2p", freq_span_hz=(1e9, 18e9)),
                            "nf": ParameterProvenance(source="evb_measured", origin="lna_wb_2_18g_nf.csv", freq_span_hz=(2e9, 18e9)),
                            "iip3": ParameterProvenance(source="datasheet", origin="lna_wb_2_18g"),
                        },
                    }
                )
            )
        elif st.id == "if1_bpf":
            new_stages.append(
                st.model_copy(
                    update={
                        "fidelity": Fidelity.SPARAM,
                        "s2p_path": S2P_IF1_BPF,
                        "topology": "scalar",
                    }
                )
            )
        elif st.id == "if2_amp":
            new_stages.append(
                st.model_copy(
                    update={
                        "fidelity": Fidelity.SPARAM,
                        "s2p_path": S2P_IF2_AMP,
                    }
                )
            )
        else:
            new_stages.append(st)
    chain2 = rev2.chain.model_copy(update={"name": "Valkyrie-HB-DualSuperhet-Rev2", "stages": new_stages})
    return rev2.model_copy(update={"chain": chain2})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lb_drf = build_lb_direct_rf()
    lb_sh = build_lb_tuned_if_superhet()
    hb_ss = build_hb_single_superhet()
    hb_ds = build_hb_dual_superhet()
    hb_rev2 = build_hb_dual_rev2(hb_ds)
    hb_rev2_agc = fork_design(hb_rev2, new_name="Valkyrie-HB-DualSuperhet-Rev2-AGC").model_copy(
        update={"scenario": hb_rev2.scenario.model_copy(update={"blocker_eval_mode": "agc_mitigated"})}
    )

    docs = [lb_drf, lb_sh, hb_ss, hb_ds, hb_rev2, hb_rev2_agc]
    for doc in docs:
        fname = f"{doc.name}.corede.json"
        p, unres = save_design_document(doc, OUT_DIR / fname, embed_external_artifacts=True)
        rec = evaluate_design(doc, mode="guided")
        print(f"Saved {p.name} | Eval={rec.full_short_id} | Status={rec.overall_status.value} | Unresolved={unres}")


if __name__ == "__main__":
    main()
