"""Receiver definitions for the wideband coherent instrumentation example."""

from __future__ import annotations

from dataclasses import dataclass

from corede import engine as rf
from corede.engine.models import AnyRFNode

MHZ = 1e6
GHZ = 1e9
RBW_HZ = 10e3
SNR_DB = 10.0
TEMPS_C = (0.0, 25.0, 55.0)
ADC_RATE_HZ = 3 * GHZ
ADC_BW_HZ = 9 * GHZ
NARROW_OCCUPIED_HZ = 2 * MHZ
WIDE_OCCUPIED_HZ = 100 * MHZ
MID_IF_HZ = 450 * MHZ
MICROWAVE_IF1_HZ = 3.2 * GHZ
MICROWAVE_LO2_HZ = 2.4 * GHZ
MICROWAVE_IF2_HZ = 800 * MHZ


@dataclass(frozen=True)
class Board:
    key: str
    label: str
    tuning_hz: tuple[float, float]
    channels: int
    reference_hz: float
    mds_dbm: float
    sfdr3_db: float
    rf_delay_ps: tuple[float, ...]
    clock_skew_ps: tuple[float, ...]


DIRECT = Board("direct", "Direct sampling", (5 * MHZ, 1.10 * GHZ), 2, 250 * MHZ, -118.0, 80.0, (0, 28), (0, 9))
MID = Board("mid", "Tuned single conversion", (0.9 * GHZ, 6.35 * GHZ), 2, 2.40 * GHZ, -117.0, 78.0, (0, 35), (0, 11))
HIGH = Board("high", "Microwave dual conversion", (6.06 * GHZ, 18 * GHZ), 4, 12 * GHZ, -115.0, 76.0, (0, 19, -13, 29), (0, 7, -4, 8))
BOARDS = (DIRECT, MID, HIGH)


def gain_block(
    stage_id: str, name: str, *, gain_db: float, nf_db: float, iip3_dbm: float,
    p1db_dbm: float, dc_power_w: float, rn_ohm: float,
) -> rf.LNA:
    # The noise fields are a low-order design assumption for source mismatch studies.
    return rf.GenericLNA(
        stage_id, name=name, gain_db=gain_db, nf_db=nf_db, iip3_dbm=iip3_dbm,
        p1db_dbm=p1db_dbm, vswr_in=1.28, vswr_out=1.24, s12_db=-48.0, dc_power_w=dc_power_w,
    ).model_copy(update={
        "f_min_db": nf_db - 0.15,
        "gamma_opt": complex(0.14, 0.07),
        "rn_ohm": rn_ohm,
        "gain_tempco_db_per_c": -0.011,
        "nf_tempco_db_per_c": 0.009,
        "gain_tol_db": 0.6,
        "nf_tol_db": 0.35,
        "iip3_tol_db": 2.0,
        "p1db_tol_db": 1.0,
        "param_provenance": {
            "nf": rf.ParameterProvenance(
                source="estimated", note="Generic scalar noise parameters for the assumed 50 Ω gain block and local mismatch.",
            ),
        },
    })


def two_port_filter(stage_id: str, name: str, passband_hz: tuple[float, float], loss_db: float, order: int = 5) -> rf.Filter:
    return rf.ButterworthFilter(
        stage_id, name=name, f_low_hz=passband_hz[0], f_high_hz=passband_hz[1],
        insertion_loss_db=loss_db, order=order, vswr=1.16,
    )


def preselector(key: str, edges_mhz: tuple[int, ...], *, overlap_mhz: float, loss_db: float) -> rf.SwitchedBank:
    """Use overlapping analog passbands around each discrete branch-selection edge."""
    overlap = overlap_mhz * MHZ
    branches = []
    for index, (lower, upper) in enumerate(zip(edges_mhz, edges_mhz[1:]), start=1):
        low_hz, high_hz = lower * MHZ, upper * MHZ
        branch_id = f"{key}_{index}"
        branches.append(rf.FilterBranch(
            branch_id=branch_id, f_low_hz=low_hz, f_high_hz=high_hz,
            stages=[two_port_filter(
                f"{branch_id}_bpf", f"{lower:,}–{upper:,} MHz branch", (low_hz - overlap, high_hz + overlap), loss_db,
            )],
        ))
    return rf.GenericSwitchedBank(
        "rf_bank", branches, name="Passive RF filter bank", switch_loss_db=1.0, switch_isolation_db=52.0,
    ).model_copy(update={"off_path_leakage_floor_db": -52.0})


def oscillator(stage_id: str, freq_hz: float, power_dbm: float, name: str) -> rf.LO:
    return rf.GenericLO(stage_id, freq_hz=freq_hz, power_dbm=power_dbm, name=name)


def distribution(
    board: Board, port: str, source: rf.LO, *, target: rf.Mixer | None = None,
) -> rf.LOTree:
    # Evaluate the drive and phase-noise model at the documented nominal tuning.
    # The swept mixer uses the tuned-IF mapping independently of this spot LO tree.
    branches = [
        rf.LOBranch(channel_id=f"CH{index + 1}", path_delay_s=(6 + 4 * index) * 1e-12)
        for index in range(board.channels)
    ]
    if port == "lo1" and board == HIGH:
        branches = [branch.model_copy(update={"stages": [rf.GenericLOBuffer(
            f"lo_driver_{index + 1}", name="Microwave output driver", gain_db=16.0, p_sat_dbm=22.0,
        )]}) for index, branch in enumerate(branches)]
    return rf.LOTree(
        id=f"{port}_tree", name=source.name, lo_id=port, source=source,
        splitter=rf.GenericSplitter(f"{port}_split", n_ways=board.channels, excess_loss_db=0.8),
        branches=branches, target_mixer_id=target.id if target is not None else None,
    )


def mixer(board: Board, stage_id: str, source: rf.LO, *, tuned_if_hz: float | None = None) -> rf.Mixer:
    first_microwave = board == HIGH and tuned_if_hz is not None
    active = board == MID
    conversion_gain = 1.0 if active else -8.0 if first_microwave else -7.0
    return rf.GenericMixer(
        stage_id, name="Tuned high-side converter" if tuned_if_hz else "Fixed low-side converter",
        lo_freq_hz=source.freq_hz, lo_side="high" if tuned_if_hz else "low",
        lo_mode="tuned_if" if tuned_if_hz else "fixed_lo", if_freq_hz=tuned_if_hz,
        conversion_gain_db=conversion_gain, nf_db=11.0 if active else abs(conversion_gain) + 1.0,
        nf_spec_type="ssb", is_passive=not active, iip3_dbm=22.0 if active else 29.0 if first_microwave else 24.0,
        p1db_dbm=8.0 if active else 13.0, vswr_rf=1.18, vswr_if=1.15,
    ).model_copy(update={
        "lo_source": source, "lo_drive_nom_dbm": -1.0 if active else 17.0 if first_microwave else 7.0,
        "dc_power_w": 0.14 if active else 0.0, "pll_ref_hz": source.pll_ref_hz,
        "pll_is_fractional": tuned_if_hz is not None,
    })


def receiver(board: Board) -> rf.ReceiverDefinition:
    clock = oscillator("clock_sample", ADC_RATE_HZ, 12.0, "Shared 3 GHz sample clock at board input")
    gain_db, nf_db, iip3_dbm, p1db_dbm = {
        DIRECT: (16.0, 3.4, 13.0, 1.0), MID: (19.0, 1.9, 14.0, 2.0), HIGH: (25.0, 2.5, 7.0, -5.0),
    }[board]
    input_gain = gain_block(
        "rf_amp", "Input gain block", gain_db=gain_db, nf_db=nf_db, iip3_dbm=iip3_dbm,
        p1db_dbm=p1db_dbm, dc_power_w=0.45, rn_ohm=7.0,
    )
    stages: list[AnyRFNode] = []
    if board == DIRECT:
        stages.append(rf.ButterworthFilter(
            "dc_guard", name="Low-frequency input coupling", f_low_hz=2 * MHZ,
            insertion_loss_db=0.35, order=1, vswr=1.12,
        ))
    stages.append(input_gain)
    rf_stages = [stage.id for stage in stages]
    conversion_stages: list[str] = []
    cal_tree = None
    lo1_tree = None
    lo2_tree = None
    if board != DIRECT:
        coupler = rf.GenericCoupler("cal_tap", name="Local calibration injection", coupling_db=20.0, vswr=1.12)
        cal_tree = rf.CalTree(
            id="cal_tree", name="Wired local injection reference", coupler=coupler,
            antenna_isolated_during_cal=True, cal_term_vswr=1.1, antenna_manifold_error_deg=0.0,
            platform_heading_error_deg=0.0,
        )
        bank = (
            preselector("mid", (840, 1_250, 1_720, 2_220, 2_780, 3_350, 4_030, 4_700, 5_380, 6_000, 6_420),
                        overlap_mhz=90, loss_db=1.8)
            if board == MID
            else preselector("mw", (6_000, 7_750, 10_000, 13_000, 15_500, 18_060), overlap_mhz=120, loss_db=2.1)
        )
        stages.extend([coupler, bank])
        rf_stages.extend([coupler.id, bank.id])
        first_if = MID_IF_HZ if board == MID else MICROWAVE_IF1_HZ
        lo = oscillator("lo1", board.reference_hz + first_if, 5.0 if board == MID else 11.0, "Tuned LO at reference frequency")
        first_mixer = mixer(board, "mixer1", lo, tuned_if_hz=first_if)
        lo1_tree = distribution(board, "lo1", lo, target=first_mixer)
        stages.append(first_mixer)
        conversion_stages.append(first_mixer.id)
        if board == HIGH:
            if1_filter = two_port_filter("if1_filter", "3.2 GHz roofing filter", (3.105 * GHZ, 3.295 * GHZ), 2.5)
            if1_gain = gain_block("if1_amp", "First IF amplifier", gain_db=13.0, nf_db=3.8, iip3_dbm=22.0,
                                  p1db_dbm=9.0, dc_power_w=0.4, rn_ohm=5.0)
            lo2 = oscillator("lo2", MICROWAVE_LO2_HZ, 14.0, "Fixed LO2")
            second_mixer = mixer(board, "mixer2", lo2)
            lo2_tree = distribution(board, "lo2", lo2, target=second_mixer)
            stages.extend([if1_filter, if1_gain, second_mixer])
            conversion_stages.extend([if1_filter.id, if1_gain.id, second_mixer.id])

    if board == DIRECT:
        adc_filter = rf.ButterworthFilter("adc_filter", name="Anti-alias lowpass", f_high_hz=1.22 * GHZ,
                                          insertion_loss_db=1.2, order=7, vswr=1.16)
    else:
        if_center = MID_IF_HZ if board == MID else MICROWAVE_IF2_HZ
        adc_filter = two_port_filter("adc_filter", "Final IF filter", (if_center - 80 * MHZ, if_center + 80 * MHZ), 1.5)
    trim = rf.GenericDSA("trim", name="Ganged digital attenuator", min_loss_db=1.1, max_attenuation_db=31.5, iip3_dbm=45.0)
    driver = gain_block("adc_driver", "Final gain and ADC drive", gain_db=21.0, nf_db=3.4, iip3_dbm=23.0,
                        p1db_dbm=10.0, dc_power_w=0.6, rn_ohm=5.0)
    balun = rf.GenericBalun("adc_balun", name="50 Ω to 100 Ω differential interface", insertion_loss_db=1.1)
    stages.extend([trim, driver, adc_filter, balun])
    adc = rf.ADC(
        id="adc", name="3 GS/s converter channel", fs_hz=ADC_RATE_HZ, f_adc_bw_hz=ADC_BW_HZ,
        v_fs_pp_v=1.7, z_in_diff_ohm=100.0, r_in_diff_ohm=100.0, c_in_diff_f=0.25e-12,
        nsd_dbfs_hz=-152.0, enob=10.1, sigma_t_int_s=65e-15, sfdr_db=74.0,
        dc_power_w=1.65, clock_lo=clock,
    )
    member_rtbw_hz = NARROW_OCCUPIED_HZ if board == DIRECT else WIDE_OCCUPIED_HZ
    band = dict(f_min_hz=board.tuning_hz[0], f_max_hz=board.tuning_hz[1], rbw_hz=RBW_HZ, rtbw_hz=member_rtbw_hz)
    groups = [rf.StageGroupMeta(group_id="rf", label="RF input and conditioning", stage_ids=rf_stages)]
    if conversion_stages:
        groups.append(rf.StageGroupMeta(group_id="conversion", label="Mixers and first IF", stage_ids=conversion_stages))
    groups.append(rf.StageGroupMeta(group_id="digitizer", label="Final gain and digitizer", stage_ids=[trim.id, driver.id, adc_filter.id, balun.id, adc.id]))
    return rf.ReceiverDefinition(
        definition_id=f"def_{board.key}", label=board.label, native_input_plane_label="50 Ω RF calibration plane",
        stage_groups=groups,
        design=rf.DesignDocument(
            design_id=f"dsn_bench_{board.key}", lineage_id=f"lin_bench_{board.key}", name=board.label,
            chain=rf.Chain(name=board.label, stages=stages, adc=adc, rbw_hz=RBW_HZ, rtbw_hz=member_rtbw_hz, snr_min_db=SNR_DB),
            requirements=rf.DesignRequirements(
                spec=rf.RequirementSpec(
                    **band, name=f"{board.label} allocated targets", ref_snr_db=SNR_DB, target_mds_dbm=board.mds_dbm,
                    sfdr3_db=board.sfdr3_db, temp_min_c=TEMPS_C[0], temp_max_c=TEMPS_C[-1],
                ),
                enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
                max_rf_delay_phase_deg=1.0, rf_delay_rtbw_hz=member_rtbw_hz, min_adc_headroom_db=6.0,
            ),
            scenario=rf.EvaluationScenario(
                **band, n_points=41, snr_min_db=SNR_DB, p_avail_s_dbm=-75.0, max_blocker_dbm=-24.0,
                headroom_ref_freq_hz=board.reference_hz, headroom_temp_c=55.0,
                headroom_cw_blockers=[(board.reference_hz + 12 * MHZ, -24.0)],
                temp_corners_c=TEMPS_C, coherence_temp_corners_c=TEMPS_C,
                blocker_eval_mode="agc_mitigated",
            ),
            agc_states=[rf.AGCState(name="sensitivity", dsa_attenuations_db={"trim": 0.0}),
                        rf.AGCState(name="headroom", dsa_attenuations_db={"trim": 12.0})],
            sensitivity_state_name="sensitivity", blocker_state_name="headroom",
            coherence=rf.CoherenceSetup(
                n_antennas=board.channels, n_channels=board.channels,
                per_channel_rf_delay_s=[value * 1e-12 for value in board.rf_delay_ps],
                per_channel_clock_skew_ps=list(board.clock_skew_ps), clock_skew_tempco_ps_per_c=0.15,
                per_channel_if1_delay_s=[0.0, 22e-12, -14e-12, 16e-12] if board == HIGH else None,
                per_channel_if2_delay_s=[0.0, -9e-12, 11e-12, 16e-12] if board == HIGH else None,
                lo1_tree=lo1_tree, lo2_tree=lo2_tree, adc_clk_tree=distribution(board, "adc_clk", clock),
                cal_tree=cal_tree, signal_power_dbm=-75.0,
            ),
        ),
    )
