"""Stateless single-domain S-parameter and traveling-wave cascade engine.

Operates strictly within one frequency domain on broadcast-agnostic leading
batch dimensions ``(..., n_freq)`` with zero Python loops over frequency.
Uses singularity-free forward traveling-wave recurrence (a_k, b_k) and Redheffer
star products — never T-matrix inversion and never np.cumprod(G_T_stage).

Reference: docs/SPEC.md §§5.1–5.2; Pozar (4th ed.) Ch. 4 & 12.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import skrf
from scipy import signal

from corede.engine.models import (
    ADC,
    C_LIGHT,
    DSA,
    LNA,
    T_REF_C,
    AuditWarning,
    Balun,
    BiasTee,
    ConservatismConfig,
    Coupler,
    Divider,
    Filter,
    Limiter,
    LOBuffer,
    Mixer,
    Multiplier,
    RFNode,
    Splitter,
    SurgeArrestor,
    Switch,
    SwitchedBank,
    TransmissionLine,
    WarningSeverity,
)


@dataclass(frozen=True)
class MultiToneStress:
    """Multi-tone CW port stress metrics (docs/SPEC.md §5.2)."""

    v_peak_multi_v: np.ndarray
    i_peak_multi_a: np.ndarray
    i_rms_multi_a: np.ndarray
    p_cw_total_w: np.ndarray


@dataclass
class SegmentEvalResult:
    """Complete linear-domain evaluation result for a single DomainSegment."""

    freqs_hz: np.ndarray
    stage_ids: list[str]
    s_stages: np.ndarray
    s_casc: np.ndarray
    gamma_s_stage: np.ndarray
    gamma_out_stage: np.ndarray
    gamma_l_stage: np.ndarray
    gamma_in_stage: np.ndarray
    g_a_stage: np.ndarray
    g_a_tot: np.ndarray
    a_stage: np.ndarray
    b_stage: np.ndarray
    a_load: np.ndarray
    b_load: np.ndarray
    p_inc_stage: np.ndarray
    p_del_stage: np.ndarray
    p_del_load: np.ndarray
    g_t_cum_to_stage: np.ndarray
    g_t_tot: np.ndarray
    z_ref_stage: np.ndarray
    z_ref_load: float
    v_port_stage: np.ndarray
    i_port_stage: np.ndarray
    v_port_load: np.ndarray
    i_port_load: np.ndarray
    group_delay_s: np.ndarray
    rollett_k_min: dict[str, float]
    mu_min: dict[str, float]
    oscillation_hazard_mask: np.ndarray
    warnings: list[AuditWarning] = field(default_factory=list)
    raw_rollett_k_min: dict[str, float] = field(default_factory=dict)
    raw_mu_min: dict[str, float] = field(default_factory=dict)
    extrapolated_mask: np.ndarray | None = None
    extrapolated_stages: dict[str, tuple[float, float]] = field(default_factory=dict)
    bank_branch_overrides: Mapping[str, Sequence[str]] = field(default_factory=dict)


PASSIVE_PASSIVITY_EPS: float = 1e-12


def _renormalize_2port_sparams(
    s: np.ndarray,
    z_from: float,
    z_to: float,
) -> np.ndarray:
    """Renormalize 2-port power-wave S-parameters from real Z_from to real Z_to.

    Kurokawa (1965) / Pozar Ch. 4:
        r  = (Z_to - Z_from) / (Z_to + Z_from)
        S' = (I - r*S)^(-1) (S - r*I)

    Broadcast-agnostic over leading dimensions ``(..., n_freq, 2, 2)``.
    """
    if abs(float(z_from) - float(z_to)) <= 1e-9:
        return s
    r = (float(z_to) - float(z_from)) / (float(z_to) + float(z_from))
    s11 = s[..., 0, 0]
    s12 = s[..., 0, 1]
    s21 = s[..., 1, 0]
    s22 = s[..., 1, 1]

    det_a = (1.0 - r * s11) * (1.0 - r * s22) - (r * r) * s12 * s21
    safe_det = np.where(np.abs(det_a) > 1e-15, det_a, 1e-15 + 0.0j)
    one_minus_r2 = 1.0 - r * r

    s_out = np.empty_like(s, dtype=np.complex128)
    s_out[..., 0, 0] = ((1.0 - r * s22) * (s11 - r) + r * s12 * s21) / safe_det
    s_out[..., 0, 1] = (one_minus_r2 * s12) / safe_det
    s_out[..., 1, 0] = (one_minus_r2 * s21) / safe_det
    s_out[..., 1, 1] = (r * s21 * s12 + (1.0 - r * s11) * (s22 - r)) / safe_det
    return s_out


@lru_cache(maxsize=64)
def _load_touchstone_cached(
    resolved_path: str, size_bytes: int, mtime_ns: int, content_sha256: str
) -> skrf.Network:
    """Load and cache a Touchstone .s2p/.s1p file keyed by path, size, mtime, and SHA-256."""
    del size_bytes, mtime_ns, content_sha256  # Used strictly as deterministic cache invalidation tokens
    return skrf.Network(resolved_path)


def _file_cache_key(path: Path) -> tuple[str, int, int, str]:
    resolved = path.resolve()
    st = resolved.stat()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return str(resolved), int(st.st_size), int(st.st_mtime_ns), digest


def _load_touchstone(path: Path) -> skrf.Network:
    return _load_touchstone_cached(*_file_cache_key(path))


@lru_cache(maxsize=64)
def _load_touchstone_noise_cached(
    resolved_path: str, size_bytes: int, mtime_ns: int, content_sha256: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, float] | None:
    """Load Touchstone noise parameters strictly in SI Ohms (v1.0 r_n*Z0 vs v2.0 R_n)."""
    del size_bytes, mtime_ns, content_sha256
    from skrf.io import touchstone as skrf_touchstone

    ts = skrf_touchstone.Touchstone(resolved_path)
    if ts.noise is None or len(ts.noise) == 0:
        return None
    # Noise data use the option-line port-1 reference. [Reference] governs network data.
    z0_ohm = float(np.real(np.asarray(ts.resistance).flat[0]))
    arr = np.asarray(ts.noise, dtype=float)
    f_noise = arr[:, 0].copy()
    fmin_db = arr[:, 1].copy()
    gopt = arr[:, 2] * np.exp(1j * np.deg2rad(arr[:, 3]))
    raw_ver = str(getattr(ts, "_version", "1.0"))
    version_str = "2.0" if "2" in raw_ver else "1.0"
    rn_ohm = arr[:, 4] * z0_ohm if version_str == "1.0" else arr[:, 4].copy()
    return f_noise, fmin_db, gopt, rn_ohm, version_str, z0_ohm


def _load_touchstone_noise_with_reference(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, float] | None:
    return _load_touchstone_noise_cached(*_file_cache_key(path))


def load_touchstone_noise_si(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Return cached (freqs_hz, f_min_db, gamma_opt, rn_ohm, version) or None."""
    data = _load_touchstone_noise_with_reference(path)
    return data[:5] if data is not None else None


def _shunt_capacitance_sparams(
    c_f: float,
    freqs_hz: np.ndarray,
    z0_ohm: float,
) -> np.ndarray:
    """Lossless 2-port S-matrix for shunt capacitance C (SPnT common-junction loading)."""
    yc_z0 = 1j * 2.0 * np.pi * freqs_hz * c_f * z0_ohm
    denom = 2.0 + yc_z0
    s11 = -yc_z0 / denom
    s21 = 2.0 / denom
    s = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    s[..., 0, 0] = s11
    s[..., 1, 1] = s11
    s[..., 0, 1] = s21
    s[..., 1, 0] = s21
    return s


def _s_to_y(s: np.ndarray, z0: float) -> np.ndarray:
    """Convert 2-port S-parameters to Y-parameters (Pozar Ch. 4): Y = Y0*(I-S)*(I+S)^-1."""
    s11, s12 = s[..., 0, 0], s[..., 0, 1]
    s21, s22 = s[..., 1, 0], s[..., 1, 1]
    denom = (1.0 + s11) * (1.0 + s22) - s12 * s21
    # Regularize singular stopband points (I + S ~ 0) cleanly
    safe_den = np.where(np.abs(denom) > 1e-12, denom, 1e-12 + 0.0j)
    y0 = 1.0 / z0
    y = np.empty_like(s)
    y[..., 0, 0] = y0 * ((1.0 - s11) * (1.0 + s22) + s12 * s21) / safe_den
    y[..., 0, 1] = y0 * (-2.0 * s12) / safe_den
    y[..., 1, 0] = y0 * (-2.0 * s21) / safe_den
    y[..., 1, 1] = y0 * ((1.0 + s11) * (1.0 - s22) + s12 * s21) / safe_den
    return y


def _y_to_s(y: np.ndarray, z0: float) -> np.ndarray:
    """Convert 2-port Y-parameters to S-parameters (Pozar Ch. 4): S = (I-Z0*Y)*(I+Z0*Y)^-1."""
    y11 = y[..., 0, 0] * z0
    y12 = y[..., 0, 1] * z0
    y21 = y[..., 1, 0] * z0
    y22 = y[..., 1, 1] * z0
    denom = (1.0 + y11) * (1.0 + y22) - y12 * y21
    safe_den = np.where(np.abs(denom) > 1e-12, denom, 1e-12 + 0.0j)
    s = np.empty_like(y)
    s[..., 0, 0] = ((1.0 - y11) * (1.0 + y22) + y12 * y21) / safe_den
    s[..., 0, 1] = (-2.0 * y12) / safe_den
    s[..., 1, 0] = (-2.0 * y21) / safe_den
    s[..., 1, 1] = ((1.0 + y11) * (1.0 - y22) + y12 * y21) / safe_den
    return s


def _has_active_bank_branch(stage: RFNode) -> bool:
    return isinstance(stage, SwitchedBank) and not stage.bypassed and any(
        not sub.bypassed and not sub.is_passive
        for branch in stage.branches
        if stage.active_branch_id is None or stage.active_branch_id == branch.branch_id
        for sub in branch.stages
    )


def switched_bank_sparams(
    bank: SwitchedBank,
    freqs_hz: np.ndarray,
    z0_ohm: float = 50.0,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    *,
    locked_branch_ids: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[AuditWarning]]:
    """Evaluate SwitchedBank S-parameters with SPnT switches, C_junc, and leakage caveat.

    docs/SPEC.md §2:
    - Evaluates each branch between input/output SPnT switches.
    - Enforces off-path switch-isolation leakage floor (`SWITCHED_BANK_OFF_PATH_LEAKAGE`).
    - Supports optional SPnT common-junction shunt capacitance C_junc.
    - Supports optional adjacent-band 2-path parallel Y-matrix recombination near crossovers.
    - Supports vectorized per-frequency ``locked_branch_ids`` for signal-locked image-leaf evaluation.
    """
    n_freq = freqs_hz.size
    warnings: list[AuditWarning] = []

    if locked_branch_ids is not None:
        if len(locked_branch_ids) != n_freq:
            raise ValueError(
                f"SwitchedBank '{bank.id}' locked_branch_ids length ({len(locked_branch_ids)}) "
                f"must equal freqs_hz length ({n_freq})."
            )
        branch_map = {b.branch_id: b for b in bank.branches}
        s_out = np.empty((n_freq, 2, 2), dtype=np.complex128)
        unique_bids = list(dict.fromkeys(locked_branch_ids))
        for bid in unique_bids:
            if bid not in branch_map:
                raise ValueError(f"SwitchedBank '{bank.id}' locked branch '{bid}' not found.")
            mask = np.array([x == bid for x in locked_branch_ids], dtype=bool)
            f_sub = freqs_hz[mask]
            s_sw_sub = _scalar_passive_sparams(f_sub.size, loss_db=bank.switch_loss_db, vswr=bank.switch_vswr)
            s_br = s_sw_sub.copy()
            for sub in branch_map[bid].stages:
                s_sub, w_sub, _ = stage_to_sparams(
                    sub, f_sub, z0_ohm=z0_ohm, temp_c=temp_c, conservatism=conservatism
                )
                warnings.extend(w_sub)
                s_br = redheffer_star(s_br, s_sub)
            s_br = redheffer_star(s_br, s_sw_sub)
            s_out[mask] = s_br
    else:
        s_sw = _scalar_passive_sparams(n_freq, loss_db=bank.switch_loss_db, vswr=bank.switch_vswr)
        ordered_branches = sorted(bank.branches, key=lambda b: b.f_low_hz)
        branch_s: dict[str, np.ndarray] = {}
        for br in ordered_branches:
            s_br = s_sw.copy()
            for sub in br.stages:
                s_sub, w_sub, _ = stage_to_sparams(
                    sub, freqs_hz, z0_ohm=z0_ohm, temp_c=temp_c, conservatism=conservatism
                )
                warnings.extend(w_sub)
                s_br = redheffer_star(s_br, s_sub)
            s_br = redheffer_star(s_br, s_sw)
            branch_s[br.branch_id] = s_br

        # Select active branch per frequency
        s_out = np.empty((n_freq, 2, 2), dtype=np.complex128)
        selected_idx = np.empty((n_freq,), dtype=int)
        for idx, f in enumerate(freqs_hz):
            br = bank.select_branch_for_freq(float(f))
            b_i = next(i for i, b in enumerate(ordered_branches) if b.branch_id == br.branch_id)
            selected_idx[idx] = b_i
            s_out[idx] = branch_s[br.branch_id][idx]

        # Optional adjacent-band 2-path parallel recombination near crossover frequencies
        if bank.recombine_adjacent and len(ordered_branches) >= 2 and bank.active_branch_id is None:
            crossovers = bank.crossover_frequencies_hz()
            for idx, f in enumerate(freqs_hz):
                near_cross = any(abs(f - fc) <= bank.crossover_guard_frac * fc for fc in crossovers)
                if not near_cross:
                    continue
                b_i = selected_idx[idx]
                # Pick nearest neighbor branch
                if b_i == 0:
                    adj_i = 1
                elif b_i == len(ordered_branches) - 1:
                    adj_i = len(ordered_branches) - 2
                else:
                    d_left = abs(f - ordered_branches[b_i - 1].f_high_hz)
                    d_right = abs(f - ordered_branches[b_i + 1].f_low_hz)
                    adj_i = b_i - 1 if d_left <= d_right else b_i + 1
                s_a = branch_s[ordered_branches[b_i].branch_id][idx : idx + 1]
                s_b = branch_s[ordered_branches[adj_i].branch_id][idx : idx + 1]
                # Adjacent off-path branch attenuated by switch isolation
                iso_lin = 10.0 ** (-bank.switch_isolation_db / 20.0)
                s_b_att = s_b.copy()
                s_b_att[..., 0, 1] *= iso_lin
                s_b_att[..., 1, 0] *= iso_lin
                y_tot = _s_to_y(s_a, z0_ohm) + _s_to_y(s_b_att, z0_ohm)
                s_out[idx] = _y_to_s(y_tot, z0_ohm)[0]

    # Optional SPnT common-junction capacitance at bank input and output
    if bank.c_junc_f is not None and bank.c_junc_f > 0.0:
        s_c = _shunt_capacitance_sparams(bank.c_junc_f, freqs_hz, z0_ohm)
        s_out = redheffer_star(redheffer_star(s_c, s_out), s_c)

    # Off-path switch-isolation leakage caveat
    floor_db = (
        float(bank.off_path_leakage_floor_db)
        if bank.off_path_leakage_floor_db is not None
        else -min(2.0 * bank.switch_isolation_db, 80.0)
    )
    floor_lin = 10.0 ** (floor_db / 20.0)
    s21_mag = np.abs(s_out[..., 1, 0])
    leak_mask = s21_mag < floor_lin
    if np.any(leak_mask):
        phase_21 = np.where(s21_mag > 1e-18, s_out[..., 1, 0] / np.maximum(s21_mag, 1e-18), 1.0 + 0.0j)
        phase_12 = np.where(
            np.abs(s_out[..., 0, 1]) > 1e-18,
            s_out[..., 0, 1] / np.maximum(np.abs(s_out[..., 0, 1]), 1e-18),
            1.0 + 0.0j,
        )
        s_out[..., 1, 0] = np.where(leak_mask, floor_lin * phase_21, s_out[..., 1, 0])
        s_out[..., 0, 1] = np.where(leak_mask, floor_lin * phase_12, s_out[..., 0, 1])
        worst_idx = int(np.argmin(s21_mag))
        warnings.append(
            AuditWarning(
                code="SWITCHED_BANK_OFF_PATH_LEAKAGE",
                severity=WarningSeverity.INFO,
                stage_id=bank.id,
                freq_hz=float(freqs_hz[worst_idx]),
                message=(
                    f"SwitchedBank '{bank.id}' stopband attenuation bounded by off-path "
                    f"switch isolation leakage floor ({floor_db:.1f} dB)."
                ),
                details={"off_path_leakage_floor_db": floor_db},
            )
        )

    return s_out, warnings


def adc_load_reflection_coeff(
    adc: ADC,
    freqs_hz: np.ndarray,
    z_ref_load: float = 100.0,
) -> np.ndarray:
    """Compute complex frequency-dependent ADC input load reflection Gamma_L,ADC(f).

    docs/SPEC.md §6.1:
    Supports Touchstone .s1p files, InlineS1P arrays, or lumped R_in,diff || C_in,diff
    models normalized to ``z_ref_load`` (which includes any Balun N_Z scaling).
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    if adc.s1p_params is not None:
        g_raw = adc.s1p_params.gamma
        f_raw = adc.s1p_params.freqs_hz
        z_src = float(adc.s1p_params.z0_ohm)
        re = np.interp(freqs, f_raw, np.real(g_raw))
        im = np.interp(freqs, f_raw, np.imag(g_raw))
        g_interp = re + 1j * im
        if abs(z_src - z_ref_load) <= 1e-9:
            return g_interp
        z_l = z_src * (1.0 + g_interp) / np.where(np.abs(1.0 - g_interp) > 1e-15, 1.0 - g_interp, 1e-15)
        return (z_l - z_ref_load) / (z_l + z_ref_load)

    if adc.s1p_path is not None:
        net = _load_touchstone(adc.s1p_path)
        if float(np.real(net.z0[0, 0])) != z_ref_load:
            net = net.copy()
            net.renormalize(z_ref_load)
        f_raw = np.asarray(net.f, dtype=float)
        g_raw = np.asarray(net.s[:, 0, 0], dtype=np.complex128)
        re = np.interp(freqs, f_raw, np.real(g_raw))
        im = np.interp(freqs, f_raw, np.imag(g_raw))
        return re + 1j * im

    if adc.r_in_diff_ohm is not None or adc.c_in_diff_f is not None:
        r_in = float(adc.r_in_diff_ohm) if adc.r_in_diff_ohm is not None else float(adc.z_in_diff_ohm)
        c_in = float(adc.c_in_diff_f) if adc.c_in_diff_f is not None else 0.0
        y_l = (1.0 / r_in) + 1j * 2.0 * np.pi * freqs * c_in
        z_l = 1.0 / y_l
        return (z_l - z_ref_load) / (z_l + z_ref_load)

    return np.zeros(freqs.shape, dtype=np.complex128)


def redheffer_star(s_a: np.ndarray, s_b: np.ndarray) -> np.ndarray:
    """Cascade two 2-port S-parameter matrices via the Redheffer star product.

    docs/SPEC.md §5.2 / Pozar Ch. 4:
    Singularity-free 2-port scattering cascade avoiding T-matrix inversion
    (no 1/S21 blow-up in reflective filter stopbands).

    Parameters
    ----------
    s_a, s_b : np.ndarray
        Complex arrays of broadcast-compatible shape ``(..., n_freq, 2, 2)``.
    """
    a11, a12 = s_a[..., 0, 0], s_a[..., 0, 1]
    a21, a22 = s_a[..., 1, 0], s_a[..., 1, 1]
    b11, b12 = s_b[..., 0, 0], s_b[..., 0, 1]
    b21, b22 = s_b[..., 1, 0], s_b[..., 1, 1]

    denom = 1.0 - a22 * b11
    safe_denom = np.where(np.abs(denom) > 1e-15, denom, 1e-15 + 0.0j)

    s_out = np.empty(np.broadcast_shapes(s_a.shape, s_b.shape), dtype=np.complex128)
    s_out[..., 0, 0] = a11 + (a12 * b11 * a21) / safe_denom
    s_out[..., 0, 1] = (a12 * b12) / safe_denom
    s_out[..., 1, 0] = (b21 * a21) / safe_denom
    s_out[..., 1, 1] = b22 + (b21 * a22 * b12) / safe_denom
    return s_out


def compute_rollett_k_mu(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Rollett stability factor K, |Delta|, and Edwards-Sinsky mu.

    Pozar (4th ed.) Eq. 12.40 & Edwards-Sinsky (1992):
        Delta = S11 * S22 - S12 * S21
        K     = (1 - |S11|^2 - |S22|^2 + |Delta|^2) / (2 * |S12 * S21|)
        mu    = (1 - |S11|^2) / (|S22 - Delta * conj(S11)| + |S12 * S21|)

    Returns
    -------
    k, abs_delta, mu : tuple[np.ndarray, np.ndarray, np.ndarray]
    """
    s11 = s[..., 0, 0]
    s12 = s[..., 0, 1]
    s21 = s[..., 1, 0]
    s22 = s[..., 1, 1]

    delta = s11 * s22 - s12 * s21
    abs_delta = np.abs(delta)
    abs_s11_sq = np.abs(s11) ** 2
    abs_s22_sq = np.abs(s22) ** 2
    prod_12_21 = np.abs(s12 * s21)

    num_k = 1.0 - abs_s11_sq - abs_s22_sq + abs_delta**2
    unilateral_stable = (np.abs(s11) < 1.0) & (np.abs(s22) < 1.0)
    k = np.where(
        prod_12_21 > 1e-18,
        num_k / (2.0 * np.maximum(prod_12_21, 1e-18)),
        np.where(unilateral_stable, np.inf, -np.inf),
    )

    denom_mu = np.abs(s22 - delta * np.conj(s11)) + prod_12_21
    mu = np.where(
        denom_mu > 1e-18,
        (1.0 - abs_s11_sq) / np.maximum(denom_mu, 1e-18),
        np.where(np.abs(s11) < 1.0, np.inf, 0.0),
    )
    return k, abs_delta, mu


def enforce_passive_passivity(
    s: np.ndarray,
    stage_id: str,
    freqs_hz: np.ndarray,
    *,
    strict_boundary: bool = True,
) -> tuple[np.ndarray, list[AuditWarning]]:
    """Clamp passive 2-port S-matrices to sigma_max <= 1 - eps via vectorized SVD.

    docs/SPEC.md §5.1:
    Uses a single unified threshold for both clamping and warning emission so no
    passive passivity repair occurs silently:
    - Measured / S-parameter passive data (``strict_boundary=True``): clamp and warn
      whenever ``sigma_max > 1 - PASSIVE_PASSIVITY_EPS`` (including lossless boundary
      ``sigma_max == 1.0``, tiny overshoots, and VNA stopband overshoots).
    - Ideal analytical passive primitives (``strict_boundary=False``): permit exact
      unity lossless stages (``sigma_max == 1.0``), clamping and warning identically
      whenever ``sigma_max > 1 + PASSIVE_PASSIVITY_EPS``.
    """
    u_mat, sv, vh_mat = np.linalg.svd(s)
    max_sv = np.max(sv, axis=-1)
    warnings: list[AuditWarning] = []

    target_sv = 1.0 - PASSIVE_PASSIVITY_EPS
    threshold = target_sv if strict_boundary else (1.0 + PASSIVE_PASSIVITY_EPS)
    needs_clamp = max_sv > threshold
    if np.any(needs_clamp):
        peak_sv = float(np.max(max_sv))
        flat_idx = int(np.argmax(max_sv))
        freq_idx = flat_idx % freqs_hz.size
        sv_clamped = np.where(needs_clamp[..., None], np.minimum(sv, target_sv), sv)
        s = (u_mat * sv_clamped[..., None, :]) @ vh_mat
        warnings.append(
            AuditWarning(
                code="PASSIVE_SPARAM_PASSIVITY_CLAMPED",
                severity=WarningSeverity.WARNING,
                stage_id=stage_id,
                freq_hz=float(freqs_hz[freq_idx]),
                message=(
                    f"Passive stage '{stage_id}' exceeded passivity bound "
                    f"(sigma_max={peak_sv:.12f}, threshold={threshold:.12f}); "
                    f"clamped to 1 - {PASSIVE_PASSIVITY_EPS:.0e}."
                ),
                details={
                    "sigma_max": peak_sv,
                    "threshold": threshold,
                    "target_sv": target_sv,
                },
            )
        )

    return s, warnings


def transmission_line_sparams(
    stage: TransmissionLine,
    freqs_hz: np.ndarray,
    z0_ref: float,
    temp_c: float | None = None,
) -> np.ndarray:
    """Compute exact analytical 2-port S-matrix for a lossy dispersive line.

    Pozar (4th ed.) Eq. 4.53 (lossy transmission line in reference impedance Z0):
        gamma(f) = alpha(f) + j * beta(f)
        Gamma0   = (Z_c - Z_0) / (Z_c + Z_0)
        S11 = S22 = Gamma0 * (1 - exp(-2*gamma*l)) / (1 - Gamma0^2 * exp(-2*gamma*l))
        S21 = S12 = (1 - Gamma0^2) * exp(-gamma*l) / (1 - Gamma0^2 * exp(-2*gamma*l))
    """
    f_ghz = freqs_hz / 1e9
    alpha_db_per_m = stage.alpha_skin_db_per_m_sqrt_ghz * np.sqrt(f_ghz) + (
        stage.alpha_diel_db_per_m_ghz * f_ghz
    )
    alpha_np_per_m = alpha_db_per_m * (np.log(10.0) / 20.0)

    delta_t = 0.0 if temp_c is None else (temp_c - T_REF_C)
    phase_scale = 1.0 + (stage.phase_tempco_ppm_per_c * 1e-6) * delta_t
    beta = (2.0 * np.pi * freqs_hz / (C_LIGHT * stage.velocity_factor)) * phase_scale

    gamma_len = (alpha_np_per_m + 1j * beta) * stage.length_m
    exp_gl = np.exp(-gamma_len)
    exp_2gl = exp_gl * exp_gl

    gamma0 = (stage.z0_line_ohm - z0_ref) / (stage.z0_line_ohm + z0_ref)
    denom = 1.0 - (gamma0 * gamma0) * exp_2gl
    s11 = gamma0 * (1.0 - exp_2gl) / denom
    s21 = (1.0 - gamma0 * gamma0) * exp_gl / denom

    s = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    s[..., 0, 0] = s11
    s[..., 1, 1] = s11
    s[..., 0, 1] = s21
    s[..., 1, 0] = s21
    return s


def _select_state_s2p_path(stage: RFNode) -> Path | None:
    """Resolve an active or bypassed state-specific .s2p path if populated on ``stage``."""
    paths = stage.state_s2p_paths
    if not paths:
        return None
    lower_map = {k.strip().lower(): Path(v) for k, v in paths.items()}
    if stage.bypassed:
        for cand in ("bypass", "bypassed", "off"):
            if cand in lower_map:
                return lower_map[cand]
        return None
    if isinstance(stage, DSA):
        att = float(stage.attenuation_db)
        for cand in (f"{att:g}", f"{att:.1f}", f"{att:.0f}", f"{att:g}db", f"{att:.1f}db", f"{att:.0f}db"):
            if cand in lower_map:
                return lower_map[cand]
        # Numeric fallback (e.g. '10.0' or '10dB')
        numeric_entries: list[tuple[float, Path]] = []
        for k, p in lower_map.items():
            cleaned = k.replace("db", "").strip()
            try:
                numeric_entries.append((float(cleaned), p))
            except ValueError:
                continue
        if numeric_entries:
            nearest_val, nearest_path = min(numeric_entries, key=lambda item: abs(item[0] - att))
            if abs(nearest_val - att) <= 0.25:
                return nearest_path
    for cand in ("active", "on", "nominal", "nom", "thru"):
        if cand in lower_map:
            return lower_map[cand]
    return None


def filter_sparams(
    stage: Filter,
    freqs_hz: np.ndarray,
    *,
    stopband_floor_override_db: float | None = None,
) -> np.ndarray:
    """Synthesize passive reciprocal 2-port S-parameters for analytical Filter nodes.

    docs/SPEC.md §2:
    Uses exact scipy.signal analog Butterworth/Chebyshev/Bessel prototypes with a
    configurable stopband leakage floor and optional parasitic re-entry passband.
    """
    if stage.topology == "scalar":
        return _scalar_passive_sparams(
            freqs_hz.size,
            loss_db=stage.insertion_loss_db,
            vswr=stage.vswr,
        )

    w = 2.0 * np.pi * freqs_hz
    if stage.filter_response == "bandpass":
        assert stage.f_low_hz is not None and stage.f_high_hz is not None
        wn = [2.0 * np.pi * stage.f_low_hz, 2.0 * np.pi * stage.f_high_hz]
        btype = "bandpass"
    elif stage.filter_response == "lowpass":
        assert stage.f_high_hz is not None
        wn = 2.0 * np.pi * stage.f_high_hz
        btype = "lowpass"
    else:
        assert stage.f_low_hz is not None
        wn = 2.0 * np.pi * stage.f_low_hz
        btype = "highpass"

    if stage.topology == "butterworth":
        z, p, k = signal.butter(stage.order, wn, btype=btype, analog=True, output="zpk")
    elif stage.topology == "chebyshev":
        z, p, k = signal.cheby1(
            stage.order, stage.ripple_db, wn, btype=btype, analog=True, output="zpk"
        )
    else:  # bessel
        z, p, k = signal.bessel(
            stage.order, wn, btype=btype, analog=True, output="zpk", norm="mag"
        )

    _, h = signal.freqs_zpk(z, p, k, worN=w)
    il_lin = 10.0 ** (-stage.insertion_loss_db / 20.0)
    eff_floor_db = stage.stopband_floor_db
    if stopband_floor_override_db is not None:
        eff_floor_db = max(eff_floor_db, float(stopband_floor_override_db))
    floor_lin = 10.0 ** (eff_floor_db / 20.0)

    h_mag = np.minimum(np.abs(h), 1.0)
    s21_mag = np.maximum(h_mag * il_lin, floor_lin)

    if stage.reentry_center_hz is not None and stage.reentry_depth_db is not None:
        re_peak = 10.0 ** (stage.reentry_depth_db / 20.0)
        bw_re = 0.15 * stage.reentry_center_hz
        re_bump = re_peak * np.exp(-0.5 * ((freqs_hz - stage.reentry_center_hz) / bw_re) ** 2)
        s21_mag = np.minimum(1.0, np.maximum(s21_mag, re_bump))

    s21_phase = np.exp(1j * np.angle(h))
    s21 = s21_mag * s21_phase

    # Passive unitary reflection bound: |S11| = |S22| <= sqrt(1 - |S21|^2),
    # placed in quadrature (+j) relative to S21 so sigma_max(S) = sqrt(|S11|^2 + |S21|^2) <= 1.
    gamma_pb = (stage.vswr - 1.0) / (stage.vswr + 1.0)
    gamma_sb = np.sqrt(np.maximum(0.0, 1.0 - np.abs(s21) ** 2))
    s11_mag = np.minimum(gamma_sb, gamma_pb + (1.0 - h_mag) * np.maximum(0.0, gamma_sb - gamma_pb))
    s11 = 1j * s11_mag * s21_phase

    s = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    s[..., 0, 0] = s11
    s[..., 1, 1] = s11
    s[..., 0, 1] = s21
    s[..., 1, 0] = s21
    return s


def _scalar_passive_sparams(
    n_freq: int,
    *,
    loss_db: float,
    vswr: float,
    s11_complex: complex | None = None,
    s22_complex: complex | None = None,
) -> np.ndarray:
    """Build passive symmetric/mismatched 2-port S-matrix with orthogonal reflection."""
    t_lin = 10.0 ** (-loss_db / 20.0)
    r_mag = (vswr - 1.0) / (vswr + 1.0)
    s11_val = s11_complex if s11_complex is not None else 1j * r_mag
    s22_val = s22_complex if s22_complex is not None else 1j * r_mag

    s = np.zeros((n_freq, 2, 2), dtype=np.complex128)
    s[..., 0, 0] = s11_val
    s[..., 1, 1] = s22_val
    s[..., 0, 1] = t_lin
    s[..., 1, 0] = t_lin
    return s


def _interp_complex_sparams(
    raw_freqs: np.ndarray,
    raw_s: np.ndarray,
    target_freqs: np.ndarray,
) -> np.ndarray:
    """Interpolate complex S-parameters (..., n_raw, 2, 2) onto 1D target_freqs."""
    if raw_freqs.size == 1:
        out_shape = (*raw_s.shape[:-3], target_freqs.size, 2, 2)
        return np.broadcast_to(raw_s, out_shape).copy()

    if raw_freqs.shape == target_freqs.shape and np.allclose(raw_freqs, target_freqs, rtol=1e-12, atol=1e-6):
        return raw_s.copy()

    t_clamped = np.clip(target_freqs, raw_freqs[0], raw_freqs[-1])
    idx_hi = np.clip(np.searchsorted(raw_freqs, t_clamped, side="right"), 1, raw_freqs.size - 1)
    idx_lo = idx_hi - 1
    denom = np.maximum(raw_freqs[idx_hi] - raw_freqs[idx_lo], 1e-30)
    w = ((t_clamped - raw_freqs[idx_lo]) / denom)[:, None, None]
    return raw_s[..., idx_lo, :, :] * (1.0 - w) + raw_s[..., idx_hi, :, :] * w


def _audit_full_span_active_stability(
    stage_id: str,
    raw_freqs: np.ndarray,
    raw_s: np.ndarray,
    *,
    raw_k_min: float | None = None,
    raw_mu_min: float | None = None,
    post_override: bool = False,
) -> tuple[list[AuditWarning], float, float]:
    """Audit Rollett K and Edwards-Sinsky mu across the entire S-parameter file span."""
    k_arr, abs_delta, mu_arr = compute_rollett_k_mu(raw_s)
    k_min = float(np.min(k_arr))
    mu_min = float(np.min(mu_arr))
    unstable = (k_arr < 1.0) | (abs_delta >= 1.0) | (mu_arr <= 1.0)

    warnings: list[AuditWarning] = []
    if np.any(unstable):
        idx = int(np.argmin(mu_arr)) % raw_freqs.size
        details: dict[str, float | bool] = {"k_min": k_min, "mu_min": mu_min}
        if raw_k_min is not None:
            details["raw_k_min"] = raw_k_min
        if raw_mu_min is not None:
            details["raw_mu_min"] = raw_mu_min
        if post_override:
            details["post_override"] = True
        scope = "post-override effective S-parameter span" if post_override else "S-parameter span"
        warnings.append(
            AuditWarning(
                code="CONDITIONAL_INSTABILITY_OOB",
                severity=WarningSeverity.WARNING,
                stage_id=stage_id,
                freq_hz=float(raw_freqs[idx]),
                message=(
                    f"Active stage '{stage_id}' is conditionally unstable across its "
                    f"{scope} (min K={k_min:.3f}, min mu={mu_min:.3f})."
                ),
                details=details,
            )
        )
    return warnings, k_min, mu_min


def _apply_sparam_modifiers(
    s_arr: np.ndarray,
    stage: RFNode,
    temp_c: float | None,
    conservatism: ConservatismConfig | None,
) -> tuple[np.ndarray, bool]:
    """Apply typed gain_delta_db, active temperature drift, and PCB isolation floor."""
    s_mod = s_arr
    modified = False

    if stage.gain_delta_db is not None and stage.gain_delta_db != 0.0:
        scale = 10.0 ** (stage.gain_delta_db / 20.0)
        s_mod = s_mod.copy()
        s_mod[..., 1, 0] = s_mod[..., 1, 0] * scale
        if stage.is_passive:
            s_mod[..., 0, 1] = s_mod[..., 0, 1] * scale
        modified = True

    if not stage.is_passive and temp_c is not None:
        tempco = getattr(stage, "gain_tempco_db_per_c", 0.0)
        if tempco != 0.0:
            delta_db = tempco * (temp_c - T_REF_C)
            if delta_db != 0.0:
                if not modified:
                    s_mod = s_mod.copy()
                s_mod[..., 1, 0] = s_mod[..., 1, 0] * (10.0 ** (delta_db / 20.0))
                modified = True

    if conservatism is not None and not stage.is_passive and conservatism.pcb_isolation_floor_db > -200.0:
        iso_lin = 10.0 ** (conservatism.pcb_isolation_floor_db / 20.0)
        s12_mag = np.abs(s_mod[..., 0, 1])
        mask_s12 = s12_mag < iso_lin
        if np.any(mask_s12):
            if not modified:
                s_mod = s_mod.copy()
            phase_12 = np.where(s12_mag > 1e-18, s_mod[..., 0, 1] / np.maximum(s12_mag, 1e-18), 1.0 + 0.0j)
            s_mod[..., 0, 1] = np.where(mask_s12, np.maximum(s12_mag, iso_lin) * phase_12, s_mod[..., 0, 1])
            modified = True

    return s_mod, modified


def stage_to_sparams(
    stage: RFNode,
    freqs_hz: np.ndarray,
    z0_ohm: float = 50.0,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    *,
    bank_branch_overrides: Mapping[str, Sequence[str]] | None = None,
) -> tuple[np.ndarray, list[AuditWarning], dict[str, float]]:
    """Resolve any RFNode to complex 2-port S-parameters over ``freqs_hz``.

    Enforces:
    - State-mapped `.s2p` selection via ``state_s2p_paths`` (DSA attenuation / active / bypass).
    - Bypassed active stages with ``bypass_loss_db`` act as passive loss pads.
    - Full-span active Rollett K/mu stability checks on .s2p / InlineSParams stages.
    - Typed ``gain_delta_db`` scaling (emitting ``SPARAM_OVERRIDE_APPLIED``).
    - Optional ``EVB_THRU_DEEMBEDDED`` info notice when de-embedded fixture path is set.
    - Optional ``ConservatismConfig`` overrides (PCB isolation floor, stopband floor, VSWR phase).
    - Passive passivity clamping via ``enforce_passive_passivity`` (never clamping active stages).
    """
    warnings: list[AuditWarning] = []
    stability_info: dict[str, float] = {}
    n_freq = freqs_hz.size

    state_s2p = _select_state_s2p_path(stage)

    if stage.bypassed and state_s2p is None:
        bypass_loss = getattr(stage, "bypass_loss_db", None)
        loss_db = float(bypass_loss) if bypass_loss is not None else 0.0
        s = _scalar_passive_sparams(n_freq, loss_db=loss_db, vswr=1.0)
        s, clamp_warns = enforce_passive_passivity(s, stage.id, freqs_hz, strict_boundary=False)
        return s, [*warnings, *clamp_warns], stability_info

    # 1. S-parameter backed stages (state .s2p dict, InlineSParams, or .s2p file)
    if state_s2p is not None or stage.s_params is not None or stage.s2p_path is not None:
        if state_s2p is not None:
            if stage.evb_deembedded_thru is not None:
                from corede.engine.parts import deembed_2x_thru

                de_sp = deembed_2x_thru(state_s2p, stage.evb_deembedded_thru)
                raw_freqs = de_sp.freqs_hz
                raw_s = _renormalize_2port_sparams(de_sp.s, float(de_sp.z0_ohm), z0_ohm)
            else:
                net = _load_touchstone(state_s2p)
                if not (
                    np.allclose(np.real(net.z0), z0_ohm, rtol=0.0, atol=1e-9)
                    and np.allclose(np.imag(net.z0), 0.0, rtol=0.0, atol=1e-9)
                ):
                    net = net.copy()
                    net.renormalize(z0_ohm)
                raw_freqs = np.asarray(net.f, dtype=float)
                raw_s = np.asarray(net.s, dtype=np.complex128)
        elif stage.s_params is not None:
            raw_freqs = stage.s_params.freqs_hz
            raw_s = _renormalize_2port_sparams(stage.s_params.s, float(stage.s_params.z0_ohm), z0_ohm)
        else:
            assert stage.s2p_path is not None
            net = _load_touchstone(stage.s2p_path)
            if not (
                np.allclose(np.real(net.z0), z0_ohm, rtol=0.0, atol=1e-9)
                and np.allclose(np.imag(net.z0), 0.0, rtol=0.0, atol=1e-9)
            ):
                net = net.copy()
                net.renormalize(z0_ohm)
            raw_freqs = np.asarray(net.f, dtype=float)
            raw_s = np.asarray(net.s, dtype=np.complex128)

        if stage.evb_deembedded_thru is not None:
            warnings.append(
                AuditWarning(
                    code="EVB_THRU_DEEMBEDDED",
                    severity=WarningSeverity.INFO,
                    stage_id=stage.id,
                    message=(
                        f"Stage '{stage.id}' uses EVB 2x-thru de-embedded S-parameters "
                        f"({stage.evb_deembedded_thru.name})."
                    ),
                    details={"thru_path": str(stage.evb_deembedded_thru)},
                )
            )

        if np.any(freqs_hz < raw_freqs[0]) or np.any(freqs_hz > raw_freqs[-1]):
            warnings.append(
                AuditWarning(
                    code="OOB_SPARAM_EXTRAPOLATED",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    message=(
                        f"Requested frequencies [{freqs_hz[0]:.3e}, {freqs_hz[-1]:.3e}] Hz "
                        f"extend outside .s2p span [{raw_freqs[0]:.3e}, {raw_freqs[-1]:.3e}] Hz."
                    ),
                    details={
                        "data_f_min_hz": float(raw_freqs[0]),
                        "data_f_max_hz": float(raw_freqs[-1]),
                        "eval_f_min_hz": float(np.min(freqs_hz)),
                        "eval_f_max_hz": float(np.max(freqs_hz)),
                    },
                )
            )

        if stage.gain_delta_db is not None and stage.gain_delta_db != 0.0:
            warnings.append(
                AuditWarning(
                    code="SPARAM_OVERRIDE_APPLIED",
                    severity=WarningSeverity.INFO,
                    stage_id=stage.id,
                    message=(
                        f"Applied typed gain_delta_db={stage.gain_delta_db:+.3f} dB "
                        f"to .s2p-backed stage '{stage.id}'."
                    ),
                    details={"gain_delta_db": stage.gain_delta_db},
                )
            )

        # Apply gain_delta_db, temperature gain drift, and PCB isolation floor across full file span
        eff_raw_s, was_modified = _apply_sparam_modifiers(raw_s, stage, temp_c, conservatism)
        s = _interp_complex_sparams(raw_freqs, eff_raw_s, freqs_hz)

        # Re-enforce PCB isolation floor on interpolated frequencies (nonlinear magnitude floor)
        if conservatism is not None and not stage.is_passive and conservatism.pcb_isolation_floor_db > -200.0:
            iso_lin = 10.0 ** (conservatism.pcb_isolation_floor_db / 20.0)
            s12_mag = np.abs(s[..., 0, 1])
            mask_s12 = s12_mag < iso_lin
            if np.any(mask_s12):
                s = s.copy()
                phase_12 = np.where(s12_mag > 1e-18, s[..., 0, 1] / np.maximum(s12_mag, 1e-18), 1.0 + 0.0j)
                s[..., 0, 1] = np.where(mask_s12, np.maximum(s12_mag, iso_lin) * phase_12, s[..., 0, 1])
                was_modified = True

        if not stage.is_passive:
            # Retain raw .s2p provenance while auditing effective post-override stability across full span + eval grid
            k_raw_arr, _, mu_raw_arr = compute_rollett_k_mu(raw_s)
            raw_k_min = float(np.min(k_raw_arr))
            raw_mu_min = float(np.min(mu_raw_arr))

            combined_freqs = np.concatenate([raw_freqs, freqs_hz])
            combined_s = np.concatenate([eff_raw_s, s], axis=-3)
            stab_warns, eff_k_min, eff_mu_min = _audit_full_span_active_stability(
                stage.id,
                combined_freqs,
                combined_s,
                raw_k_min=raw_k_min,
                raw_mu_min=raw_mu_min,
                post_override=was_modified,
            )
            warnings.extend(stab_warns)
            stability_info["k_min"] = eff_k_min
            stability_info["mu_min"] = eff_mu_min
            stability_info["raw_k_min"] = raw_k_min
            stability_info["raw_mu_min"] = raw_mu_min

        if stage.is_passive and not _has_active_bank_branch(stage):
            s, clamp_warns = enforce_passive_passivity(s, stage.id, freqs_hz, strict_boundary=True)
            warnings.extend(clamp_warns)
        return s, warnings, stability_info

    # 2. Analytical and parametric stages
    worst_vswr_phase = bool(conservatism is not None and conservatism.worst_case_vswr_phase)

    def _passive_phase(vswr_val: float) -> tuple[complex | None, complex | None]:
        if not worst_vswr_phase:
            return None, None
        rm = (vswr_val - 1.0) / (vswr_val + 1.0)
        return complex(rm, 0.0), complex(-rm, 0.0)

    if isinstance(stage, TransmissionLine):
        s = transmission_line_sparams(stage, freqs_hz, z0_ref=z0_ohm, temp_c=temp_c)
    elif isinstance(stage, Filter):
        sb_floor = conservatism.filter_stopband_floor_db if conservatism is not None else None
        s = filter_sparams(stage, freqs_hz, stopband_floor_override_db=sb_floor)
        if worst_vswr_phase and stage.topology == "scalar":
            s11_wc, s22_wc = _passive_phase(stage.vswr)
            s = _scalar_passive_sparams(
                n_freq,
                loss_db=stage.insertion_loss_db,
                vswr=stage.vswr,
                s11_complex=s11_wc,
                s22_complex=s22_wc,
            )
    elif isinstance(stage, BiasTee):
        hp_mag = np.ones_like(freqs_hz)
        if stage.f_low_cutoff_hz > 0.0:
            ratio = stage.f_low_cutoff_hz / freqs_hz
            hp_mag = 1.0 / np.sqrt(1.0 + ratio**4)
        il_lin = 10.0 ** (-stage.insertion_loss_db / 20.0)
        s21_mag = np.maximum(1e-4, il_lin * hp_mag)
        for f0, depth_db, q_val in stage.resonance_notches:
            notch_atten = 1.0 - (1.0 - 10.0 ** (-abs(depth_db) / 20.0)) / (
                1.0 + (q_val * (freqs_hz / f0 - f0 / freqs_hz)) ** 2
            )
            s21_mag = s21_mag * notch_atten
        gamma_pb = (stage.vswr - 1.0) / (stage.vswr + 1.0)
        gamma_sb = np.sqrt(np.maximum(0.0, 1.0 - s21_mag**2))
        s11_mag = np.minimum(gamma_sb, np.maximum(gamma_pb, gamma_sb * (1.0 - hp_mag)))
        s = np.zeros((n_freq, 2, 2), dtype=np.complex128)
        s[..., 0, 0] = s11_mag if worst_vswr_phase else (1j * s11_mag)
        s[..., 1, 1] = -s11_mag if worst_vswr_phase else (1j * s11_mag)
        s[..., 0, 1] = s21_mag
        s[..., 1, 0] = s21_mag
    elif isinstance(stage, SurgeArrestor):
        hp_mag = np.ones_like(freqs_hz)
        if stage.f_low_cutoff_hz > 0.0:
            hp_mag = 1.0 / np.sqrt(1.0 + (stage.f_low_cutoff_hz / freqs_hz) ** 4)
        s21_mag = np.maximum(1e-4, (10.0 ** (-stage.insertion_loss_db / 20.0)) * hp_mag)
        gamma_pb = (stage.vswr - 1.0) / (stage.vswr + 1.0)
        gamma_sb = np.sqrt(np.maximum(0.0, 1.0 - s21_mag**2))
        s11_mag = np.minimum(gamma_sb, np.maximum(gamma_pb, gamma_sb * (1.0 - hp_mag)))
        s = np.zeros((n_freq, 2, 2), dtype=np.complex128)
        s[..., 0, 0] = s11_mag if worst_vswr_phase else (1j * s11_mag)
        s[..., 1, 1] = -s11_mag if worst_vswr_phase else (1j * s11_mag)
        s[..., 0, 1] = s21_mag
        s[..., 1, 0] = s21_mag
    elif isinstance(stage, DSA):
        s11_wc, s22_wc = _passive_phase(stage.vswr)
        s = _scalar_passive_sparams(
            n_freq,
            loss_db=stage.min_loss_db + stage.attenuation_db,
            vswr=stage.vswr,
            s11_complex=s11_wc,
            s22_complex=s22_wc,
        )
    elif isinstance(stage, (Switch, Limiter, Balun)):
        s11_wc, s22_wc = _passive_phase(stage.vswr)
        s = _scalar_passive_sparams(
            n_freq,
            loss_db=stage.insertion_loss_db,
            vswr=stage.vswr,
            s11_complex=s11_wc,
            s22_complex=s22_wc,
        )
    elif isinstance(stage, Coupler):
        s11_wc, s22_wc = _passive_phase(stage.vswr)
        s = _scalar_passive_sparams(
            n_freq,
            loss_db=stage.thru_loss_db,
            vswr=stage.vswr,
            s11_complex=s11_wc,
            s22_complex=s22_wc,
        )
    elif isinstance(stage, SwitchedBank):
        locked_ids = bank_branch_overrides.get(stage.id) if bank_branch_overrides is not None else None
        s, bank_warns = switched_bank_sparams(
            stage,
            freqs_hz,
            z0_ohm=z0_ohm,
            temp_c=temp_c,
            conservatism=conservatism,
            locked_branch_ids=locked_ids,
        )
        warnings.extend(bank_warns)
    elif isinstance(stage, (Multiplier, Divider, Splitter, LOBuffer)):
        raise ValueError(
            f"{type(stage).__name__} '{stage.id}' belongs in an LO tree / mixer LO port, "
            "not inside a linear RF/IF signal segment."
        )
    elif isinstance(stage, LNA):
        delta_db = 0.0 if temp_c is None else stage.gain_tempco_db_per_c * (temp_c - T_REF_C)
        g_eff_db = stage.gain_db + delta_db
        s21_val = 10.0 ** (g_eff_db / 20.0)
        eff_s12_db = (
            max(stage.s12_db, conservatism.pcb_isolation_floor_db)
            if conservatism is not None
            else stage.s12_db
        )
        s12_val = 10.0 ** (eff_s12_db / 20.0)
        r_in_mag = (stage.vswr_in - 1.0) / (stage.vswr_in + 1.0)
        r_out_mag = (stage.vswr_out - 1.0) / (stage.vswr_out + 1.0)
        s11_val = (
            stage.s11_complex
            if stage.s11_complex is not None
            else (complex(-r_in_mag, 0.0) if worst_vswr_phase else complex(r_in_mag, 0.0))
        )
        s22_val = (
            stage.s22_complex
            if stage.s22_complex is not None
            else (complex(-r_out_mag, 0.0) if worst_vswr_phase else complex(r_out_mag, 0.0))
        )
        s = np.zeros((n_freq, 2, 2), dtype=np.complex128)
        s[..., 0, 0] = s11_val
        s[..., 0, 1] = s12_val
        s[..., 1, 0] = s21_val
        s[..., 1, 1] = s22_val

        stab_warns, k_min, mu_min = _audit_full_span_active_stability(stage.id, freqs_hz, s)
        warnings.extend(stab_warns)
        stability_info["k_min"] = k_min
        stability_info["mu_min"] = mu_min
    elif isinstance(stage, Mixer):
        raise ValueError(
            f"Mixer '{stage.id}' cannot be evaluated inside a single-domain linear segment; "
            "use corede.engine.cascade.evaluate_cascade()."
        )
    else:
        raise TypeError(f"Unsupported RFNode type '{type(stage).__name__}' in evaluate_linear_segment.")

    if _has_active_bank_branch(stage):
        stab_warns, k_min, mu_min = _audit_full_span_active_stability(stage.id, freqs_hz, s)
        warnings.extend(stab_warns)
        stability_info.update(k_min=k_min, mu_min=mu_min)
    elif stage.is_passive:
        s, clamp_warns = enforce_passive_passivity(s, stage.id, freqs_hz, strict_boundary=False)
        warnings.extend(clamp_warns)

    return s, warnings, stability_info


def evaluate_linear_segment(
    stages: Sequence[RFNode],
    freqs_hz: np.ndarray,
    *,
    gamma_s: complex | np.ndarray = 0.0,
    gamma_l: complex | np.ndarray = 0.0,
    p_avail_s_w: float | np.ndarray = 1e-3,
    z0_ohm: float = 50.0,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    bank_branch_overrides: Mapping[str, Sequence[str]] | None = None,
    calculate_group_delay: bool = True,
) -> SegmentEvalResult:
    """Evaluate a single-frequency-domain linear RF segment using forward power waves.

    Implements docs/SPEC.md §§5.1–5.2:
    1. Bidirectional reflection sweeps (Gamma_out forward, Gamma_in backward).
    2. Passive passivity clamping (non-fatal) vs active oscillation-hazard halt
       (|Gamma_in| >= 1 or |Gamma_out| >= 1 -> NaN Friis + OSCILLATION_HAZARD).
    3. Available Gain G_A for Friis thermal noise cascades.
    4. Singularity-free forward traveling-wave recurrence (a_k, b_k) — no T-matrix
       inversion and no np.cumprod(G_T_stage) — yielding exact P_del,k and G_T^(0..k-1).
    5. Exact port peak voltage V_port and current I_port with Balun impedance scaling.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    if freqs.ndim != 1 or freqs.size < 1:
        raise ValueError("freqs_hz must be a non-empty 1D array.")

    gs_arr = np.asarray(gamma_s, dtype=np.complex128)
    gl_arr = np.asarray(gamma_l, dtype=np.complex128)
    p_avail_arr = np.asarray(p_avail_s_w, dtype=float)
    if gs_arr.ndim == 0:
        gs_arr = np.broadcast_to(gs_arr, (freqs.size,))
    if gl_arr.ndim == 0:
        gl_arr = np.broadcast_to(gl_arr, (freqs.size,))
    if p_avail_arr.ndim == 0:
        p_avail_arr = np.broadcast_to(p_avail_arr, (freqs.size,))

    # Handle empty segment cleanly (ideal lossless matched thru)
    if len(stages) == 0:
        batch_shape = np.broadcast_shapes(gs_arr.shape, gl_arr.shape, p_avail_arr.shape, (freqs.size,))
        gs_b = np.broadcast_to(gs_arr, batch_shape)
        gl_b = np.broadcast_to(gl_arr, batch_shape)
        pa_b = np.broadcast_to(p_avail_arr, batch_shape)

        s_casc = np.zeros((*batch_shape, 2, 2), dtype=np.complex128)
        s_casc[..., 0, 1] = 1.0
        s_casc[..., 1, 0] = 1.0

        bs = np.sqrt(np.maximum(0.0, pa_b * (1.0 - np.abs(gs_b) ** 2)))
        denom = 1.0 - gs_b * gl_b
        a_load = bs / np.where(np.abs(denom) > 1e-15, denom, 1e-15 + 0.0j)
        b_load = gl_b * a_load
        p_del_load = (np.abs(a_load) ** 2) * (1.0 - np.abs(gl_b) ** 2)
        g_t_tot = p_del_load / np.maximum(pa_b, 1e-30)

        v_load = np.sqrt(2.0 * z0_ohm) * a_load * (1.0 + gl_b)
        i_load = np.sqrt(2.0 / z0_ohm) * a_load * (1.0 - gl_b)

        empty_stage_c = np.empty((0, *batch_shape), dtype=np.complex128)
        empty_stage_f = np.empty((0, *batch_shape), dtype=float)
        return SegmentEvalResult(
            freqs_hz=freqs,
            stage_ids=[],
            s_stages=np.empty((0, *batch_shape, 2, 2), dtype=np.complex128),
            s_casc=s_casc,
            gamma_s_stage=empty_stage_c,
            gamma_out_stage=empty_stage_c,
            gamma_l_stage=empty_stage_c,
            gamma_in_stage=empty_stage_c,
            g_a_stage=empty_stage_f,
            g_a_tot=np.ones(batch_shape, dtype=float),
            a_stage=empty_stage_c,
            b_stage=empty_stage_c,
            a_load=a_load,
            b_load=b_load,
            p_inc_stage=empty_stage_f,
            p_del_stage=empty_stage_f,
            p_del_load=p_del_load,
            g_t_cum_to_stage=empty_stage_f,
            g_t_tot=g_t_tot,
            z_ref_stage=np.empty((0,), dtype=float),
            z_ref_load=z0_ohm,
            v_port_stage=empty_stage_c,
            i_port_stage=empty_stage_c,
            v_port_load=v_load,
            i_port_load=i_load,
            group_delay_s=np.zeros(batch_shape, dtype=float),
            rollett_k_min={},
            mu_min={},
            oscillation_hazard_mask=np.zeros(batch_shape, dtype=bool),
            warnings=[],
            extrapolated_mask=np.zeros((freqs.size,), dtype=bool),
            extrapolated_stages={},
        )

    m_stages = len(stages)
    all_warnings: list[AuditWarning] = []
    rollett_k_min: dict[str, float] = {}
    mu_min: dict[str, float] = {}
    raw_rollett_k_min: dict[str, float] = {}
    raw_mu_min: dict[str, float] = {}
    extrapolated_mask = np.zeros((freqs.size,), dtype=bool)
    extrapolated_stages: dict[str, tuple[float, float]] = {}

    raw_s_list: list[np.ndarray] = []
    z_ref_stage = np.empty((m_stages,), dtype=float)
    z_curr = float(z0_ohm)

    for idx, stage in enumerate(stages):
        z_ref_stage[idx] = z_curr
        # Evaluate stage S-matrix in its local port impedance (balun scales downstream Z_ref)
        s_k, w_k, stab_k = stage_to_sparams(
            stage,
            freqs,
            z0_ohm=z_curr,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=bank_branch_overrides,
        )
        raw_s_list.append(s_k)
        all_warnings.extend(w_k)
        for wk in w_k:
            if wk.code == "OOB_SPARAM_EXTRAPOLATED" and wk.details:
                f_lo = float(wk.details.get("data_f_min_hz", 0.0))
                f_hi = float(wk.details.get("data_f_max_hz", float("inf")))
                extrapolated_mask |= (freqs < f_lo) | (freqs > f_hi)
                extrapolated_stages[wk.stage_id or stage.id] = (f_lo, f_hi)
        if "k_min" in stab_k:
            rollett_k_min[stage.id] = stab_k["k_min"]
            mu_min[stage.id] = stab_k["mu_min"]
        if "raw_k_min" in stab_k:
            raw_rollett_k_min[stage.id] = stab_k["raw_k_min"]
            raw_mu_min[stage.id] = stab_k["raw_mu_min"]
        if isinstance(stage, Balun) and not stage.bypassed:
            z_curr *= stage.impedance_ratio_nz

    z_ref_load = z_curr

    # Determine unified broadcast shape (..., n_freq) across stages and terminations
    s_lead_shapes = [s_k.shape[:-2] for s_k in raw_s_list]
    batch_shape = np.broadcast_shapes(
        gs_arr.shape, gl_arr.shape, p_avail_arr.shape, (freqs.size,), *s_lead_shapes
    )
    gs_b = np.broadcast_to(gs_arr, batch_shape)
    gl_b = np.broadcast_to(gl_arr, batch_shape)
    pa_b = np.broadcast_to(p_avail_arr, batch_shape)

    s_stages = np.stack(
        [np.broadcast_to(s_k, (*batch_shape, 2, 2)) for s_k in raw_s_list],
        axis=0,
    )

    # Track whether segment has any active stage (unbypassed non-passive)
    active_stages = [not st.bypassed and (not st.is_passive or _has_active_bank_branch(st)) for st in stages]
    has_active_stage = any(active_stages)

    # 1. Forward reflection sweep: Gamma_out,k
    gamma_s_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
    gamma_out_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
    osc_mask = np.zeros(batch_shape, dtype=bool)

    gamma_s_curr = gs_b
    for k in range(m_stages):
        gamma_s_stage[k] = gamma_s_curr
        s11 = s_stages[k, ..., 0, 0]
        s12 = s_stages[k, ..., 0, 1]
        s21 = s_stages[k, ..., 1, 0]
        s22 = s_stages[k, ..., 1, 1]
        denom_f = 1.0 - s11 * gamma_s_curr
        sing_f = np.abs(denom_f) <= 1e-15
        safe_denom_f = np.where(~sing_f, denom_f, 1e-15 + 0.0j)
        gamma_out = s22 + (s12 * s21 * gamma_s_curr) / safe_denom_f
        gamma_out_stage[k] = gamma_out

        stage_is_active = active_stages[k]
        if has_active_stage and (stage_is_active or np.any(np.abs(gamma_out) >= 1.0)):
            bad_out = (np.abs(gamma_out) >= 1.0) | sing_f
            if np.any(bad_out):
                osc_mask |= bad_out
                worst_idx = int(np.argmax(np.abs(gamma_out))) % freqs.size
                all_warnings.append(
                    AuditWarning(
                        code="OSCILLATION_HAZARD",
                        severity=WarningSeverity.CRITICAL,
                        stage_id=stages[k].id,
                        freq_hz=float(freqs[worst_idx]),
                        message=(
                            f"Active oscillation hazard at output of stage '{stages[k].id}': "
                            f"max |Gamma_out|={float(np.max(np.abs(gamma_out))):.4f} >= 1.0."
                        ),
                        details={"direction": "output", "max_abs_gamma_out": float(np.max(np.abs(gamma_out)))},
                    )
                )
        gamma_s_curr = gamma_out

    # 2. Backward reflection sweep: Gamma_in,k
    gamma_l_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
    gamma_in_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)

    gamma_l_curr = gl_b
    for k in range(m_stages - 1, -1, -1):
        gamma_l_stage[k] = gamma_l_curr
        s11 = s_stages[k, ..., 0, 0]
        s12 = s_stages[k, ..., 0, 1]
        s21 = s_stages[k, ..., 1, 0]
        s22 = s_stages[k, ..., 1, 1]
        denom_b = 1.0 - s22 * gamma_l_curr
        sing_b = np.abs(denom_b) <= 1e-15
        safe_denom_b = np.where(~sing_b, denom_b, 1e-15 + 0.0j)
        gamma_in = s11 + (s12 * s21 * gamma_l_curr) / safe_denom_b
        gamma_in_stage[k] = gamma_in

        stage_is_active = active_stages[k]
        if has_active_stage and (stage_is_active or np.any(np.abs(gamma_in) >= 1.0)):
            bad_in = (np.abs(gamma_in) >= 1.0) | sing_b
            if np.any(bad_in):
                osc_mask |= bad_in
                worst_idx = int(np.argmax(np.abs(gamma_in))) % freqs.size
                all_warnings.append(
                    AuditWarning(
                        code="OSCILLATION_HAZARD",
                        severity=WarningSeverity.CRITICAL,
                        stage_id=stages[k].id,
                        freq_hz=float(freqs[worst_idx]),
                        message=(
                            f"Active oscillation hazard at input of stage '{stages[k].id}': "
                            f"max |Gamma_in|={float(np.max(np.abs(gamma_in))):.4f} >= 1.0."
                        ),
                        details={"direction": "input", "max_abs_gamma_in": float(np.max(np.abs(gamma_in)))},
                    )
                )
        gamma_l_curr = gamma_in

    # 3. Available Gain G_A,k (Friis exclusively), halted to NaN on oscillation_hazard_mask
    g_a_stage = np.empty((m_stages, *batch_shape), dtype=float)
    for k in range(m_stages):
        s11 = s_stages[k, ..., 0, 0]
        s21 = s_stages[k, ..., 1, 0]
        gs_k = gamma_s_stage[k]
        gout_k = gamma_out_stage[k]

        num = (np.abs(s21) ** 2) * (1.0 - np.abs(gs_k) ** 2)
        den = (np.abs(1.0 - s11 * gs_k) ** 2) * (1.0 - np.abs(gout_k) ** 2)

        zero_s21 = np.abs(s21) == 0.0
        safe_den = np.where(np.abs(den) > 1e-30, den, 1.0)
        ga_k = np.where(zero_s21 & (~osc_mask), 0.0, num / safe_den)
        ga_k = np.where(osc_mask | (np.abs(den) <= 1e-30), np.nan, ga_k)
        g_a_stage[k] = ga_k

    g_a_tot = np.prod(g_a_stage, axis=0)

    # 4. Singularity-free forward traveling-wave recurrence (a_k, b_k)
    a_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
    b_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)

    bs = np.sqrt(np.maximum(0.0, pa_b * (1.0 - np.abs(gs_b) ** 2)))
    d0 = 1.0 - gs_b * gamma_in_stage[0]
    a_curr = bs / np.where(np.abs(d0) > 1e-15, d0, 1e-15 + 0.0j)

    for k in range(m_stages):
        a_stage[k] = a_curr
        b_stage[k] = gamma_in_stage[k] * a_curr
        gamma_next = gamma_in_stage[k + 1] if (k + 1) < m_stages else gl_b
        s21 = s_stages[k, ..., 1, 0]
        s22 = s_stages[k, ..., 1, 1]
        dk = 1.0 - s22 * gamma_next
        a_curr = (s21 / np.where(np.abs(dk) > 1e-15, dk, 1e-15 + 0.0j)) * a_curr

    a_load = a_curr
    b_load = gl_b * a_load

    p_inc_stage = np.abs(a_stage) ** 2
    p_del_stage = p_inc_stage * (1.0 - np.abs(gamma_in_stage) ** 2)
    p_del_load = (np.abs(a_load) ** 2) * (1.0 - np.abs(gl_b) ** 2)

    pa_safe = np.maximum(pa_b, 1e-30)
    g_t_cum_to_stage = p_del_stage / pa_safe[None, ...]
    g_t_tot = p_del_load / pa_safe

    # 5. Port peak voltage V_port and current I_port (with Balun impedance scaling)
    z_shape = (m_stages,) + (1,) * len(batch_shape)
    z_b = z_ref_stage.reshape(z_shape)
    v_port_stage = np.sqrt(2.0 * z_b) * a_stage * (1.0 + gamma_in_stage)
    i_port_stage = np.sqrt(2.0 / z_b) * a_stage * (1.0 - gamma_in_stage)

    v_port_load = np.sqrt(2.0 * z_ref_load) * a_load * (1.0 + gl_b)
    i_port_load = np.sqrt(2.0 / z_ref_load) * a_load * (1.0 - gl_b)

    # 6. Cascaded 2-port S-matrix via Redheffer star product & group delay
    s_casc = s_stages[0].copy()
    for k in range(1, m_stages):
        s_casc = redheffer_star(s_casc, s_stages[k])

    analytic = all(
        not st.s_params and not st.s2p_path and not st.state_s2p_paths and not isinstance(st, SwitchedBank)
        for st in stages
    )
    line_delays = [
        st.length_m / (C_LIGHT * st.velocity_factor)
        * (1.0 + st.phase_tempco_ppm_per_c * 1e-6 * (0.0 if temp_c is None else temp_c - T_REF_C))
        for st in stages if isinstance(st, TransmissionLine) and not st.bypassed
    ]
    matched_lines = analytic and all(
        st.bypassed or (isinstance(st, TransmissionLine) and st.z0_line_ohm == z_ref_stage[k])
        for k, st in enumerate(stages)
    )
    phase_undersampled = bool(
        line_delays and freqs.size > 1
        and np.max(np.abs(np.diff(freqs))) * abs(sum(line_delays)) >= 0.5
    )
    if not calculate_group_delay:
        group_delay_s = np.zeros(batch_shape, dtype=float)
    elif matched_lines:
        group_delay_s = np.full(batch_shape, sum(line_delays))
    elif analytic and (freqs.size == 1 or phase_undersampled):
        df = np.maximum(freqs * 1e-6, np.spacing(freqs) * 16)
        local = evaluate_linear_segment(
            stages, np.concatenate((freqs - df, freqs + df)), z0_ohm=z0_ohm,
            temp_c=temp_c, conservatism=conservatism, calculate_group_delay=False,
        )
        pair = local.s_casc[..., 1, 0]
        left, right = np.split(pair, 2, axis=-1)
        derivative = -np.angle(right * np.conj(left)) / (4.0 * np.pi * df)
        group_delay_s = np.broadcast_to(derivative, batch_shape)
    elif freqs.size >= 2 and (np.all(np.diff(freqs) > 0.0) or np.all(np.diff(freqs) < 0.0)):
        phase = np.unwrap(np.angle(s_casc[..., 1, 0]), axis=-1)
        group_delay_s = -np.gradient(phase, freqs, axis=-1) / (2.0 * np.pi)
        if phase_undersampled:
            all_warnings.append(AuditWarning(
                code="GROUP_DELAY_PHASE_UNDERSAMPLED", severity=WarningSeverity.WARNING,
                message="The frequency spacing cannot resolve the known transmission-line phase advance.",
            ))
    else:
        group_delay_s = np.full(batch_shape, np.nan)
    if calculate_group_delay:
        group_delay_s = np.where(np.abs(s_casc[..., 1, 0]) > 1e-15, group_delay_s, np.nan)
        if np.any(~np.isfinite(group_delay_s)):
            all_warnings.append(AuditWarning(
                code="GROUP_DELAY_UNAVAILABLE", severity=WarningSeverity.INFO,
                message="Group delay requires a resolvable transmission phase; some samples have no derivative.",
            ))

    return SegmentEvalResult(
        freqs_hz=freqs,
        stage_ids=[st.id for st in stages],
        s_stages=s_stages,
        s_casc=s_casc,
        gamma_s_stage=gamma_s_stage,
        gamma_out_stage=gamma_out_stage,
        gamma_l_stage=gamma_l_stage,
        gamma_in_stage=gamma_in_stage,
        g_a_stage=g_a_stage,
        g_a_tot=g_a_tot,
        a_stage=a_stage,
        b_stage=b_stage,
        a_load=a_load,
        b_load=b_load,
        p_inc_stage=p_inc_stage,
        p_del_stage=p_del_stage,
        p_del_load=p_del_load,
        g_t_cum_to_stage=g_t_cum_to_stage,
        g_t_tot=g_t_tot,
        z_ref_stage=z_ref_stage,
        z_ref_load=z_ref_load,
        v_port_stage=v_port_stage,
        i_port_stage=i_port_stage,
        v_port_load=v_port_load,
        i_port_load=i_port_load,
        group_delay_s=group_delay_s,
        rollett_k_min=rollett_k_min,
        mu_min=mu_min,
        oscillation_hazard_mask=osc_mask,
        warnings=all_warnings,
        raw_rollett_k_min=raw_rollett_k_min,
        raw_mu_min=raw_mu_min,
        extrapolated_mask=extrapolated_mask,
        extrapolated_stages=extrapolated_stages,
        bank_branch_overrides=bank_branch_overrides or {},
    )


def aggregate_multitone_port_stress(
    v_tones: np.ndarray,
    i_tones: np.ndarray,
    p_del_tones: np.ndarray,
    *,
    axis: int = 0,
) -> MultiToneStress:
    """Compute coherent peak V/I, RMS current, and aggregate CW thermal power.

    docs/SPEC.md §5.2:
        |V_peak,multi| = sum_i |V_port(f_i)|
        |I_peak,multi| = sum_i |I_port(f_i)|
        I_RMS,multi    = sqrt(0.5 * sum_i |I_port(f_i)|^2)
        P_CW,total     = sum_i P_del(f_i)
    """
    v_mag = np.abs(v_tones)
    i_mag = np.abs(i_tones)
    return MultiToneStress(
        v_peak_multi_v=np.sum(v_mag, axis=axis),
        i_peak_multi_a=np.sum(i_mag, axis=axis),
        i_rms_multi_a=np.sqrt(0.5 * np.sum(i_mag**2, axis=axis)),
        p_cw_total_w=np.sum(p_del_tones, axis=axis),
    )
