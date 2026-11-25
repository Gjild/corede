---
trigger: glob
globs: "src/corede/engine/*.py, tests/*.py"
description: "Non-negotiable RF cascade physics, S-parameter wave conventions, noise figure, IIP3/IIP2, and verification invariants for corede."
---

# RF Physics Invariants (`src/corede/engine/` & `tests/`)

Cite the exact reference equation (SPEC_v10 Section 3.3.1, Pozar, Egan, Bosma, ADI MT-001/MT-003) in the docstring of every physics kernel function.

## S-Parameters, Waves & Stability (`src/corede/engine/sparam.py`)
1. **Single-Domain Stateless Kernel:** `evaluate_linear_segment(stages, freqs_hz)` operates strictly within one frequency domain on broadcast-agnostic `(..., n_freq)` NumPy arrays with zero Python loops over frequency.
2. **No $T$-Matrix Inversion:** Propagate complex power waves strictly via the singularity-free forward recurrence:
   - $b_s = \sqrt{P_{\text{avail},S}(1 - |\Gamma_{S,1}|^2)}$
   - $a_1 = b_s / (1 - \Gamma_{S,1}\Gamma_{\text{in},1})$, $a_{k+1} = \frac{S_{21,k}}{1 - S_{22,k}\Gamma_{\text{in},k+1}} a_k$, $b_k = \Gamma_{\text{in},k} a_k$.
3. **Strict Gain Separation — No `np.cumprod(G_T_stage)`:**
   - Use **Available Gain ($G_{A,k}$)** exclusively for Friis thermal noise cascades.
   - Compute delivered power and cumulative transducer gain strictly from waves: $P_{\text{del},k} = |a_k|^2(1 - |\Gamma_{\text{in},k}|^2)$ and $G_T^{(0..k-1)} = P_{\text{del},k} / P_{\text{avail},S}$.
4. **Passive Clamping vs. Active Stability:**
   - On **passive** stages, if $\sigma_{\max}(S(f)) > 1 - \epsilon$, clamp to $1 - \epsilon$ and emit `PASSIVE_SPARAM_PASSIVITY_CLAMPED` (non-fatal).
   - On **active** stages, audit Rollett $K/\mu$ across the entire `.s2p` frequency span (`CONDITIONAL_INSTABILITY_OOB` if $K < 1$ anywhere) and **halt Friis** at any frequency where $|\Gamma_{\text{in},k}| \ge 1$ or $|\Gamma_{\text{out},k}| \ge 1$, emitting `OSCILLATION_HAZARD`. Never silently clamp active reflections.

## Multi-Domain Cascade, Noise & Linearity (`src/corede/engine/cascade.py`)
5. **Explicit Mixer Wave Handoff:** Launch the downstream IF segment from available power $P_{\text{avail,IF}} = P_{\text{avail},S} G_{A,\text{RF-up}} G_{c,A}(\Gamma_{S,\text{mix}})$ with $\Gamma_{S,\text{IF}} = S_{22,\text{mix,IF}}$. Never multiply RF and IF segment $G_T$ directly.
6. **Dual-Pass Noise & Zero Mixer Double-Counting:**
   - Pass 1 ($T_{\text{in}} \equiv 290\text{ K}$) computes IEEE $F_{\text{rx}}$; Pass 2 ($T_{\text{in}}(f) = T_{\text{ant}}(f)$) computes operating $T_{\text{sys}}$.
   - Enforce explicit `nf_spec_type: "ssb" | "dsb"` on mixers, scale passive mixer noise by $T_{\text{phys}}/T_0$, and assert $T_{\text{mix,equiv}} \ge 0$ (`MIXER_NF_SPEC_INCONSISTENT`).
7. **$50\,\Omega$-Consistent $IIP_3 / IIP_2$ Referral (Coherent Default):**
   - Standard COTS $50\,\Omega$ $IIP_{3,50}$ / $IIP_{2,50}$ is referenced to incident $50\,\Omega$ available power. Refer via incident wave ($|a_k|^2/P_{\text{avail},S}$) or convert to delivered power $IIP_{3,\text{del},k} = IIP_{3,50,k}(1 - |S_{11,k}|^2)$ before applying $G_T^{(0..k-1)}$ so a standalone mismatched LNA in $50\,\Omega$ reproduces its exact datasheet $IIP_3$.
   - Default to **coherent** summation for narrowband two-tone $IIP_3$; maintain distinct coherent/incoherent exponents for $IIP_2$ vs. $IIP_3$. Emit `HIGH_VSWR_LINEARITY_UNCERTAINTY` when $|\Gamma_{\text{in},k}| > 0.5$ on an active stage.
8. **Closed-Sum Attribution:**
   - `NF Contrib %` (including Image-Band Folded Noise on superhets), `T_sys Contrib %` (including External Antenna $T_{\text{ant}}$), and mode-consistent `IIP3 Contrib %` must each sum strictly to $100\%$.
9. **Zero Silent Fallbacks & `.s2p` Override Safety:**
   - Emit structured `AuditWarning`s whenever a boundary, fallback, or uncertainty condition triggers.
   - On `.s2p`-backed nodes (`SPARAM` / `EVB_MEASURED`), forbid silent scalar `gain_db` overwrites; scale $S_{21}(f)$ only via typed `gain_delta_db` (emitting `SPARAM_OVERRIDE_APPLIED` and preserving passivity on passive stages).