# Critical review of corede, Phases 1–4

**Reviewed revision** `7418c7f`, with the working-tree files present on 2026-11-25. **Disposition** — withhold physics and design-review sign-off. The segment solver passes independent checks on matched and mismatched networks. Several downstream paths can nevertheless produce a favorable engineering decision from an invalid frequency, the wrong measurement plane, or a previous design.

**Verification** — `uv run --locked pytest -v` passed **67 tests in 36.65 s, zero skips**. Separate numerical probes below used the same locked environment. The initial sandboxed dependency fetch failed at DNS. With approved network access, uv rebuilt the local environment and the suite completed. This review adds one document. It changes no engine, test, fixture, or manifest.

## 1. RF Physics & Mathematical Correctness (Adversarial Audit)

### Segment boundaries, gain, stability, noise and linearity

| Contract | Implementation and evidence | Conclusion |
|---|---|---|
| Single-domain propagation, §3.3.1 equations 1–2 | `evaluate_linear_segment` carries source reflection forward, load reflection backward, and complex incident waves forward. The first launch uses antenna reflection. Delivered power is calculated from the incident wave and the loaded reflection, then divided by the original source available power. The cascade's cumulative products consume available gain. | The reviewed segment path contains neither a product of stage transducer gains nor a transfer-matrix inverse. The independent scikit-rf cascade, standing-wave voltage, broadcast and Balun tests pass. The inverse fixture in de-embedding is a separate operation. |
| Mixer handoff | `split_domain_segments` splits on unbypassed mixers. For one and two mixers the next launch uses upstream available gain, source-dependent conversion gain, and mixer IF reflection. Empty segments have a thru solution. | Nominal handoff follows the specified power-wave convention. The IF impedance reference can still be wrong after an upstream Balun, as shown below. |
| IEEE and operating noise, equations 3–4 | `_propagate_segment_noise` and the one- and two-mixer branches evaluate 290 K and operating temperatures separately. The dual-superhet constructs four distinct RF leaves. `_mixer_equiv_noise_temp` handles SSB/DSB, passive physical temperature, and negative intrinsic temperature. | Symbolic mixed-temperature, four-leaf and closed-sum tests pass. There is an image-only hazard propagation defect. Also, `Mixer.nf_spec_type` defaults to SSB, so omission satisfies construction despite the rule requiring an explicit selection. |
| Phase and group delay, equation 5 | `_stitch_mixer_phase_and_delay` conjugates the upstream complex response for high-side difference conversion, uses the non-inverted response for low-side difference conversion, and adds physical delays. | The high-side tests pass. A nonempty single-frequency segment reports zero derivative-based delay. Repeated frequencies can reach `np.gradient` without a distinct-coordinate check. Treat unavailable delay explicitly when the sampling grid cannot determine it. |
| Linearity and attribution, equation 6 | `_compute_linearity_cascade` converts the 50 Ω power intercept by the isolated input mismatch before referral. Coherent IIP3 sums inverse powers. Incoherent IIP3 uses their root-sum-square. The two IIP2 modes have distinct exponents. | Standalone mismatched-stage identity and NF, operating-temperature and IIP3 attribution tests pass for the covered, defined totals. Closure alone cannot detect a contribution calculated at the wrong frequency. A zero total contribution has no defined percentage breakdown. |

Sources: [specification §3.3.1](../SPEC_v10.md#331-canonical-core-physics-equations-zero-ambiguity-implementation-contract), [physics rules](../../.agents/rules/rf-physics-invariants.md), [segment solver](../../engine/sparam.py), [cascade](../../engine/cascade.py), [cross-validation](../../tests/test_cross_validation.py), [invariants](../../tests/test_invariants.py).

**A hazardous band can pass Monte Carlo yield.** A two-frequency unilateral LNA had real `S21=2`, zero reverse transfer and output reflection, and `S11=[1.1, 0.1]`. Four zero-tolerance trials with a 30 dB upper NF limit returned **100% overall yield**. Each trial contained one hazardous frequency. The segment flags that point, but the band reduction uses `nanmax` or `nanmin` and consumes the surviving point. There is a second failure in linearity. Setting both input reflections to 1.1 gave a true hazard mask at both points and **positive-infinite IIP3** at both. A NaN denominator fails the positive-denominator test and takes the same branch as an ideal zero distortion contribution. Preserve invalidity through the band decision, distinguish missing or inapplicable distortion data from ideal performance, and report the invalid-trial count. [Monte Carlo reduction, lines 870–910](../../engine/montecarlo.py), [linearity reduction and hazard caller, lines 644–692 and 1772–1796](../../engine/cascade.py).

**The dual-superhet can lose an image-only critical warning.** With 8.5 GHz signal, high-side 10 GHz LO1 and low-side 1 GHz LO2, the four leaves were 8.5, 11.5, 9.5 and 10.5 GHz. A unilateral input LNA had `S21=2` and zero reflections except `S11=1.1` at 9.5 GHz. The public result returned **NaN NF, a false oscillation mask, and only a conditional-instability warning**. The union omits the second mixer's image IF segment and its RF descendants. Warnings from those evaluations are also discarded. Merge diagnostics and masks from each physically valid leaf, with its local frequency and stage. Test each leaf independently and exclude placeholder frequencies used for unavailable images. [Dual-image evaluation and mask, lines 1404–1457](../../engine/cascade.py).

**An IF-stage EVB IIP3 table is looked up at antenna RF.** A matched −7 dB mixer, 1 GHz LO and 1.2/1.3 GHz input feed a 200/300 MHz amplifier. The mixer intercept was disabled to isolate the amplifier. A table with 0 dBm at both IF points and 30 dBm at both RF points returned **37 dBm** at the receiver input. A scalar 0 dBm amplifier returned the expected **7 dBm**. Interpolation in watts is correct. The caller supplies the RF grid for every stage. The Monte Carlo linearity path repeats this lookup. Pass stage-local frequency coordinates in chain order and test separately for RF, IF1 and IF2 tables. [Nominal lookup and caller, lines 635–638 and 1782–1790](../../engine/cascade.py), [batched lookup, line 364](../../engine/montecarlo.py).

**Reference impedance is lost in two paths.** An inline 100 Ω two-port with zero input reflection and `S21=0.5` evaluated at 50 Ω returned **S11 = 0**. Renormalizing the same matrix with scikit-rf gave **S11 = 1/3**. File-backed data can take a renormalization branch, while inline data goes directly to interpolation. This also affects inline results returned by de-embedding. Separately, a 2:1 impedance-ratio Balun followed by a default mixer yielded segment load references **[100, 100] Ω**. The IF launch inherited the upstream reference despite the reset in §3.3.1. Voltage stress and complex-load mismatch can therefore be wrong even when a gain-only test passes. Normalize inline and file-backed data consistently, inspect both ports, and establish the IF reference from the mixer-port convention. [S-parameter resolution, lines 719–748](../../engine/sparam.py), [IF launch, lines 1159–1168 and 1369–1399](../../engine/cascade.py).

**The active stability audit describes the original part after a gain override.** For real `S11=S22=0, S12=0.05, S21=2`, a +22 dB gain delta returned stored minima **K = 5.05 and μ = 10**. Recomputing μ on the matrix actually used gave **0.79433**. The only warning was the override notice. Raw full-span auditing works and should remain available as measurement provenance. Apply the active gain, temperature and isolation assumptions across the file span before producing the effective-design stability summary. Test a stability crossing that occurs outside the selected operating grid. [Full-span audit and subsequent modifications, lines 778–823](../../engine/sparam.py).

**Passive repair has three inconsistent thresholds.** A diagonal matrix with largest singular value exactly 1 remained at 1 with no warning. At `1 + 1e-10` it was reduced to `0.999999999999` with **no warning**. The outer check, repair condition, and warning condition use different inequalities. A perfect reflector can consequently reach a zero available-gain denominator without the specified passive-boundary diagnostic. Use one explicit contract for measured passive S data and test the lossless boundary, tiny overshoots and ordinary VNA overshoots. [Passivity and available-gain denominator, lines 412–454 and 1191–1203](../../engine/sparam.py).

**The antenna environment model embeds an undocumented extrapolation.** The MHz log laws and their linear-power sum are visible in `Antenna.noise_temp_k`. The function also floors frequency at 0.1 MHz and output temperature at 50 K across the entire receiver tuning range. A high-frequency value pegged at that floor carries no indication of its origin. The ITU category curves have stated frequency ranges. Surface the applicable range, selected extrapolation and floor in operating-noise outputs. IEEE 290 K and user-specified temperatures already have separate paths. [Antenna model, lines 380–406](../../engine/models.py), [ITU-R P.372, outdoor noise curves and range description](https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.372-14-201908-S%21%21PDF-E.pdf).

### Budgets, component data and statistical analysis

- **Multi-band feasibility depends on dictionary order.** `_compute_feasible_mask` selects the first budget band and interpolates it across the complete sweep. Outside that band, interpolation extends endpoint requirements. It also substitutes a 100 dB limit for a NaN NF budget in mixed-validity bands. A second band's requirements can disappear. Select the applicable band by frequency or explicit ID, preserve infeasible points, and test that reversing band insertion order preserves the answer. [Comparison and sweeps, lines 620–657](../../engine/compare.py), [band-indexed budget construction](../../engine/budget.py).
- **DC feasibility disagrees with the rail rollup.** A stage with zero scalar DC draw and a 5 V, 200 mA rail gave **0 W** through the comparison helper and **1 W** through the rollup. A/B deltas and both sweep types call the scalar helper. Delegate to `Chain.total_dc_power_w` with an explicit load/input-power convention. The rail aggregator already accounts for efficiency, channel count, limits and unassigned scalar loads. It also accepts two voltages sharing a rail name and displays the first voltage. Validate that case separately. [DC comparison, lines 168, 556, 752 and 884](../../engine/compare.py), [rollup](../../engine/budget.py), [chain power convention](../../engine/models.py).
- **Monte Carlo moments are computed in linear units.** Per-trial values and cross-corner envelopes are linear before mean, sample standard deviation and percentiles. The displayed dB spread is the upper-side displacement from the linear mean to mean plus one linear standard deviation. Label it accordingly. Existing zero-tolerance tests cover three topologies. They do not establish valid yield under partial failure, and agreement of two implementations sharing the same RF-grid lookup cannot validate the IF intercept.
- **Worst-corner totals can disagree with their own breakdown.** `_combine_worst_case_cascade` takes extrema for headline metrics but copies stage powers, cumulative NF, attribution percentages and segment results from the first corner. Even a 100% contribution sum can describe a different temperature than the headline. Keep the source corner alongside each envelope metric and use its stage data when displaying its breakdown. [Corner combination, lines 842–946](../../engine/cascade.py).
- **One OAT target fails on an ordinary vector.** Two frequency points and `run_oat_tornado(..., target_metric="AOA")` raise NumPy's ambiguous-truth-value error. The expression tests an array with Python `or`. On the scalar path the nominal value is delay in ns while the declared unit is degrees. Keep the output unavailable until the nominal and perturbed quantities have the same physical units. [OAT extraction, lines 974–1003](../../engine/montecarlo.py).
- **Touchstone Rₙ units work on the locked examples, but valid sparse noise records break import.** Both fixtures returned **18 Ω at 1 GHz**. The v1 branch multiplies normalized resistance by reference impedance and v2 consumes ohms directly. Retaining just the first and last noise rows of the v2 file in a temporary copy, with its declared count updated to two, caused `inspect_s2p` to raise a broadcasting error comparing **(2,) and (6,)**. Compare SI quantities on common frequency coordinates. Include grids of equal length but different frequencies as well. [Importer, lines 93–136](../../tools/import_s2p.py), [engine reader](../../engine/sparam.py).
- **Import can assign unsupported component ratings.** Without nonlinear data the noninteractive LNA builder writes 15 dBm IIP3, 45 dBm IIP2, 5 dBm P1dB and a 20 dBm maximum CW rating. Those fields enter budgets under S-parameter fidelity. Directory import emits `state_s2p_map`, whereas the solver reads `state_s2p_paths`. Preserve missing ratings or require data for a requested calculation. Round-trip a directory with distinct active/bypass files into a separate YAML directory and evaluate both states. [Builder and directory CLI, lines 277–299 and 445–458](../../tools/import_s2p.py), [state selection](../../engine/sparam.py).
- **Fixture removal works on the supplied symmetric example.** `deembed_2x_thru` returned the intrinsic DUT with maximum absolute complex S error **9.78 × 10⁻¹⁵** in a separate run. It takes per-frequency ABCD square roots and cascades inverse half-fixtures. The existing test verifies all four complex entries. Low-transmission or ill-conditioned thru data, unequal port references and unsupported asymmetric fixture geometries still need explicit applicability checks before a measured overlay earns a successful de-embedding status. [De-embedding, lines 131–185](../../engine/parts.py), [recovery test](../../tests/test_phase4.py).
- **Provenance differs between optional features.** Noise-regrowth and several device plugin fields have explicit inactive paths. A missing mixer spur table emits an estimation warning, but a *partial* table silently borrows missing entries while setting the product's estimate flag from whether the whole table is absent. Two bundled LNA Touchstone files identify themselves as synthetic. Their file-backed fidelity alone cannot establish vendor or bench provenance. Track estimates per entry and carry source provenance into the report. [Spur lookup and record, lines 194–215, 262–264 and 314](../../engine/spurs.py), [wideband part](../../parts/cots/lna_wb_2_18g.s2p), [IF driver](../../parts/cots/lna_if_driver.s2p).

### Co-site and multi-channel verification

The following conclusions concern the implemented numerical checks and the strength of their evidence. The review used repository fixtures and analytical references. Hardware survivability, field direction-finding accuracy and operational detection performance remain unverified.

| Area | Evidence and limits |
|---|---|
| Reciprocal mixing and leakage | The code includes a signal/image mixer kernel, a folded sampling-clock kernel with a finite periodic sum, and a separate intrinsic jitter term. The tests compare a power-law integral against an analytical value, check white jitter equivalence and exercise an aliased co-channel case. These cases establish selected normalizations. They do not give a general error bound over arbitrary masks, alias truncations or measured filter skirts. |
| Numerical integration | The log-offset integration changes variables and splits at supplied breakpoints. With zero guard, a unit integrand over [0, 1,000,000] centered at 500,000 integrated to **999,998**, despite having no singularity. Its offset floor omits a central interval proportional to the full span. Document the excluded interval or account for it and test the constant-integrand identity as well as the existing steep-skirt cases. |
| Multi-tone, chirp and POI | The port-stress helper separately aggregates coherent peak voltage and RMS current. Tests exercise standing-wave stress, harmonic scaling, a chirp crossing duration and sweep period. The POI assertion for that case is a lower bound. It cannot verify an exact blind fraction or establish handling of overlapping intervals. |
| Coherence, calibration and timing | Tests exercise signed LO-path delay cancellation, independent RF coax slope, clock-skew scaling, CalTree directivity bias, time-multiplex and independent-AGC warnings, separate receiver/manifold/heading outputs, a PLL-bandwidth sweep and a TDOA clock floor. Some assertions check warning presence, monotonicity or a bound. The suite provides less independent evidence for the complete combined time-multiplex and target-emitter decorrelation outputs than for the individual clock and calibration identities. |

Sources: [co-site implementation](../../engine/cosite.py), [multi-tone helper](../../engine/sparam.py), [coherence and timing](../../engine/coherence.py), [Phase 3 numerical assertions](../../tests/test_phase3.py), [preset inputs](../../designs/presets/cosite_coherence.py).

## 2. Software Architecture, Boundaries & Maintainability

The AST import checks passed for every Python file under `engine/` and `render/`. A source scan found no Infozahyst, Unwave or MITS-specific receiver implementation in the engine. Domain examples live under `designs/presets/`. Native insertion, replacement and bypass helpers preserve chain validation. `RFNode.model_copy` checks protected scalar fields for S-backed stages and revalidates the updated node. Integration tests exercise rejection of an unsafe gain overwrite and application of the typed delta. [Models and mutations](../../engine/models.py), [integration tests](../../tests/test_integration.py).

The main maintenance cost is **multiple implementations of the same receiver**. The deterministic cascade and Monte Carlo evaluator each implement separate zero-, one- and two-mixer branches, frequency mappings, image paths, hazard aggregation and linearity referral. The interactive ladder reconstructs stage thermal noise again. Share the domain-local grid, reference impedance, validity mask and stage results between these callers. The existing batched segment interface already supports a trial axis. Preserve the independent scikit-rf and symbolic references during consolidation. [Deterministic evaluator](../../engine/cascade.py), [batched evaluator](../../engine/montecarlo.py), [ladder](../../render/plots.py).

The UI delegates RF kernels to the engine. The log conversion in the stage card is a display conversion. The larger boundary issue is that `WorkbenchState.recompute` creates LO and array scenarios and runs analysis across tabs on ordinary display changes. The default state's first recomputation took **2.48 s** on this machine. Frequency selection alone calls the same refresh path. Distinguish selection changes from numerical input changes and recompute only the affected result. This also gives cached result validity a clear owner. [State and refresh callbacks, lines 213–430, 808 and 1198](../../ui/app.py).

## 3. Visualization, UI & Report Quality

**A downloaded report can mix two designs with the same name.** In the default workbench state, increasing RBW tenfold and calling `recompute()` retained the identical Monte Carlo object. The current worst MDS was **−123.10 dBm**, while its cached Monte Carlo nominal was **−133.10 dBm**. Both OAT and MC caches key on chain name. The export passes those cached results together with the new cascade. The main A/B computation also receives selected temperature and linearity settings without the full conservatism configuration subsequently printed in the report. Invalidate on numerical inputs, reject mismatched precomputed results at export, and test a same-name edit followed directly by download. [Cache and export, lines 213–228, 379–395 and 1763–1776](../../ui/app.py).

**The standalone report builds requirement limits after running Monte Carlo.** Supplying the sub-6 requirement spec without a separate limits dictionary produced an MDS row with a **PASS** badge, a dash for yield, and a nominal margin labeled in **dBm**. A power-level difference belongs in dB. The current badge tests the nominal value even when the adjacent column contains a worst-three-sigma value. Derive limits before the run, state the basis of each status, and display the achieved yield for the same limits. [Report construction and matrix, lines 198–209 and 285–313](../../render/report.py).

- **Tables and plots.** The stage table escapes cell data on HTML export. All 14 public plot builders route through the shared layout setting `uirevision="constant"`, including the level ladder and the Tornado plot that subsequently updates its layout. The ladder uses wave-derived cumulative delivered gain for signal and blocker traces and carries the final load as a distinct point. Its intercept markers read scalar stage ratings, so a measured frequency-dependent intercept can disagree with the marker even after the engine lookup is fixed. Share the evaluated, stage-local markers with the engine. [Tables](../../render/tables.py), [ladder and layout, lines 42–152](../../render/plots.py).
- **Diagrams and interaction.** Both SVG modules use autoescaped Jinja templates. Deterministic-render tests pass. The workbench uses native stage cards, updates existing Plotly elements and exposes copyable Python overrides. UI import and state recomputation were exercised. Browser clipboard permissions, zoom persistence after a real drag, and every callback were outside the executed tests. [Chain SVG](../../render/diagram.py), [system SVG](../../render/system_diagram.py), [UI rules](../../.agents/rules/ui-nicegui.md).
- **Offline and print output.** Standalone generation on a one-LNA chain returned 11,276 characters of HTML with embedded styles and inline diagrams. The report defines a landscape page and print stylesheet. The print ladder contains only signal and blocker traces, while the interactive version also exposes noise and intercepts. A broad exception silently substitutes the simpler chain SVG if the system schematic fails. Surface a degraded-export notice. Browser pagination, long tables and physical PDF output were not visually verified. [Report SVG and print styling](../../render/report.py).

## 4. Verification & Test Suite Integrity

| Check | Observed result |
|---|---|
| Working-tree manifest | `sha256sum -c tests/fixture_hashes.sha256` passed for **all five** fixtures. |
| Benchmark assertions and history | The benchmark file had no working-tree diff. Local path history shows the benchmark, fixtures and manifest entered at `00c67a6`, with no later committed edits through `7418c7f`. The numeric benchmark retains the strict **<0.05 dB** comparisons. Local Git history cannot authenticate authorship before that baseline. |
| Dirty-file investigation | `git ls-files --eol` reports LF index and CRLF working tree for all five fixtures and the manifest. Ignoring end-of-line whitespace removes the fixture diffs. No numerical fixture edit or relaxed assertion was identified. |
| Committed-byte reproducibility | Hashing each `git show HEAD:tests/fixtures/<file>` blob directly produced **five mismatches** with the recorded digests. A checkout that emits the stored LF bytes cannot pass the raw-byte gate. The successful local run depends on line endings. |
| Mathematical oracles | scikit-rf cascade and de-embedding comparisons, the uniform-temperature passive identity, SymPy mixed-temperature and four-leaf examples, and Hypothesis invariants passed. The five fixtures cover a narrow family of examples. In particular, the two full-noise fixtures use coincident S/noise frequency grids. |

The fixture lock should reproduce the existing verified bytes on a clean Linux and Windows checkout. Establish a path-specific checkout policy, then verify the actual checked-out files against the existing digests in both environments. A new regression outside the immutable suite can also require the exact five-file inventory. The locked test currently accepts a manifest with at least four entries. [Immutable benchmark](../../tests/test_physics_benchmarks.py), [manifest](../../tests/fixture_hashes.sha256).

**Regression coverage with the highest return** is cross-boundary. Inject one bad frequency among good ones and trace it from stage warnings to yield and report. Put an intercept step between RF and IF and compare against the local scalar oracle. Compare the same two-port as inline data and as a Touchstone file at a different reference impedance. Supply disjoint budget bands in both insertion orders. Change RBW with the same chain name and inspect the downloaded report. These cases use small, independent expected values and fit outside the locked tests.

### Reproducing the two decision-changing numerical failures

Run this from the repository root against the reviewed revision. It constructs the input networks in memory and uses only public evaluation functions.

```bash
uv run --locked python - <<'CHECK'
import numpy as np
from engine.cascade import evaluate_cascade
from engine.models import Chain, InlineSParams, LNA, Mixer
from engine.montecarlo import run_monte_carlo

freqs = np.array([1.2e9, 1.3e9])
s = np.zeros((2, 2, 2), dtype=complex)
s[:, 1, 0] = 2.0
s[:, 0, 0] = [1.1, 0.1]
amp = LNA(id="amp", s_params=InlineSParams(freqs_hz=freqs, s=s))
chain = Chain(stages=[amp])
print(evaluate_cascade(chain, freqs).oscillation_hazard_mask)
mc = run_monte_carlo(
    chain, freqs, n_trials=4, use_fidelity_defaults=False,
    spec_limits={"NF_IEEE": 30.0},
)
print(mc.overall_yield_pct)

mixer = Mixer(id="m", lo_freq_hz=1e9, conversion_gain_db=-7, iip3_dbm=None)
table = [(2e8, 0), (3e8, 0), (1.2e9, 30), (1.3e9, 30)]
for amp in [LNA(id="amp", iip3_vs_freq_hz=table), LNA(id="amp", iip3_dbm=0)]:
    print(evaluate_cascade(Chain(stages=[mixer, amp]), freqs).iip3_dbm)
CHECK
```

Observed outputs in order were `[True, False]`, `100.0`, `[37., 37.]` and `[7., 7.]`. Both IF points have the same specified intercept in the last two evaluations.

## 5. Prioritized Action Items

### Blockers / Real Physics Bugs

| Order | Change | Acceptance criterion |
|---|---|---|
| 1 | Carry validity through image branches, linearity and statistical decisions. | The image-only probe reports its critical hazard. The two-point hazardous band cannot earn a passing yield or an infinite intercept at the failed point. |
| 2 | Evaluate each hardware table in its physical stage domain and normalize two-port data at its declared reference. Reset the reference at mixer boundaries. | The IF-table probe gives 7 dBm. The inline S11 probe agrees with scikit-rf at 1/3. Moving a Balun before a mixer leaves the IF launch at its declared reference. |
| 3 | Audit effective active S data after overrides and apply a consistent passive repair threshold. | The +22 dB probe reports effective μ below one. Every specified passive correction has a corresponding diagnostic. |
| 4 | Bind report inputs, corners and statistical limits to the current design evaluation. | A tenfold RBW change moves both nominal MDS displays by 10 dB. Worst-corner stage attributions identify the corner they describe. A spec-derived yield has a numeric result or an explicit invalid status. |
| 5 | Use each applicable band's budget and the common rail-aware DC calculation for feasibility. | Results are invariant to band order. The 5 V, 200 mA stage consumes 1 W in the rollup, diff and both sweeps. |
| 6 | Make the immutable fixture gate portable. | All five existing SHA-256 digests verify in clean checkouts on both supported line-ending conventions under the repository's chosen checkout policy. |

### High-Value Improvements

1. Repair sparse noise-table imports and state-directory round trips. Preserve measured, estimated and absent fields independently in COTS YAML, spur results and report output.
2. Deduplicate nominal and Monte Carlo propagation after pinning the failure cases with independent oracles. Preserve the current linear-domain aggregation and expose counts for invalid and excluded samples.
3. Make the Tornado metric dimensionally coherent for scalar and vector inputs. Exercise the state-to-report workflow with a real edit. Distinguish assumed OAT fidelity tolerances from explicitly populated component tolerances.
4. Surface P.372 extrapolation, insufficient delay sampling and fixture-conditioning limits. Add exact constant-integral checks beside the existing shaped-spectrum cases.
5. Provide stage-local noise and intercept results to both ladders. Make nominal compliance, statistical margin and yield separately identifiable in exports.

### Minor Polish / Deferred (Phase 5)

- Check long-table page breaks, SVG text clipping and warning readability in an actual printed PDF. Label substituted diagrams.
- Reduce UI refresh cost for frequency selection and inactive tabs after the stale-result defect is fixed.
- Keep additional device models and broader simulator features deferred. The demonstrated discrepancies are reproducible within the existing Phase 1–4 scope.
