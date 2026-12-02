# Corede tool specification

This is the authoritative specification for Corede, the Coherent RF Receiver Chain Designer. It describes the implemented workbench, the engineering meaning of its results, and the file and solver contracts that implementations must preserve. The source baseline is commit `375a100c034440d49b2b7ed2a46d64b0ddd77b58`. The package version and the artifact format versions are independent of this specification.

## Contents

1. [Product and architecture](#1-product-and-architecture)
2. [Topology and component models](#2-topology-and-component-models)
3. [Design documents and evidence](#3-design-documents-and-evidence)
4. [Resolved evaluation and identity](#4-resolved-evaluation-and-identity)
5. [RF cascade physics](#5-rf-cascade-physics)
6. [ADC interface and gain states](#6-adc-interface-and-gain-states)
7. [Requirements, budgets, and optimization](#7-requirements-budgets-and-optimization)
8. [RF integrity, coherence, and statistical analyses](#8-rf-integrity-coherence-and-statistical-analyses)
9. [Comparison, replay, and exports](#9-comparison-replay-and-exports)
10. [Browser, CLI, and Python interfaces](#10-browser-cli-and-python-interfaces)
11. [Verification and model boundaries](#11-verification-and-model-boundaries)

## 1. Product and architecture

Corede is a receiver-design workbench for building an ordered RF chain, evaluating it from an explicit brief and operating scenario, comparing candidates, and recording the evidence behind a design decision. Its normal workflow is to create or open a design, evaluate active topology and operating corners, inspect the limiting metrics and stages, explore a proposed change, then save the design or export the supporting results. Design decisions belong to the engineer.

The modeled hardware spans Direct-RF sampling, single-superheterodyne and dual-superheterodyne conversion, and analog-only drafts. A fixed-LO sweep represents one fixed frequency plan. A tuned-IF sweep represents a series of separately tuned dwells with a constant IF center at the tuned stage. An RF tuning span, an instantaneous acquisition bandwidth, and a detection bandwidth describe different axes of a brief.

| Layer | Contract |
| --- | --- |
| `corede.engine` | Generic typed topology, component data, RF kernels, requirements, budget, comparison, and codecs. Solvers accept explicit inputs and return numerical arrays, model validity and diagnostics. |
| `corede.render` | Converts engine results into tables, Plotly figures, deterministic active-path and system SVG, and a standalone HTML report. |
| `corede.ui` | NiceGUI routing, document lifecycle, widget state, run scheduling, and presentation. Numerical models are shared with the CLI and Python APIs. |
| `corede.cli` and `corede.tools` | Console entry points, dispatch and COTS evidence import. |
| `corede.designs.presets` and packaged part data | Example architectures, requirements, analysis profiles, component and EVB data. Example data carries its own provenance and applicability. |

The package uses the Python `src` layout, requires Python 3.14 or later, and uses NumPy, SciPy, scikit-rf, Pydantic, PyYAML, Jinja2, Plotly and NiceGUI. The engine and rendering layers must remain importable without importing NiceGUI. Run Python and verification commands through `uv run`. [Package configuration](../pyproject.toml) · [Repository instructions](../AGENTS.md)

## 2. Topology and component models

### 2.1 Chain and architecture classification

`Chain` owns the ordered `stages`, optional `antenna` and `adc` endpoints, and RBW, RTBW and detection SNR. Node types are discriminated by `kind`. Node IDs are unique across endpoints, stages and bank sub-stages. Structural changes use list composition or the engine's immutable helpers. The chain validates copies after updates. Bypass retains the logical position and ID. During classification and domain splitting, only active mixers count.

| Active translations | Classification | Endpoint and analysis applicability |
| --- | --- | --- |
| Zero with ADC | `direct_rf` | ADC input frequency is RF. Nyquist, ADC headroom and clock-skew analyses apply. |
| Zero without ADC | `unclassified` | Analog gain, noise, linearity and applicable RF-delay analyses remain available. |
| One | `single_superhet` | RF and one IF domain. Image and LO/IF checks apply. ADC analyses require the endpoint. |
| Two | `dual_superhet` | RF, IF1 and IF2 domains. Both translations enter the phase and image model. ADC analyses require the endpoint. |
| More than two | `unsupported` | Shared evaluation rejects the topology with an actionable error. |

Empty topology, invalid ordered filter edges, missing or invalid tuning inputs and duplicate IDs are validation errors. A `SwitchedBank` is a stage on the ordered path. Its branch models, operating frequency bands, priorities and common-junction data define its local response. Selection can be fixed by the desired-signal branch across image calculations. Single and adjacent parallel branch modeling are distinct from an independent multi-document receiver suite. [Topology models](../src/corede/engine/models.py) · [Classification and domain splitting](../src/corede/engine/cascade.py)

### 2.2 Component representation

| Group | Models and important inputs |
| --- | --- |
| Antenna and feed | `Antenna` supplies source reflection, gain convention and external noise temperature. `TransmissionLine` models length, velocity, loss and thermal phase with optional DC resistance. `SurgeArrestor` and `BiasTee` have RF pass characteristics and separate hardware ratings or DC constraints. |
| Conditioners and gain | `Filter` supports analytical responses, Touchstone and stopband limits. `LNA` supplies gain, noise and nonlinear ratings. `Limiter`, `Switch` and `DSA` carry applicable loss, state, nonlinear or stress data. State-indexed Touchstone files can describe supported state-dependent two-port responses. |
| Translation and termination | `Mixer` specifies conversion gain, SSB or DSB NF, image rejection, RF and IF ports, frequency plan and optional spur/LO data. `Balun` carries impedance ratio, loss and imbalance. `ADC` supplies sample rate, analog bandwidth, differential load and full scale, NSD, and optional jitter, spur, interleave and dither data. |
| Distribution and array | `Splitter`, `Coupler`, `LOBuffer`, `Multiplier` and `Divider` support distribution models. `LO` carries tabulated or parametric synthesizer inputs. `LOTree` and `CalTree` represent distribution and calibration topology. `ChannelArray` represents the common receiver path and channel-relative mismatch. |

The library includes generic component factories, Butterworth, Chebyshev and Bessel filters, coax models and `ParametricPLL`. Model quantities use Hz, seconds, kelvin, ohms, watts, volts, amperes and metres as named. Ambient corners and temperature coefficients use degrees Celsius. dBm denotes power relative to 1 mW. dB represents a ratio. dBFS reads relative to ADC full scale. Phase fields identify degrees or radians in their names. Positive loss and attenuation reduce gain.

Core rating fields cover ordinary COTS quantities. Optional specialized inputs, including scalar AM-to-PM, hot-switch power, measured mixer-drive derating, custom clock filter response, DNL and calibration-risk fields, have effect only through the analyses that consume them. An estimated starter is a calculation aid. Its numerical defaults do not constitute hardware data. [Node schemas and factories](../src/corede/engine/models.py)

## 3. Design documents and evidence

### 3.1 Editable artifact

The primary editable artifact is UTF-8 JSON, conventionally named `<name>.corede.json`. The codec checks the object marker `"format": "corede.design"` and currently accepts `"format_version": 1`. Construction and load validate the persisted document, requirements, scenario, coherence setup, reference selection and audit settings against their typed fields. The strict envelopes reject extra keys. Nested RF data follows each model's own configuration.

| Field | Meaning |
| --- | --- |
| `design_id`, `lineage_id`, `name` | Ordinary save preserves the ID. A new design starts a new lineage. A fork gets a fresh design ID and retains the lineage and inherited IDs. Newly inserted stages get independent IDs. The display name can change. |
| `chain` and `coherence` | The RF configuration and common-path array inputs. Construct `ChannelArray.base_chain` from the resolved chain. Persist antenna and channel counts, relative RF, IF and clock mismatch, optional trees, calibration and analysis inputs. |
| `requirements` | `RequirementSpec`, explicit enabled metric names, target temperature scopes and optional RF-delay or headroom limits. |
| `scenario` | Requested RF grid, bandwidths, input levels, temperature and headroom settings, calculation choices and provenance for assumptions. |
| `agc_states`, `sensitivity_state_name`, `blocker_state_name` | Optional named settings for DSA attenuation and stage bypass. Names must be unique and references must resolve to the design's stage IDs or state names as applicable. |
| `reference_view`, `audit_settings` | Display reference selection and optional settings for separate audits, including co-site, PLL, Monte Carlo and EVB controls. |
| `artifacts`, `evidence_bindings` | Verification-ready bytes and stage/parameter bindings. Inline complex arrays continue to be encoded inline. |

`serialize_design_document` emits sorted, indented JSON and returns unresolved external asset references separately. Its codec writes paths as strings, arrays as lists and complex scalars as objects with numeric `real` and `imag` keys. Inline two-port data uses the `InlineSParams` frequency axis and complex matrix array, with optional noise arrays. Inline one-port loads use `InlineS1P` frequencies and complex reflection data. Use the codec and discriminated models when authoring typed artifacts from Python.

Serialization writes a computed `content_revision`. The loader discards that serialized field and computes the revision from the validated document when needed. The digest covers design and lineage IDs, normalized topology, coherence, requirements, saved scenario, evidence bindings and artifact digests, plus populated audit and AGC metadata. Display name and reference view are outside that digest. Snapshot revision checks happen during comparison replay. A revision and a numerical evaluation ID serve different purposes.

Open documents, undo/redo history, active comparisons, transient plots and evaluated results belong to the session or explicit result exports. A saved design reopened by itself can recreate its results using its saved inputs. Legacy chain sidecars and workspace JSON remain importable. Workspace conversion retains Active, Baseline and Drafts as distinct convertible documents. A chain-only import takes usable saved settings or reports the assumptions needed to complete its legacy scenario. [Document codec](../src/corede/engine/document.py) · [Session import](../src/corede/ui/session.py)

### 3.2 Artifact integrity and portability

An embedded artifact stores its ID, original filename, extension, byte count, base64 content and SHA-256. Supported payloads are Touchstone `.s2p` and `.s1p` and evidence `.csv`. Construction verifies encoding, byte count and digest. A binding has a stage ID, parameter group, optional model field and state key, source, applicability and synthetic status. The loader checks embedded IDs referenced by bindings. The materializer maps recognized path fields onto a copied topology, including state-indexed paths and bank sub-stages. Embedded bytes are written under digest-derived names in managed scratch storage. Upload names are metadata. Materialized paths do not determine the physical chain digest. Missing unbound external files surface the offending stage, field and path. Portable saves bind readable referenced assets into the document. Legacy references can be relinked. [Evidence schema and materialization](../src/corede/engine/evidence.py) · [Content and file fingerprints](../src/corede/engine/identity.py)

### 3.3 Progressive fidelity and applicability

- The stage fidelity values describe the general data level. They are `ESTIMATED`, `DATASHEET`, `SPARAM` and `EVB_MEASURED`. Solver consumption and qualification are tracked separately by parameter, including network response, noise and linearity.
- The guided evidence workflow previews data and its coverage before applying a change. Same-part Touchstone refinement keeps the stage ID and unrelated ratings and provenance. Different-part replacement retains the logical slot ID and rebuilds the evidence for the replacement. Unverified ratings may be unknown or deliberately carried as estimates. Explicit scalar edits use the supplied provenance.
- For Touchstone-backed gain/loss, use `gain_delta_db` to modify forward transmission by a voltage-amplitude factor of $10^{\Delta G/20}$. This produces `SPARAM_OVERRIDE_APPLIED` and retains passive passivity enforcement. The protected gain/loss fields must remain consistent with the backed representation.
- A guided bench NF table applies to an LNA. The source condition is `matched_50ohm`, `custom` with the declared impedance, or `unknown`. The solver checks against the modeled source at the LNA plane. A frequency-covered table can still be provisional because of source applicability. Passive component noise follows modeled loss and physical temperature.
- Network data and Touchstone noise data have separate coverage. Evaluate applicability at the local stage frequency, including IF, mixer image leaves and wideband noise grids when the metric uses them. A noise-only gap may leave gain supported. Missing IIP3 for a modeled nonlinear contributor, including a passive mixer, qualifies dependent SFDR3 even when a partial numerical value exists. A bypassed stage or modeled-linear pad does not require that contributor's IIP3.
- The standalone part and EVB tools support layered YAML, inline numerical representations, relative artifact paths, indexed measurement CSV data and audited 2x-thru de-embedding. Applicability and provenance travel with an overlay. The attachment path also supports a verified ADC load `.s1p`. [Stage evidence](../src/corede/engine/stage_evidence.py) · [COTS and EVB loader](../src/corede/engine/parts.py)

## 4. Resolved evaluation and identity

### 4.1 Inputs and resolution order

`evaluate_design_with_details` returns the shared record, cascade, coherence result, optional ADC-interface result, and compliance result. `evaluate_design` returns the shared record. Both accept separate scenario and target overrides. The evaluator resolves referenced files, applies the scenario's RBW, RTBW and SNR to the chain, validates topology, resolves the grid, selects effective linearity and AGC treatment, evaluates cascade, headroom and coherence, then applies requirements. An exception from invalid inputs can abort the run. A valid run can contain unavailable metrics or negative engineering margins.

| Scenario input | Resolution |
| --- | --- |
| Frequency | Use explicit, positive, strictly ascending `freqs_hz` with at least two points, or a linear grid from `f_min_hz`, `f_max_hz` and `n_points` (default 41). Adaptive mode augments the requested grid with known model breakpoints and refinements, including filter and bank transitions and long-line standing-wave sampling. Records distinguish requested and evaluated grids. A fixed grid preserves its samples in ordinary evaluation. |
| Bandwidth | RBW sets narrowband noise integration and defaults to 1 kHz. RTBW sets instantaneous bandwidth analyses and defaults to 20 MHz. Scenario SNR sets the narrowband detection threshold and defaults to 10 dB. Pulsed sensitivity uses the effective requirements' pulse inputs. |
| Stimulus | Cascade available power uses explicit `p_avail_s_dbm`, otherwise `max_blocker_dbm`. Default headroom stimulus is one CW tone at the headroom reference with `max_blocker_dbm`. Explicit CW lists and optional barrage PSD are recorded separately. The default headroom reference is the middle evaluated grid sample. |
| Temperatures | Explicit nonempty cascade corners take precedence over the scalar. The scalar fallback can in turn resolve via conservatism or nominal defaults. Headroom inherits the temperatures the cascade actually ran unless `headroom_temp_c` is set. Coherence also inherits the actual cascade temperatures unless its own nonempty corner vector is supplied. |
| Linearity and conservatism | Explicit `linearity_mode` overrides that selected by `ConservatismConfig`. The configuration includes temperature, isolation-floor and mismatch assumptions. The default nominal configuration uses coherent linearity. |
| Array | The record includes antenna and channel counts, simultaneous or time-multiplexed mode, and guided-scope status. In guided mode a configuration outside two elements and two simultaneous channels is labeled and warned about. The shared-path evaluator can still return modeled results for supported extended configurations. |

Multi-corner output contains metric-specific worst values and available limiting temperatures. Requirements can select corners within their own saved scope. Spot views are display slices. Optional domain audits have their own input context and evaluated coverage. [Shared evaluator](../src/corede/engine/evaluation.py) · [Grid generation](../src/corede/engine/models.py) · [Compliance](../src/corede/engine/compliance.py)

### 4.2 Numerical identity

`EvaluationIdentity` uses canonical SHA-256 fingerprints for evaluation context. The shared evaluation ID binds the resolved chain, actual frequency grid, temperature and linearity context, source power, requirements, relevant coherence and headroom inputs, AGC resolution when used, solver version and numerical sub-identities. The chain digest includes relevant artifact bytes and excludes scratch paths and file timestamps from the physical fingerprint. File stamps support provenance. The short ID is a display prefix of the full shared evaluation ID. Labels can appear in scope and display metadata. Reference-view selection and decision annotations are outside the numerical run. Display the shared ID for shared results and the appropriate domain ID for separately requested analyses. A precomputed result must satisfy the receiving consumer's full contextual identity check.

The record includes result version, solver version, mode, design and lineage IDs, revision, full and short evaluation IDs, sub-identities, conditions, requested and evaluated frequencies, array summary, metrics, compliance rows, warnings and stage evidence. Metric series give units, plane, optional channel label, temperatures, values and provenance or availability. Core series are as follows. [Evaluation record models](../src/corede/engine/evaluation.py) · [Fingerprint construction](../src/corede/engine/identity.py)

| Series key | Value and reference plane |
| --- | --- |
| `G_T` | Chain transducer gain from antenna available input to the load, dB. |
| `NF_IEEE` | Standard NF based on 290 K input reference, dB. |
| `MDS` | RBW sensitivity referred to available antenna input, dBm. |
| `SFDR3` | Thermal third-order SFDR at the antenna available-power plane, dB. |
| `ELINT_MDS` | Pulsed matched-filter sensitivity at the antenna port, dBm, when configured. |
| `ADC_CLIPPING_HEADROOM` | Hard composited voltage margin at the ADC die pins, dB, with reference-frequency, stimulus and integration metadata. |
| `CLOCK_SKEW_PHASE` | Channel-relative clock-skew phase at the mapped ADC input, degrees. |
| `RF_DELAY_PHASE` | Channel-relative RF delay excursion evaluated at half RTBW, degrees. |

Metric-series qualification is one of `supported`, `assumption_qualified`, `provisional`, `incomplete`, `invalid` and `not_applicable`. This describes the numerical evidence. The separate compliance status is the engineering verdict against a scoped target. An unsupported sample is represented with its status and reason as available. JSON uses null for nonfinite or unavailable numerical values and CSV leaves those numeric cells empty.

### 4.3 Diagnostics and validity

`AuditWarning` carries an emitted `code`, `severity` (`info`, `warning` or `critical`), a message, and optional stage and frequency coordinates plus details. The shared evaluator deduplicates on code, stage, frequency and message. Consumers should retain these fields alongside numeric values. A critical warning can invalidate selected metric samples while other analyses remain usable. The applicability of a finding follows the solver that emitted it.

| Diagnostic | Interpretation |
| --- | --- |
| `OOB_SPARAM_EXTRAPOLATED`, `OOB_NOISE_PARAM_EXTRAPOLATED`, `OOB_TABLE_EXTRAPOLATED` | Separate coverage findings for network data, noise-block data and parameter tables. They qualify the dependent results according to which input was consumed. |
| `BENCH_NF_SOURCE_UNKNOWN`, `ACTIVE_MISMATCH_NF_UNCERTAINTY` | Source conditions are missing or differ materially from those represented by the noise evidence. |
| `PASSIVE_SPARAM_PASSIVITY_CLAMPED`, `CONDITIONAL_INSTABILITY_OOB`, `OSCILLATION_HAZARD` | Numerical repair for passive data, active stability risk across supplied data, and invalid modeled operation at relevant terminations, respectively. |
| `MIXER_NF_SPEC_INCONSISTENT`, `ADC_HEADROOM_UNAVAILABLE` | The intrinsic mixer noise term is nonphysical, or the ADC voltage calculation has an invalid required contribution or load conversion. |
| `COMPLIANCE_CONDITION_MISMATCH`, `COMPLIANCE_PARTIAL_FREQ_COVERAGE`, `COMPLIANCE_PARTIAL_TEMP_COVERAGE` | The evaluation scope or conditions fall short of a requirement. Inspect each relevant target row for its actual basis. |

[Diagnostic model](../src/corede/engine/models.py) · [Shared warning assembly](../src/corede/engine/evaluation.py)


## 5. RF cascade physics

### 5.1 Single-domain networks and stability

`evaluate_linear_segment` takes a nonempty one-dimensional local frequency axis and supports leading broadcast dimensions on stage responses, terminations and input powers. It builds two-port responses for the selected stage state and joins their S-matrices using the Redheffer star product. An empty stage list represents an ideal thru with the supplied source and load. Real wave reference impedance starts at the domain reference and changes downstream of an unbypassed balun by its impedance ratio. Touchstone response is brought to the solver's reference conventions before use. Interpolation and endpoint extrapolation carry coverage information. [Segment and response kernels](../src/corede/engine/sparam.py)

For a stage $k$, $\Gamma_{S,k}$ looks back toward the source and $\Gamma_{L,k}$ looks forward into the load. The forward and backward sweeps are

$$
\Gamma_{\mathrm{out},k}=S_{22,k}+
 \frac{S_{12,k}S_{21,k}\Gamma_{S,k}}{1-S_{11,k}\Gamma_{S,k}},
\qquad
\Gamma_{\mathrm{in},k}=S_{11,k}+
 \frac{S_{12,k}S_{21,k}\Gamma_{L,k}}{1-S_{22,k}\Gamma_{L,k}} .
$$

The next source is $\Gamma_{S,k+1}=\Gamma_{\mathrm{out},k}$. The preceding load is $\Gamma_{L,k-1}=\Gamma_{\mathrm{in},k}$.

Passive measured data uses a strict singular-value bound. If $\sigma_{\max}>1-\epsilon$, clip singular values to $1-\epsilon$ and emit `PASSIVE_SPARAM_PASSIVITY_CLAMPED`. Analytical passive primitives allow ideal unity transmission and apply repair when the overshoot exceeds the analytical tolerance. Active Touchstone stability is audited over the full file span. Use $\Delta=S_{11}S_{22}-S_{12}S_{21}$, $K=(1-|S_{11}|^2-|S_{22}|^2+|\Delta|^2)/(2|S_{12}S_{21}|)$, and $\mu=(1-|S_{11}|^2)/(|S_{22}-\Delta S_{11}^*|+|S_{12}S_{21}|)$, including unilateral limiting cases. `CONDITIONAL_INSTABILITY_OOB` flags conditional stability. An active-coupled point with $|\Gamma_{\rm in}|$ or $|\Gamma_{\rm out}|$ at least one carries `OSCILLATION_HAZARD` and invalid available-gain or noise data. Active reflections must be preserved for diagnostics.

The passivity tolerance is $10^{-12}$. The analytical threshold is $1+\epsilon$. The full-span stability audit flags $K<1$, $|\Delta|\ge 1$ or $\mu\le 1$. The audit can report both raw and post-override stability. Conditional stability and an unstable point under the evaluated terminations are distinct findings. A switched bank combines the selected branch with modeled input and output switch losses, optional junction capacitance and an isolation floor. Adjacent parallel branches combine in admittance space. The isolation bound does not characterize coupling between individual unselected paths.

### 5.2 Available power, delivered power and port stress

Use the available gain for noise propagation,

$$
G_{A,k}=\frac{|S_{21,k}|^2(1-|\Gamma_{S,k}|^2)}
{|1-S_{11,k}\Gamma_{S,k}|^2(1-|\Gamma_{\mathrm{out},k}|^2)} .
$$

For source available power $P_{\mathrm{av}}$, propagate the RMS-normalized power waves $a,b$ with $|a|^2$ in watts. The last recurrence uses the terminating load reflection.

$$
b_s=\sqrt{P_{\mathrm{av}}(1-|\Gamma_{S,1}|^2)},\qquad
a_1=\frac{b_s}{1-\Gamma_{S,1}\Gamma_{\mathrm{in},1}},\qquad
a_{k+1}=\frac{S_{21,k}a_k}{1-S_{22,k}\Gamma_{\mathrm{in},k+1}},\qquad
b_k=\Gamma_{\mathrm{in},k}a_k .
$$

$$
P_{\mathrm{del},k}=|a_k|^2-|b_k|^2,\qquad
G_{T,\mathrm{to}\ k}=\frac{P_{\mathrm{del},k}}{P_{\mathrm{av}}},\qquad
V_{k,\mathrm{pk}}=\sqrt{2Z_{\mathrm{ref},k}}(a_k+b_k),\qquad
I_{k,\mathrm{pk}}=\sqrt{2/Z_{\mathrm{ref},k}}(a_k-b_k).
$$

Use the wave recurrence even at a reflective stopband or exact transmission zero. Transfer-matrix inversion and cumulative products of stage transducer gains are forbidden for this calculation. Compute total $G_T$ from load delivered power. For distinct simultaneous tones, hard peak voltage and peak current use sums of phasor magnitudes, RMS current uses $\sqrt{\sum_i |I_{\mathrm{pk},i}|^2/2}$, and CW thermal power is summed in watts. [Wave recurrence and stress aggregation](../src/corede/engine/sparam.py)

### 5.3 Frequency translation, segment launch and phase

Each row uses input $f$, LO $\ell$, translated frequency $f'$ and paired image $f_{\rm im}$. Both the fixed LO and the per-point LO use the same mapping.

| Mode | Translated frequency | Image | LO for tuned IF center $F$ |
| --- | --- | --- | --- |
| Low-side difference | $f-\ell$ | $\lvert 2\ell-f\rvert$ | $f-F$ |
| High-side difference | $\ell-f$ | $2\ell-f$ | $f+F$ |
| Sum | $f+\ell$ | $f+2\ell$ | $F-f$ |

Tuned IF requires $F>0$ and positive LO over the evaluated band. Desired IF must be positive. Internal backward image mapping can mask and terminate nonphysical RF leaves using the model's termination rules. In a two-mixer chain, evaluate IF2's image backward through mixer 1 with the desired dwell's LO vector. Select preselector branches from the desired frequency and hold them for the associated image leaves.

The unilateral conversion model uses the mixer RF input reflection to terminate the upstream segment and the mixer's IF output reflection to launch the downstream segment. For available conversion gain $G_{c,A}$ and upstream signal available gain $G_{A,\rm up}$,

$$
P_{\mathrm{av,IF}}=P_{\mathrm{av,RF}}G_{A,\mathrm{up}}G_{c,A},
\qquad \Gamma_{S,\mathrm{IF}}=S_{22,\mathrm{mix}} .
$$

The launch is in the declared IF wave reference. Use the available-power launch at each boundary. This representation approximates frequency conversion with scalar conversion gain and separate RF and IF ports. Reactive mixer termination warnings identify cases where the approximation warrants attention.

Unwrap segment transmission phase and use $\tau_g=-\partial\phi/\partial(2\pi f)$. With $\phi_m=-2\pi f'\tau_m$, the translated phase is $\phi_{\rm up}-\phi_{\rm LO}+\phi_m$ for low-side difference, $\phi_{\rm LO}-\phi_{\rm up}+\phi_m$ for high-side difference, and $\phi_{\rm up}+\phi_{\rm LO}+\phi_m$ for sum conversion. The high-side complex transfer conjugates the upstream response. The instantaneous delay adds upstream, mixer and downstream delays. For tuned-IF sweeps use local IF perturbations where the RF-axis sweep holds IF constant. [Frequency mapping, mixer handoff and delay](../src/corede/engine/cascade.py)

### 5.4 Thermal noise and sensitivity

$T_0=290\,\mathrm K$ is the IEEE noise reference. The default temperature reference for active gain/NF drift is $25\,^\circ\mathrm C$. For a passive network at $T_{\rm phys}$, $T_e=(1/G_A-1)T_{\rm phys}$. Each stage updates available noise temperature by $T_{\rm out}=G_A(T_{\rm in}+T_e)$.

For a two-port with full active noise parameters, use

$$
F=F_{\min}+\frac{4R_n}{Z_{\mathrm{ref}}}
\frac{|\Gamma_S-\Gamma_{\mathrm{opt}}|^2}
     {(1-|\Gamma_S|^2)|1+\Gamma_{\mathrm{opt}}|^2}.
$$

$R_n$ is in ohms. The Touchstone adapter and its locked v1/v2 tests preserve the normalization. Active LNA NF source order is a populated NF-versus-frequency table, complete inline noise parameters, file-backed Touchstone noise parameters, complete scalar noise parameters, then scalar 50 Ω NF. Frequency-indexed NF overlay interpolation is in linear noise factor. For custom bench impedance, the source applicability check compares $\Gamma_S$ with the reflection of the declared source impedance in the local reference. The scalar/matched-source check uses $|\Gamma_S|>0.05$, and the custom check uses $|\Gamma_S-\Gamma_{\rm meas}|>0.05$. Unknown source conditions are explicit. A synthetic file-backed constant-NF noise block also carries mismatch uncertainty. [Noise adapters and propagation](../src/corede/engine/sparam.py) · [Stage noise model](../src/corede/engine/cascade.py)

For a mixer with linear intrinsic image rejection $R_{\rm IRM}$, write the signal-referred intrinsic temperature as

$$
T_m=\alpha T_0
\begin{cases}
F_{\rm SSB}-1-1/R_{\rm IRM}, & \text{SSB specification}\\
(1+1/R_{\rm IRM})(F_{\rm DSB}-1), & \text{DSB specification}.
\end{cases}
$$

Use $\alpha=T_{\rm phys}/T_0$ for passive mixers and unity for active mixers, with active NF temperature drift handled in the specified noise factor. A materially negative intrinsic term emits `MIXER_NF_SPEC_INCONSISTENT` and invalidates affected noise values. Evaluate a frequency-dependent mixer NF on each physical input branch. The branch update is

$$
T_{\mathrm{out},m}=G_{c,A}\left(T_{\mathrm{up,sig}}+
T_{\mathrm{up,img}}/R_{\rm IRM}+T_m\right).
$$

There are up to two antenna leaves for one mixer and four for two mixers. The IEEE pass initializes source temperatures to $T_0$, then uses $T_{\rm rx}=T_{\rm out,IEEE}/G_{A,\rm sig}-T_0$ and $\mathrm{NF}=10\log_{10}(1+T_{\rm rx}/T_0)$. The operating pass uses $T_{\rm ant}(f)$ separately at each usable leaf, then $T_{\rm sys}=T_{\rm out,op}/G_{A,\rm sig}$. The single-path relation $T_{\rm sys}=T_{\rm ant}+T_{\rm rx}$ applies when image coupling is absent. NF attribution apportions $T_{\rm rx}$ across stage and folded image contributions. Operating attribution also includes external antenna temperature. Fractions close to 100% where the underlying total is valid and positive.

For bandwidth $B$, input-referred thermal noise is $k_B T_{\rm sys}B$ in watts, with $k_B=1.380649\times 10^{-23}\,\mathrm{J/K}$. Narrowband MDS is that noise in dBm at RBW plus scenario SNR in dB. The matched-filter pulsed calculation uses $B_{\mathrm{det}}=BT/\tau_p$, with $BT=1$ by default, and the Albersheim approximation for noncoherent detection SNR. For $A=\ln(0.62/P_{\rm fa})$, $J=\ln(P_d/(1-P_d))$, and pulse count $N$, the added SNR in dB is

$$
-5\log_{10}N+
\left(6.2+\frac{4.54}{\sqrt{N+0.44}}\right)
\log_{10}(A+0.12AJ+1.7J).
$$

Default pulsed inputs when a pulse width is set are $P_d=0.9$, $P_{\rm fa}=10^{-6}$, and $N=1$. The analytic approximation has a finite domain. A pulse-width example of 100 ns gives a 10 MHz detection bandwidth at unit $BT$. Use separate bandwidths for narrowband MDS, pulsed MDS and RTBW noise loading. [Cascade and pulsed sensitivity](../src/corede/engine/cascade.py)

### 5.5 Small-signal nonlinearity and distortion margins

Use watts for intercept summation. For order $q=2,3$, the conversion from the 50 Ω datasheet available-power rating to equivalent delivered power is $IIP_{q,\rm del,k}=IIP_{q,50,k}(1-|S_{11,k}|^2)$. Let $r_{q,k}=G_{T,\mathrm{to}\ k}/IIP_{q,\rm del,k}$, with $G_T$ referred to antenna available power. A standalone stage with matched source and load retains its rated intercept even when the stage itself has input mismatch.

| Order | Coherent | Incoherent |
| --- | --- | --- |
| Third | $1/IIP_3=\sum_k r_{3,k}$ | $1/IIP_3=\sqrt{\sum_k r_{3,k}^2}$ |
| Second | $1/\sqrt{IIP_2}=\sum_k\sqrt{r_{2,k}}$ | $1/IIP_2=\sum_k r_{2,k}$ |

Coherent summation is the default narrowband two-tone bound. IIP3 attribution uses normalized $r_{3,k}$ or $r_{3,k}^2$, according to the mode. Exclude bypassed contributors. Use local-frequency IIP3 tables where present and carry missing evidence separately from numerical summation. `HIGH_VSWR_LINEARITY_UNCERTAINTY` flags reactive nonlinear-stage inputs above $|\Gamma_{\rm in}|=0.5$.

With RBW noise $N_{\rm RBW}$ in dBm, thermal $\mathrm{SFDR}_3=(2/3)(IIP_3-N_{\rm RBW})$ and thermal $\mathrm{SFDR}_2=(1/2)(IIP_2-N_{\rm RBW})$. Fixed spurs use a separate limit. RBW processing gain lowers the thermal floor while a deterministic spur retains its own level. The ADC uses its own SFDR envelope. Stage $P_{1\rm dB}$, CW, voltage and current margins are distinct from intercept-derived SFDR. Compression or limiter clamping can invalidate small-signal distortion estimates. [Linearity and cascade results](../src/corede/engine/cascade.py)

## 6. ADC interface and gain states

### 6.1 ADC load, bandwidth and die-pin headroom

The ADC endpoint terminates the final physical frequency domain with a complex load from inline or file-based S1P, lumped $R\parallel C$, or the nominal differential resistance. A present balun changes the wave reference by its impedance ratio and determines the downstream voltage via those waves. $V_{\rm FS,pk}=V_{\rm pp}/2$ or $\sqrt{2P_{\rm FS}Z_{\rm diff}}$. Full-scale voltage takes precedence when both are present. Absolute NSD is full-scale dBm plus NSD in dBFS/Hz. The analog roll-off uses the ADC bandwidth model without an assumed DAC sinc.

For real load reference $Z_{\rm ref}$ and finite $|\Gamma_L|<1$,

$$
\frac{V_{\rm rms}^2}{P_{\mathrm{del}}}
=Z_{\mathrm{ref}}\frac{|1+\Gamma_L|^2}{1-|\Gamma_L|^2}.
$$

For a constant resistive load this reduces to the load resistance. Use the resulting factor at each integration frequency, with analog roll-off, to integrate delivered noise and barrage PSD into mean-square die-pin voltage. The mesh combines a linear section through the ADC's 3 dB bandwidth with a logarithmic tail. The modeled upper extents are 1,000, 16, 8 and 6 times the 3 dB bandwidth for orders 1 through 4. Add available inline response knots and samples on each side of the IF window boundaries. Qualify results that depend on extrapolated response or noise evidence. The superheterodyne calculation uses the median modeled input-available noise of the final IF network within the mapped IF region extended by RTBW/2, with the final mixer's physical temperature elsewhere. Antenna-referred barrage PSD propagates through the desired and image paths at the parked dwell. For CW with a tuned-IF mixer, park the frequency plan at the first listed tone if it is in span. Otherwise use the middle tuning sample. Hold the preselector state, retain modeled image conversions, and apply the analog response to every modeled tone. The recorded headroom reference supplies the default CW tone and the label, while an explicit CW list controls stimulus.

$$
\begin{aligned}
V_{\mathrm{pk,hard}} &= \sum_i |V_{\mathrm{pk,CW},i}|+V_{\mathrm{pk,dither}}
  + k_\sigma \sqrt{V_{\mathrm{rms,noise}}^2+V_{\mathrm{rms,barrage}}^2}\\
V_{\mathrm{pk,stat}} &= V_{\mathrm{pk,dither}}+k_\sigma
  \sqrt{\sum_i |V_{\mathrm{pk,CW},i}|^2/2+V_{\mathrm{rms,noise}}^2+V_{\mathrm{rms,barrage}}^2}\\
M_{\mathrm{hard}} &= 20\log_{10}(V_{\rm FS,pk}/V_{\mathrm{pk,hard}}).
\end{aligned}
$$

The hard bound is the shared headroom metric. The statistical envelope is a supplementary estimate, especially relevant for several independent tones. The default noise crest factor is four. Preserve separate stimulus and wideband evidence status. Required unstable or nonfinite calculations, or an invalid load conversion, make headroom unavailable. An absent ADC leaves supported analog results intact. At multiple temperatures an unavailable corner takes precedence over a finite value. When all corners are usable, select the minimum hard margin.

The ADC interface also reports aliasing penalty and noise loading relative to ADC NSD, folded co-channel leakage, dither collisions, Nyquist-boundary collisions, modeled ADC SFDR, and jitter SNR. Frequencies fold by $f_{\rm fold}=|\big((f+f_s/2)\bmod f_s\big)-f_s/2|$. The local penalty compares the sum of PSD at frequencies folding to each desired sample with that sample's analog PSD. Loading uses mean PSD over the first Nyquist zone. For tuned IF, check the instantaneous IF passband width in the boundary test. For external clock and intrinsic aperture jitter, use $\sigma_t=\operatorname{hypot}(\sigma_{\rm clk},\sigma_{\rm int})$ and $\mathrm{SNR}_j=-20\log_{10}(2\pi f_{\rm ADC,in}\sigma_t)$ when $\sigma_t>0$. [ADC load model](../src/corede/engine/sparam.py) · [ADC interface solver](../src/corede/engine/cascade.py)

### 6.2 Gain states and compression

| Mode | Behavior |
| --- | --- |
| `same_state` | Assess the configured base chain for both sensitivity and blocker headroom. This is the default simultaneous operating-state interpretation. |
| `agc_mitigated` | Use the configured sensitivity state for cascade and coherence, and the blocker state for ADC headroom. With states present, omitted names resolve to the first and last entries respectively. With no states, the base chain supplies both results and the record emits `AGC_MITIGATED_NO_STATES`. |
| AGC diagnostic | Sweep available input power and model the selected gains, sensitivity and compression. Tracking can switch states, including hysteresis where configured. Dwell-frozen evaluation keeps a selected state for the sweep. Workbench diagnostics use authored states when present and can construct labeled exploratory defaults. |

The shared record identifies mitigation mode and the resolved state names and chain digests where applicable. It does not establish time-domain switching performance from the two selected state calculations. Sequential large-signal evaluation propagates the output of each stage into the next, using limiter leakage and applicable amplifier and mixer compression models. It reports stage compression, including `IN_COMPRESSION_LINEARITY_INVALID` where the small-signal approximation fails. Distinguish this evaluation from the linear wave solution used to refer small-signal ratings. [State, compression and AGC sweep solvers](../src/corede/engine/cascade.py)


## 7. Requirements, budgets, and optimization

### 7.1 Requirements and compliance

`RequirementSpec` defines the band, reference RBW, RTBW and SNR, optional terminal and field sensitivity and pulsed inputs, SFDR and image limits, antenna-port leakage limit, temperature range, optional group-delay ripple and DC power. `DesignRequirements` adds target enablement, explicit temperature scopes, minimum hard ADC headroom, and maximum RF delay phase with its reference RTBW. Starter and wizard defaults are input assumptions. Applicable targets are chosen independently of saved scenario overrides.

| Requirement family | Definition and coverage |
| --- | --- |
| `MDS` and `FIELD_SENSITIVITY` | Maximum allowed available input dBm. Field sensitivity converts the field limit into a frequency-dependent terminal limit and reports the limiting margin in dB. Reference RBW and SNR must agree. |
| `ELINT_MDS` | Maximum pulsed MDS in dBm. Requires a pulse calculation and the configured dBm limit. |
| `SFDR3` and `SFDR2` | Minimum thermal SFDR at the specified RBW, with order-specific intercepts and evidence. |
| `IMAGE_REJECTION` and `FIXED_SPUR_SFDR` | Minimum modeled rejection or fixed-spur ceiling. Availability and coverage follow the contributing cascade or spur analysis. |
| `MIXER_SPUR_SUPPRESSION` | Minimum bound on suppression of signal-dependent in-channel mixer products at a stated available RF input and RTBW. Use the spur audit's exact grid, stimulus, and temperature. Missing bounds leave the target open. |
| `MAX_LPI` and `MAX_DC_POWER` | Maximum modeled antenna-port emission in dBm and maximum DC power in W. LPI requires the relevant reverse-path audit. Power accounts for modeled channel count when a receiver-level rollup is used. |
| `GROUP_DELAY_RIPPLE` | Maximum modeled ripple in ns. |
| `RF_DELAY_PHASE` | Maximum modeled excursion in degrees at RTBW/2. A different evaluated RTBW gives a condition mismatch. |
| `ADC_CLIPPING_HEADROOM` | Minimum hard die-pin headroom in dB over the available declared headroom scope. The metric is a reference-stimulus analysis using the recorded tuning and integration grids. |

The compliance metric registry also defines `NF_IEEE`, `T_sys`, `G_T`, `IIP3`, `IIP2` and `P1dB_margin` for lower-level metric, constraint and statistical APIs. An enabled name that has no configured evaluation row can appear as an unevaluated placeholder in shared output. The base compliance reducer runs before the evaluator adds those placeholders. Consumers must read each governing row alongside the aggregate when handling unknown or unconfigured enabled names.

Scope applicable frequency-indexed values to the requirement band before choosing the weakest margin. Apply temperature scope to the applicable evaluated corners. Required sampled check points include band edges, modeled filter edges, bank transitions and NF/IIP3 table knots mapped through preceding fixed LOs where representable. An IF knot downstream of a tuned-IF mixer does not have a unique RF coordinate under this mapping. Missing required check points qualify the verdict. The analytical coverage statements apply to samples on the evaluated grid. Single-temperature audit attachments convey their own coverage.

For maximum limits the signed margin is limit minus value. For minimum limits it is value minus limit. Equality meets the numerical limit. A finite failing result can disclose partial or provisional evidence in the row. A numerical pass under complete estimated inputs is assumption-qualified in the guided evaluator. Extrapolation, unverified source, missing evidence and incomplete frequency or temperature scope can yield different provisional or unevaluated statuses. Invalid physics is distinct from insufficient evidence. A target under mismatched conditions can retain the exploratory value without giving a margin at the required conditions.

The compliance reducer uses applicable governing rows and ignores diagnostic rows. In decreasing precedence its statuses are `INVALID`, `FAIL`, `UNEVALUATED_CONDITION_MISMATCH`, `PROVISIONAL_EXTRAPOLATED`, `PROVISIONAL_PARTIAL_COVERAGE`, `PROVISIONAL_ESTIMATED`, `UNEVALUATED` and `PASS`. An empty applicable set returns `UNEVALUATED`. `NOT_APPLICABLE` rows do not participate. In the UI an applicable diagnostic limit can be promoted to a governing target. Adding a prerequisite audit can update a report or Sign-Off matrix under that audit's coverage. The core record reflects the audit inputs supplied to its own evaluation. [Requirement inputs](../src/corede/engine/models.py) · [Compliance logic and registry](../src/corede/engine/compliance.py) · [Shared row assembly](../src/corede/engine/evaluation.py)

### 7.2 Top-down budget and starters

`compute_budget` returns a `SystemBudget` keyed by `BandSpec` ID. By default it uses one full requirement band. Each band consumes applicable antenna, ADC, feed or blocker assumptions and reports a sensitivity envelope, external-noise conditions, allowable NF, minimum intercepts, blocker compression needs, ADC gain window, Nyquist checks and warnings. Use the budget as a constraint envelope. Use the actual chain analysis for topology-specific margins.

For RMS field $E$, free-space wave impedance $\eta_0$, wavelength $\lambda$ and IEEE gain $G_{\rm IEEE}$, available terminal power is $E^2\lambda^2G_{\rm IEEE}/(4\pi\eta_0)$. Recover IEEE gain from a declared realized gain using $G_{\rm real}=G_{\rm IEEE}(1-|\Gamma_{\rm ant}|^2)$. The segment solver then accounts for mismatch through the actual source reflection. Antenna factor uses realized gain. Default antenna noise can be 290 K or an environmental estimate. A declared custom temperature is used where the model supports it. The external-noise-limited flag and feed loss check show when reducing receiver NF or moving a gain stage changes the relevant design trade. Where rated feed and LNA data are supplied, masthead feasibility can include coax and bias-tee DC drop.

The lower gain bound is driven by analog noise loading relative to ADC NSD. The upper bound accounts for the full-scale voltage envelope and blocker stimulus under the supplied budget assumptions. Include temperature gain swing and allowable compression backoff when declared. Pulsed requirements use their detection bandwidth and threshold. A negative feasible window or a Nyquist boundary intersection is an engineering finding.

`suggest_architectures` produces editable, estimated candidates with initial stage distribution, sub-octave preselection, ADC and clock assumptions, and Nyquist applicability notes. Direct-RF is offered for upper coverage edges through 6 GHz. A single-superheterodyne candidate is offered, and a dual-superheterodyne candidate is offered above 6 GHz. The first conversion uses tuned IF when both the ratio $f_{\max}/f_{\min}$ exceeds 1.5 and the span exceeds 1.5 RTBW. Guidance flags broad briefs spanning front-end regimes, including 300 MHz or 6 GHz boundaries as applicable. [Budget, masthead check and candidate synthesis](../src/corede/engine/budget.py)

### 7.3 Parametric exploration and adoption

`level_chain_gain` adjusts a designated supported stage to meet an ADC-loading target while checking available operating constraints. `synthesize_gain_distribution` recommends DSA settings across modeled bands. These solvers return candidate chains, feasibility and constraint information. Tool-generated gain or attenuation settings carry the conditions under which they were calculated.

`sweep` and `sweep_2d` evaluate typed stage/field axes over supplied values, retain performance and constraint masks, and provide trade-space and Pareto views. A Touchstone-backed gain axis is the delta field. Guided 1D uses the resolved RF grid, evaluates worst-case across all active scenario temperature corners (`temp_corners_c`, falling back to scalar `temp_c`), evaluates ADC headroom when an ADC endpoint is present, and checks model validity, operating margins and applicable targets. Full AGC, evidence and audit assessment belongs to the design evaluation. Scope, evaluated temperature corners, and constraint sources belong alongside the sweep plot. An empty enabled set permits exploration of operating constraints without a governing requirements verdict.

When no point satisfies the complete sweep mask, the 1D result can identify a closest infeasible point by maximizing the smallest of the available reported dB margins for each point. This is a diagnostic based on the available margin series. Preview a candidate before adopting it. A preview and its applicability are bound to the current inputs. Adoption edits the document and invalidates the prior result. The design evaluation establishes the adopted chain's engineering verdict. [Sweeps and constraints](../src/corede/engine/compare.py) · [Workbench sweep and preview](../src/corede/ui/session.py)

## 8. RF integrity, coherence, and statistical analyses

These analyses expose their own inputs, model limitations and diagnostics. A display label or an attached report section does not extend an audit's frequency, state or temperature coverage.

### 8.1 Spurs and reverse isolation

`analyze_spurs` enumerates relevant frequency products across the chosen tuning grid. It tracks mixer orders, signal/image and half-IF behavior, multiplicative LO subharmonics, LO cross-products where applicable, fractional-N boundary collisions, ADC harmonics and interleave products, and folded dither or Nyquist overlaps. It maps actual local IF and LO values at each dwell. A candidate IF-plan sweep is available via `sweep_if_plan`. Spurs distinguish frequency collisions, modeled power and data qualifications.

Each mixer accepts authored datasets. A dataset records its source, reference plane, reference RF drive and its power convention, applicable RF and LO drive and temperature, evidence basis, and optional uncertainty. A row records RF and LO order, product sign, suppression below the desired conversion in dB, and applicable local input, LO, and output frequency spans. A blank level leaves the product uncharacterized. The workbench supports table editing, CSV import and preview. CSV columns `rf_order`, `lo_order` and `suppression_db` are required. Optional columns include `sign` and `rf_hz`, `lo_hz`, `output_hz`, or the matching `*_min_hz` and `*_max_hz` pairs. Legacy tuple-key tables load and retain their reference RF drive.

Order-dependent backoff and downstream port and filter response shape the small-signal estimate. Products generated at mixer 1 may be translated by mixer 2. Mixer 2 generates its own products using IF1 and LO2. Channel collision is evaluated after ADC folding where an ADC is present. Image rejection refers to the strongest input image reaching the final IF, including second-conversion images. An optional independent blocker uses the same parked LO and preselector state and its actual local input power. Generic estimates remain visible and are flagged per product. Typical values and opt-in RF interpolation of compatible measured points support exploration. A governing suppression bound needs applicable conditions, traceable limits or a measurement uncertainty bound, and a compatible measurement plane. Near compression, `MIXER_SPUR_NONLINEAR` qualifies the result. The thermal and fixed-spur SFDR reduction remains separate. [Spur solver and result models](../src/corede/engine/spurs.py)

`evaluate_lpi_audit` is a bounded reverse-isolation calculation at the receiver antenna port. It examines modeled LO, multiplier subharmonic and ADC clock/kickback paths at their emission frequencies across nominal and supplied gain states, with an optional LNA-bypass case. For tuned LO it samples band endpoints, midpoint and applicable bank edges when a tuning range is available. Bounds for missing or floor-limited reverse data use the configured PCB/cavity isolation input and are marked `OOB_S12_CLAMPED`. The result distinguishes an unevaluated emitter from absence of a modeled emitter. It reports the limiting frequency and state among those checked, with missing emission inputs visible. This is a conducted path bound with explicit assumptions. [Reverse-isolation solver](../src/corede/engine/cascade.py)

### 8.2 Receiver response to interference

`evaluate_cosite` takes a `BlockerProfile`, modeled receiver and operating settings and reports receiver susceptibility and component stress. Profiles can represent CW and two-tone, pulsed, swept or wideband interference, with coupling and optional notch/blanking state. Keep continuous power, instantaneous peak stress and recovery duty separate. The result resolves the receiver-stage and ADC-plane transfer at the applicable frequencies.

The analysis separates externally supplied emissions and co-channel loading, including aliased Direct-RF contributions, from receiver-produced harmonics and IMD, compression and reciprocal mixing. It reports CW delivered power and voltage/current stress, selected compression or clamp behavior, recovery blind-time estimates, and modeled degradation in the victim RBW and instantaneous RTBW. External emission and leakage assumptions are inputs to the receiver calculation.

Reciprocal mixing consumes a linear SSB phase-noise kernel and power or PSD at the actual receiver plane. A superheterodyne includes signal and image contributions with intrinsic image weighting. The Direct-RF kernel sums the two folded frequency signs over periodic sample-rate offsets, keeping the true blocker frequency in the clock and aperture-jitter scaling. The intrinsic aperture-jitter term is a one-sided white floor. The offset guard separates carrier-region loading from reciprocal terms. Frequency integration uses offset-aware quadrature or piecewise power-law integration where appropriate. RBW desense and RTBW loading are separate outputs. Clock or LO phase-noise inputs and optional specialized parameters define the applicable model. [Receiver stress and reciprocal mixing](../src/corede/engine/cosite.py)

### 8.3 Common-path coherence

The persisted guided model uses a single base chain with channel-relative vectors. Persisted vectors have one value per channel. The low-level `ChannelArray` evaluator also allows supported time-multiplexed antenna-length vectors. A separately supplied unequal `channel_chains` topology is rejected. The array is simultaneous when antenna and channel counts are equal and time-multiplexed when there are fewer channels. Different counts in a guided record carry an explicit scope note.

For the clock term, $\Delta t_{\rm clk}$ is the spread of the supplied channel clock skew values, or the scalar ADC skew magnitude when that vector is absent, plus the modeled absolute thermal contribution at the evaluated corner. For the RF delay term $\Delta\tau_{\rm RF}$ is the RF delay spread.

$$
\phi_{\rm clk,deg}=360 f_{\rm ADC,in}\Delta t_{\rm clk},
\qquad
\phi_{\rm RF,deg}=360(\mathrm{RTBW}/2)\Delta\tau_{\rm RF}.
$$

Use the mapped ADC frequency, including IF for superheterodynes, and use the RF cable term independently of clock skew. With no ADC endpoint the clock term is unavailable. The shared record includes the channel/span label and actual analyzed corners. For more than two channels, a spread is a whole-vector extremum. A display label alone does not locate the channels furnishing that extremum.

The extended solver provides these additional mechanisms.

- LO tree budgeting propagates branch gain, drive and delay, reports additive phase noise, divider or multiplier ambiguity and applicable mixer drive margin. Per-LO common-mode decorrelation depends on the signed differential LO and downstream IF delays for that LO. The phase-noise weighting is $2[1-\cos(2\pi\Delta f\,\Delta\tau)]$. Pre-mixer differential RF delay contributes to RF slope and emitter decorrelation. It is excluded from the shared-LO signed path difference.
- Filter-skirt sensitivity follows local group delay and center-frequency mismatch. Channel state-dependent phase allowances, independent AGC flags, path coupling, and optional scalar AM-to-PM enter the modeled error budget. Time multiplexing can add inter-dwell phase and non-common shared-source noise.
- Calibration reports receiver residual, antenna-manifold effects and heading alignment as distinct domains. A finite-directivity coupler and antenna reflection can leave a standing-wave calibration bias unless the antenna is isolated during calibration.
- AOA analysis estimates an SNR-dependent differential phase floor from $N_{\rm eff}=\max(1,\mathrm{RBW}\ t_{\rm dwell})$ and both channel SNRs. The implemented variance is $(1/\mathrm{SNR}_1+1/\mathrm{SNR}_2+1/(\mathrm{SNR}_1\mathrm{SNR}_2))/(2N_{\rm eff})$, with SNRs in linear units. Bearing conversion uses the baseline in wavelengths and a boresight cosine guard. The result distinguishes receiver, antenna, thermal-SNR and heading contributions.
- Scan budgeting combines declared switching, synth settling, acquisition and other hop overheads. The parametric PLL uses $K_{\rm lock}/f_{\rm loop}$ for lock time. It combines reference and PFD terms with a low-pass shaping function, VCO noise with high-pass shaping and flicker, and a broadband floor. Tabulated SSB phase noise is also supported. The PLL loop-bandwidth sweep studies the modeled settling/phase-noise trade. The distributed TDOA budget combines signal/SNR timing uncertainty, differential group delay and a declared synchronization error in RSS.

[Coherence, LO-tree and timing solvers](../src/corede/engine/coherence.py) · [Coherence setup model](../src/corede/engine/document.py)

### 8.4 Statistical analysis, EVB and rail power

`ConservatismConfig` supplies named `nominal`, `pdr_rss` and `worst_case_revA` presets and explicit overrides, including temperature policy, linearity, mismatch and isolation assumptions. Persist and identify effective settings.

`run_monte_carlo` generates seeded trial perturbations, evaluates modeled frequency and temperature scope, and aggregates moments in linear units before transforming them for display. It reports distributions, supported limit checks, empirical per-metric and joint yield when criteria are supplied, and a one-sided 95% failure-rate bound. Tolerance sources and uncertainty regime identify explicit tolerances, optional fidelity-based assumptions, their combination or nominal-only evaluation. Invalid trials are tracked. They do not count as passing a checked criterion. Even a perfect finite sample pass fraction has a nonzero upper failure-rate bound.

`run_oat_tornado` perturbs one supported parameter at a time and ranks the change in the chosen metric. It records fidelity and relevant diagnostics for characterization. The before/after EVB path compares matched analysis contexts with provenance and differences in modeled behavior. The rail rollup aggregates current, load power, input power with regulator efficiency, and applicable rail margins. Plain scalar power is retained as unassigned load power. Receiver-level rollups scale the modeled path by the channel multiplier associated with the analysis. Keep rail current limits and receiver-wide DC power as distinct requirements. [Monte Carlo and OAT](../src/corede/engine/montecarlo.py) · [EVB comparison](../src/corede/engine/compare.py) · [Power rollup](../src/corede/engine/budget.py)


## 9. Comparison, replay, and exports

### 9.1 Comparison semantics

A comparison brings together two candidate evaluation contexts and their own target rows. Scenario and governing requirements are independent picks for a common run. Component, clock, calibration and array data stay with their design.

| Mode | Input and output |
| --- | --- |
| `as_evaluated` | Compare already evaluated records at their saved conditions. Browser sources may be open designs or imported results. CLI accepts two design files and evaluates each with its own saved context. The comparison reports condition differences and is inspection-only. |
| `common_scenario` | Evaluate two designs using one scenario and a separately selected governing target set. Both use the union of their resolved grids under that scenario. Source documents retain their original settings. This mode can embed both evaluated snapshots and be replayable. The shared grid is an analysis grid, and each candidate's compliance is scoped separately. |

Comparison checks the implemented conditions for each metric. All metrics require matching units and planes. Frequency traces check equality of evaluated temperature sets. MDS checks RBW and SNR, thermal SFDR3 checks RBW and linearity mode, pulsed MDS checks pulse settings, and RF delay checks RTBW. The designated sensitivity and headroom metrics also check mitigation mode. The headroom point comparison checks ordered CW stimulus, barrage PSD and headroom corner lists, and carries each candidate's limiting coordinates and ADC metadata. Treat point comparison as a comparison of these stimulus-scoped estimates.

Frequency comparisons pair exact RF sample values by frequency and skip null values. No interpolation is used in the shared comparison. Incompatible conditions or an explicit unavailable reason suppress the delta and preserve available candidate summaries. The arithmetic for paired values is B minus A. The worst-value delta subtracts the independently reduced A and B values over the same paired samples. It can differ from every pointwise delta. Each reduction retains its own limiting frequency and temperature. Evidence qualifications travel with the candidates and numeric delta. The implementation can emit a provisional, incomplete or invalid-qualified delta when values are present. Such a delta is exploratory. The two compliance rows can differ even when the underlying performance delta is zero.

Stage diffs use stable IDs for same-lineage designs and report additions, removals, bypasses, reordering and modifications. Independent designs have separate topology and system-metric comparisons. The lower-level `diff_chains` API also supports explicit Python comparisons by ID. [Comparison records and reductions](../src/corede/engine/comparison.py) · [Stage diff](../src/corede/engine/compare.py)

### 9.2 Snapshots, decisions and reconciliation

A replayable common comparison embeds the exact evaluated inputs for both candidates, including any evaluated unsaved edits and required evidence. The portable snapshot is assembled before evaluation. Unresolved required assets prevent creating that replayable comparison. The record includes both exact snapshot revisions and evaluation IDs, both effective condition sets, shared scenario and governing targets, unit/plane-tagged metrics, paired coverage, candidate target rows and optional stage diff. The record retains saved snapshots independently of later changes at the original filenames.

The optional `DecisionNote` stores `select_a`, `select_b` or `defer`, the engineer's rationale, and optional decisive metric and coverage limitations. It belongs to the comparison and leaves calculation identity independent of the decision. A replayable artifact may have no decision annotation.

Replay validates snapshots and artifact digests, verifies the matching revisions, reruns the recorded common conditions and evaluation mode, and reports solver-version differences. It checks the declared identities when applicable, the metric set and definitions, numeric series and deltas, limiting coordinates, and the recorded governing rows including coverage, status and evidence. Numerical matching uses relative and absolute tolerances of $10^{-9}$ in the replay comparator. The original decision basis is marked reproduced only after successful reconciliation. The workbench retains the original comparison when replay finds discrepancies. Result-only and inspection-only artifacts have no executable replay contract. [Comparison and replay API](../src/corede/engine/comparison.py) · [Workbench comparison and recovery](../src/corede/ui/session.py)

### 9.3 Export formats

| Artifact | Purpose |
| --- | --- |
| `.corede.json` | Editable design and scenario, plus portable evidence where resolved. Format marker `corede.design`, version 1. |
| `.results.json` and evaluation CSV | Shared evaluation result, `result_version: 1` in JSON. JSON preserves structured conditions and governing and diagnostic rows. CSV provides series and governing target rows with unrounded values. |
| `.comparison.json` and comparison CSV | Comparison record, `record_version: 1` in JSON. JSON can carry snapshots and the decision. CSV supplies summary, point, target and optional decision rows. Compare like row kinds when consuming a CSV, since the target-value subtraction and the paired-series reduction have different meanings. |
| Chain sidecar JSON | Typed topology round-trip, including endpoints, inline complex arrays and supplied evaluation conditions. Remains the legacy interchange path. |
| Python override snippet | Executable stage and parameter changes against a supplied baseline using native model helpers, with stable ID alignment. |
| Tuning snapshot YAML | Sparse parameter patch for an existing topology. Reports orphan stage IDs and honors Touchstone gain deltas. |
| SVG and HTML | Active-path SVG for the selected path and system SVG for the modeled topology. The HTML review package embeds its diagrams, tables and applicable analysis sections for standalone use or browser print-to-PDF. |

Result and comparison JSON use sorted, strict JSON and null for missing numerical values. The versioned result is an analysis record. Use the design file or embedded design snapshot to edit or rerun the model. [Exports](../src/corede/engine/exports.py) · [Legacy sidecar and Python override](../src/corede/engine/compare.py) · [YAML tuning snapshots](../src/corede/engine/parts.py) · [HTML renderer](../src/corede/render/report.py)

## 10. Browser, CLI, and Python interfaces

### 10.1 Browser workbench

The browser session starts at Project Hub, where users can open workspace files, resume an open design, try a modeled SystemSuite or open a standalone receiver preset. New Design guides requirements, starter selection, signal path and coherence, and first evaluation. Manual composition and preset-based work converge on the same `DesignDocument` in an `OpenDesignSlot`. The toolbar manages open designs, save/fork, inputs, and undo and redo. A slot carries its scenario, saved revision and document checkpoint, results, last error, view and per-domain caches. Undo history is bounded to 50 edits. Run tickets track both the input key and job token, so edits or newer work prevent a late result from becoming current. Diagnostic caches also check the relevant scenario and domain parameters. Imports, invalid evidence and failed reevaluation have visible errors and preserve the appropriate recoverable state. Legacy browser storage is restored by explicit action.

| Workspace | Main operations |
| --- | --- |
| **Design & Ladder** | Native stage cards and drawer, edit/insert/replace/move/bypass/delete, evidence attachment, spot and band summary, stage level ladder, power and bottleneck table, budget and frequency response, audit warnings. |
| **Frequency Plan** | RF, LO, IF, image bands, ADC input and Nyquist context, and configured gain states. |
| **Optimize & Compare** | Candidate comparison and replay state, guided 1D and 2D/Pareto sweeps, gain leveling and gain distribution, guarded preview and adoption. |
| **RF Integrity Audits** | Spur/image, AGC sweep and state editing, bounded LPI/EMSEC, and receiver interference and PLL views. |
| **Coherence & Array** | Common-path inputs and phase mechanisms, array views, AOA, timing and system diagram. |
| **Sign-Off & Export** | Governing targets and diagnostic rows, statistical and characterization analyses, power rollup, result and design exports, PDR/CDR HTML. |

The active ladder and table report powers at their labeled planes and show stage compression or rating margins, cumulative quantities and evidence. IEEE noise contribution, operating noise contribution and IIP3 contribution have distinct denominators. Display a spot with its selected frequency/corner and band extrema with their limiting sample where available. ADC NSD or nominal full scale is a reference level. The separate composite headroom result is a die-pin voltage margin with its own stimulus and noise scope. Stage click-through uses the stage ID. Figures maintain view state across applicable data refreshes.

With `--workspace-dir`, the server uses an existing directory as the local workspace. Workspace Files lists visible JSON artifacts. Containment and symlink checks confine workspace reads and writes to that directory. Save writes UTF-8 via a sibling temporary file, flushes and fsyncs it, then uses atomic replacement. Saved state advances on successful write. Ctrl+S or Cmd+S invokes the current save action. Browser uploads and downloads are available without a workspace directory. [Page routing](../src/corede/ui/app.py) · [Session lifecycle](../src/corede/ui/session.py) · [Local persistence](../src/corede/ui/workspace_io.py) · [Figure and table renderers](../src/corede/render/)

### 10.2 CLI

Commands are invoked with `uv run corede` or `uv run python -m corede`. Use command-specific `--help` for the complete parser interface.

| Command | Contract |
| --- | --- |
| `ui [--host HOST] [--port PORT] [--no-show] [--workspace-dir PATH]` | Start NiceGUI. Bare invocation selects this command. CLI defaults to `127.0.0.1:8080` and requests a browser unless `--no-show` is supplied. |
| `eval --design FILE [--results JSON] [--csv CSV] [--verbose]` | Evaluate saved design inputs and optionally write shared records. Verbose output adds resolved conditions, row and warning details. |
| `eval --preset NAME`, `eval --list-presets`, `eval --sidecar FILE` | Evaluate a bundled preset, list preset names, or convert and evaluate legacy JSON. Legacy workspaces use saved active settings. Chain-only legacy defaults are reported when needed. Preset evaluation uses the legacy summary path for ordinary console output and the shared-record path when result files are requested. |
| `compare --a FILE --b FILE [--mode common_scenario\|as_evaluated] [--scenario-from a\|b] [--targets-from a\|b] [--out JSON] [--csv CSV]` | Evaluate or compare two designs. Defaults to common scenario with A as both input sources. Optional decision flags are `--decision`, required `--rationale` when a decision is supplied, `--decisive-metric` and repeatable `--coverage-limitation`. |
| `replay FILE [--strict]` | Recompute a replayable record. Print reconciliation, version and discrepancy status. Successful reconciliation exits 0, a discrepancy exits 1, and an invalid or inspection-only input exits 2. The Python replay result also carries the recorded decision. |
| `report --design FILE --out HTML [--include-audits]` | Write the standalone review report with the shared evaluation context. The optional flag supplies the CLI's additional spur, reverse-isolation and Monte Carlo audit results to the report matrix. Audit coverage may change the status of rows relative to a core-only evaluation. |
| `import-s2p SOURCE [--kind KIND] [--output YAML] [--non-interactive]` | Inspect one file or a directory of state-indexed Touchstone files and emit validated COTS YAML. The report includes coverage, gain, mismatch, reverse transmission, applicable passivity or stability, and available noise data. Separate flags supply missing scalar ratings. |

A successfully evaluated engineering FAIL still exits 0 for `eval`. Document, artifact, model validation and I/O errors reported by these commands typically exit 2. Compare and report are programmatic calculations on the specified inputs and record the engineering result separately from command success. [CLI dispatcher](../src/corede/cli.py) · [Touchstone importer](../src/corede/tools/import_s2p.py)

### 10.3 Python and report integration

`corede.engine` exposes public models, stateless solvers, document/evidence management, comparisons and legacy codecs. The normal high-level evaluation is `evaluate_design(load_design_document(path))`. Use `evaluate_design_with_details` to obtain the typed domain results. Use `evaluate_linear_segment`, `evaluate_cascade` and specialized domain functions for explicit lower-level experiments. Use the model's native editing helpers or validated copies for design mutations. The type declarations and validators are the field-level reference for supported schemas.

`generate_pdr_cdr_report` receives explicit input context and can accept precomputed, identity-checked domain attachments and a shared record. Core plots, tables and metrics use the same resolved context as the evaluation. Optional sections follow supplied or computed analysis coverage. Explicitly allowed alternative audit scenarios must be labeled with their own context. The report can present the requirements matrix, assumptions and warnings, both architecture diagrams, level ladder and stage tables, and available diagnostic, statistical and rail results. It carries the shared evaluation ID. The report is suitable for engineering review and print output. [Public engine interface](../src/corede/engine/__init__.py) · [Report renderer and identity checks](../src/corede/render/report.py)

## 11. Verification and model boundaries

### 11.1 Software acceptance

Run the complete suite with `uv run pytest -v`. Run the repository's RF physics guard before closing a physics implementation milestone and obtain RF engineer sign-off for changed equations. Keep the benchmark file, fixture payloads and hash manifest locked. Use `sha256sum -c tests/fixture_hashes.sha256` and check the diff against the reviewed baseline.

| Test layer | Behavior under verification |
| --- | --- |
| Independent RF oracles | scikit-rf reference for linear networks, mismatched terminations, wave quantities, selected gains and delay. Bosma uniform-temperature passive noise identity. SymPy controls for mixed-temperature and mixer cases. |
| Physical invariants | Hypothesis cases for matched-reference intercept parity, cascade composition, passive conservation, stopband finiteness, attribution closure, thermal limits, active instability and bounded compression or spur behavior. |
| Locked fixtures | V1/v2 Touchstone noise parameter conversion under mismatch, scalar/constant-noise LNA and filter cascade comparison, and complex ADC load comparison against a lumped RC model. Fixture hashes establish the checked bytes. The benchmark assertions establish only their exercised comparisons and tolerances. |
| Resolved model and workflow | Exact operating input propagation, signal-locked images, tuned-IF spot equivalence, layer purity, evidence applicability, voltage-domain headroom, independent target scope, file portability, comparison/replay, browser smoke, report and CLI behavior. |

Useful independent controls include a matched 3 dB passive attenuator at 290 K, a resistive ADC load whose resistance differs from the wave reference, 20 ps skew at a 1 to 2.5 GHz ADC input yielding 7.2 to 18°, and 2 ns RF delay at 10 MHz RTBW yielding 3.6°. Check unavailable endpoint and invalid-point variants. Verify tuned-IF results against fixed-LO spot evaluations at the same dwell, and exercise an image in a different nominal preselector branch. Check that changing RBW from 1 to 2 kHz shifts an otherwise identical thermal MDS by about 3.01 dB and suppresses the as-evaluated MDS delta. Common-scenario comparison should recover agreement on the same conditions. Move complete embedded artifacts and replay with the original evidence bytes and snapshot revisions.

[Cross-validation](../tests/test_cross_validation.py) · [Invariants](../tests/test_invariants.py) · [Locked benchmarks](../tests/test_physics_benchmarks.py) · [Tuned-IF and AGC tests](../tests/test_m2_tuned_if_and_agc.py) · [Shared physics and evidence tests](../tests/test_m1_physics_and_evidence.py) · [Workflow regressions](../tests/test_bug_hunt_regressions.py) · [Browser smoke](../tests/test_ui_smoke.py) · [RF physics guard](../.agents/skills/rf-physics-guard/SKILL.md)

### 11.2 Interpretation and scope limits

- The deterministic result applies to the modeled chain, evidence, assumptions, tested states and sampled grids. Hardware measurements, environmental validation and human approval are separate evidence.
- Receiver translation uses up to two unilateral mixer boundaries. It provides small-signal and analytical operating estimates within that representation. Full conversion-matrix harmonic balance, transistor-level transients, integrated zero-IF/low-IF RFIC impairments and antenna mutual-coupling matrices are outside this model.
- The array solver uses a common receiver path and explicit relative mismatch. Its bearing and timing budgets are estimates for the supplied geometry, SNR, timing and calibration. The browser represents distribution and calibration topology in a read-only system drawing with supported scalar editing and typed Python/JSON inputs.
- Multi-band budgets, switched banks and per-design comparisons can support partitioned studies. The editable file represents one receiver design. Independent designs and their comparison records are the supported units of persistence and replay.
- Reverse isolation, estimated spurs and optional interference analyses carry data-limited bounds. Optional inputs should carry applicable evidence. Measured data do not establish coverage outside their documented frequency, state and reference-plane conditions.
- Exploratory and audited evaluations can have different scopes. The CLI report flag and browser Sign-Off are context-sensitive. Qualify comparisons using their recorded conditions, evidence and available rows even when a plot or aggregate is numerically favorable.

