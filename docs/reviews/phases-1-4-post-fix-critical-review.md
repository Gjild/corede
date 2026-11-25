# corede Phase 1–4 critical review after the corrective changes

Reviewed revision `d83ea9463d9a2ee9a94f66f630ef7b1d4af3c396` against [SPEC v10](../SPEC_v10.md). The [earlier Phase 1–4 review](phases-1-4-critical-review.md) covers the preceding implementation. This review evaluates the current behavior.

## Verdict

**Use corede for exploratory comparisons. Treat its compliance badges, synthesis success flags, and yield percentages as provisional until the first five findings are resolved.** The current tests provide useful evidence for the two-port kernel and selected end-to-end cases. The main remaining risk is at the boundaries between requirements, evaluated conditions, component evidence, and the decisions presented to the engineer. A passing number can refer to a different bandwidth, a different temperature, an unsupported frequency, or an earlier tolerance model.

| Priority | Finding | Decision at risk |
| --- | --- | --- |
| High | 1. Compliance lacks a contract for conditions, coverage, and applicability | A design passes when evaluated under easier conditions than the requirement specifies |
| High | 2. Results and reports lack a shared evaluation identity | An export combines different evaluations or fails after an ordinary edit |
| High | 3. Optimizer termination is presented as design feasibility | An infeasible gain allocation becomes the active design |
| High | 4. Stage fidelity overstates the provenance of individual parameters | A metadata override or an assumed rating is treated as measured evidence |
| High | 5. Simulated yield can overstate what the available variation data establish | A repeated nominal calculation appears to substantiate production yield |
| Medium | 6–9. Edit round trips, topology validation, verification independence, and delivery | Reproducing the design, installing the tool, and assessing the strength of its evidence |

## High-priority findings

### 1. Compliance lacks a contract for conditions, coverage, and applicability

The requirement object and the evaluated chain independently carry RBW and SNR. The top-down budget uses the requirement values. The report's cascade and Monte Carlo use the chain values, then the compliance matrix applies the requirement's limit. With a matched amplifier, a 1 kHz chain RBW and 10 dB chain SNR gave **−131.98 dBm**. For the same hardware at the requirement's 100 kHz and 20 dB, the result was **−101.98 dBm**. A −125 dBm limit earned **PASS** with +6.98 dB margin in the report. At the specified conditions the margin is **−23.02 dB**. This is a direct disagreement between the tool's requirements and forward-analysis paths. [Budget conditions](../../engine/budget.py#L428) · [Requirement fields](../../engine/models.py#L1315) · [Chain fields](../../engine/models.py#L1368) · [Report limit resolution and evaluation](../../render/report.py#L183)

The same design weakness applies to coverage. An inline amplifier model covering 0.9–1.1 GHz returned a finite result at 1.4 GHz using the endpoint value. The report displayed **PASS** and **100.0%** yield for a 3 dB NF limit across a grid containing that out-of-coverage point. The warning appeared in a separate section. Automatic report limits cover terminal MDS and thermal SFDR3. Other explicit requirements such as maximum DC power have no row, and an override keyed `NF_IIEE` produced an empty matrix. Therefore the presence of a compliance matrix says little about how much of the specification was actually tested. [S-data coverage diagnostic](../../engine/sparam.py#L863) · [Endpoint extension](../../engine/sparam.py#L679) · [Report matrix](../../render/report.py#L376) · [Warning rollup](../../render/report.py#L466)

**Decision and acceptance criterion.** Use one typed compliance evaluation for the headless API and workbench. Bind each requirement to its conditions, applicable band or state, comparison direction, and required evidence. Keep model applicability attached to each outcome through reduction and rendering. Require an explicit result for every supplied requirement, including unevaluated and out-of-coverage states, and reject unknown metric names. The bandwidth/SNR probe must fail at the requirement conditions or report the mismatch as unevaluated. An extrapolated result may remain visible for exploration and must carry its evidence status into the compliance row.

### 2. Results and reports lack a shared evaluation identity

The latest changes hash the chain, grid, conservatism, and selected limits for the browser's statistical caches. The displayed cascade also accepts a separate session temperature. With a one-stage bench chain and an NF temperature coefficient of 0.03 dB/°C, selecting 85°C moved displayed NF from **2.00 dB** to **3.80 dB**. Monte Carlo stayed at **25°C** and **2.00 dB**. Exporting that state through the report API raised the stale-result exception. Linearity likewise has two owners. The toolbar changes the session value, while `evaluate_cascade` gives a supplied conservatism configuration precedence. The cache hashes model paths as part of the serialized chain. The Touchstone loader independently keys its data by path and modification time, so refreshing a file at the same path has different invalidation behavior across layers. [Workbench hashes and cascade](../../ui/app.py#L142) · [Statistical calls](../../ui/app.py#L434) · [Toolbar callbacks](../../ui/app.py#L1270) · [Cascade option precedence](../../engine/cascade.py#L1310) · [Touchstone cache](../../engine/sparam.py#L133)

The report's independent guard checks a name, a grid, and selected nominal extrema. Changing only the amplifier's NF tolerance from absent to 6 dB left these comparable values intact. The report accepted the old result and printed **100.0%** yield at an NF ceiling of 2.05 dB. A fresh run at the same seed and 200 trials gave **53.0%**. Supplying a stale cascade alone also produced an executive gain of **18 dB** alongside a current compliance-row gain of **8 dB**. The Phase 3 summaries are attached through the same export interface as separately computed results. The interface has no evidence identity check for their inputs. Alternate scenarios can be useful and need an explicit identity when shown alongside the main run. [Precomputed-result validation and report inputs](../../render/report.py#L199) · [Workbench scenario assembly](../../ui/app.py#L332) · [Download callback](../../ui/app.py#L1833)

**Decision and acceptance criterion.** Introduce a resolved, immutable evaluation input and use its identity for result reuse and export. Include the effective grid, measurement conditions, tolerances and statistical settings, and revision or content digest of referenced input data. Identify intentionally distinct scenarios in the output. Check the identity of each supplied result. Test temperature, tolerance, metric limits, and a data-file edit under the same design name and path. Verify that every affected section either refreshes or rejects the old result before a report is assembled.

### 3. Optimizer termination is presented as design feasibility

The multi-band solver uses a soft-penalty objective and caps each search grid at seven frequencies. It verifies the quantized candidate on the same reduced grid and returns `converged = all_ok or opt.success`. A benign one-amplifier, one-attenuator case with an intentionally infeasible 100 dB minimum clipping margin returned **`converged=True`**, a checked margin of **26.42 dB**, and `SYNTHESIS_CONSTRAINT_MARGIN_LOW`. The browser takes only the first two budget bands, adopts the candidate, and shows a positive notification without inspecting the solver result. The clipping estimate in synthesis uses a single-tone delivered-power conversion and bandwidth-scaled noise. The forward ADC interface separately evaluates the port-voltage envelope. These paths establish different levels of confidence in a candidate. [Search and objective](../../engine/budget.py#L1196) · [Post-quantization check and return](../../engine/budget.py#L1254) · [Workbench adoption](../../ui/app.py#L1093) · [ADC interface](../../engine/cascade.py#L2316)

**Decision and acceptance criterion.** Treat synthesis as candidate generation, with optimizer termination, feasibility, and validation coverage independently observable. Validate the final quantized candidate on the requested set of bands and relevant grid or explicitly report the reduced coverage. Use the same forward acceptance checks for a candidate as for a manually configured design. An infeasible candidate should retain its margins and diagnostics, and the UI should identify it as infeasible before adoption. Include a test with a failed constraint, a failed corner, and a narrow feature between search points.

### 4. Stage fidelity overstates the provenance of individual parameters

The stage-level enum is convenient for display. Its ordinal upgrade is also used as a proxy for evidence quality in statistical defaults and OAT priorities. A single file-backed overlay containing just `{}` upgraded an estimated LNA to **`EVB_MEASURED`** through `apply_evb_overlays`. The same API accepted a mapping that changed an LNA into a DSA under its existing stage ID, despite the API's topology-preserving contract. In the workbench, the bundled sample is attached to the first active LNA by position and feeds a before/after diff. The main analysis and reports' executive KPIs still use the original chain. The source inspection found sample and synthetic files in the bundled library, so the UI needs to make the data origin and which analyses used it visible. [Overlay upgrade and merge](../../engine/parts.py#L305) · [Workbench overlay selection](../../ui/app.py#L415) · [Synthetic COTS file](../../parts/cots/lna_wb_2_18g.s2p#L1) · [Sample overlay](../../parts/evb/lna_wb_2_18g_evb.yaml#L1)

The Touchstone importer independently demonstrates the schema problem. It generates nonlinear and maximum-power ratings when callers supply only small-signal scattering data, and labels the resulting stage `SPARAM`. In the report, the fidelity summary counts whole stages. Evidence for gain is therefore easily read as evidence for NF, linearity, and power ratings. The 2×-thru routine documents its symmetric-fixture assumption, and the existing recovery test exercises a constructed symmetric case. The successful de-embedding label is applied without a separate coverage or conditioning decision. [Importer defaults](../../tools/import_s2p.py#L277) · [Report fidelity summary](../../render/report.py#L298) · [Fixture processing](../../engine/parts.py#L131) · [Symmetric recovery test](../../tests/test_phase4.py#L54)

**Decision and acceptance criterion.** Keep stage fidelity as a summary and track source, coverage, and estimate status at the level of the field or table used in a decision. Preserve absent data as unknown for decision checks. Bind overlays to a part and an applicable state, with documented fixture applicability for de-embedded data. An empty overlay must preserve provenance, a mismatched overlay must be rejected, and measured gain alone must leave unrelated ratings unchanged in the evidence record. Label demonstration data and before/after variants where they appear in exports.

### 5. Simulated yield can overstate what the available variation data establish

The solver draws independent Gaussian parameter offsets. Where tolerances are absent, standalone reporting disables fidelity defaults and runs 200 copies of the nominal design on a single-corner run. The browser enables generic fidelity defaults. Both formats present the result as Monte Carlo yield. The bench case with no variation data reported **100.0%** and identical P05, P50, and P95 values. Another ambiguity arises with explicit custom corners. At `temp_corners=(70, 85)` and zero tolerances, nominal NF was **2.00 dB** and trial P50 **3.80 dB**. The trial's worst corner is 85°C, while the nominal evaluator falls back to its default when the explicit list has more than one entry. The API and report need to identify whether nominal denotes a designated reference or the unperturbed corner envelope. [Tolerance resolution and draws](../../engine/montecarlo.py#L202) · [Corner resolution and nominal evaluation](../../engine/montecarlo.py#L856) · [Standalone defaults](../../render/report.py#L284) · [Browser defaults](../../ui/app.py#L444)

Breadth of coverage is also easy to overread. Seven metrics enter the distribution map. A stage compression tolerance is drawn, while stage compression margin is absent from that map. The renderer labels a joint result as “Overall Yield” without enumerating the tested requirements or the uncertainty model next to it. The moment envelope and empirical pass fraction answer different questions. With independent trials and zero failures in 200 draws, the exact one-sided 95% upper bound on the modeled failure rate is about 1.49%. That statement is conditional on the supplied variation model. [Drawn parameters](../../engine/montecarlo.py#L235) · [Metric scope](../../engine/montecarlo.py#L115) · [Trial aggregation](../../engine/montecarlo.py#L958) · [Statistical report](../../render/report.py#L514)

**Decision and acceptance criterion.** Label nominal-only runs, exploratory assumed-variation runs, and evidence-backed tolerance runs. Declare per-input tolerance sources, dependence assumptions, checked criteria, corners, and sample counts alongside every yield. Keep empirical uncertainty separate from model uncertainty. Compare a zero-tolerance batch against the same deterministically evaluated corner envelope for all supported topology classes. Retain the separate scikit-rf and symbolic reference checks when sharing propagation between deterministic and statistical paths.

## Medium-priority findings

### 6. The editing workflow has export actions without a complete round trip

The workbench supports inserting a pad. The generated Python for that ordinary operation contained `fidelity=<Fidelity.ESTIMATED: 'ESTIMATED'>` and raised `SyntaxError` when compiled. The JSON sidecar raised `TypeError` on a chain with inline complex S data. The YAML snapshot has a deliberately narrower use as a stage-parameter patch. A round trip with an added pad and a changed RBW restored the original topology and RBW and emitted an orphan-stage warning. These three formats currently offer different recovery guarantees. Define which artifact captures an editable design and evaluated conditions, and exercise export and reload after a supported edit. Include insertion, removal, reorder, inline complex data, and changed chain-level settings. [Workbench pad edit](../../ui/app.py#L1060) · [Export actions](../../ui/app.py#L1305) · [Python and JSON exporters](../../engine/compare.py#L1170) · [Sparse YAML contract](../../engine/parts.py#L385)

### 7. The topology schema admits designs outside the solver's domain

`FilterBranch.stages` accepts the full RF node union. A branch containing a mixer validated as a `Chain`, then failed at evaluation because cascade segmentation visits top-level mixers and the branch evaluator stays in a linear domain. Chain validation already visits descendants to check IDs, while overlay matching uses the top-level stages and endpoints. A typed topology can therefore be valid to author and partially addressable or invalid to evaluate. Establish the supported child nodes at validation time and make explicit which nested parts are addressable by each operation. Preserve the structured hierarchy and the existing two-mixer scope. [Branch and node schemas](../../engine/models.py#L955) · [Chain validation](../../engine/models.py#L1381) · [Segmentation](../../engine/cascade.py#L165) · [Bank evaluation](../../engine/sparam.py#L228) · [Overlay traversal](../../engine/parts.py#L357)

### 8. The verification evidence is narrower than the specification's sign-off claim

The five fixture hashes pass at this revision. The fixture changes since the earlier review are line-ending changes when compared ignoring end-of-line whitespace. This resolves the specific committed-byte mismatch for the reviewed revision. The checksum test still compares files against a manifest in the same commit and permits a four-entry manifest. Its protection is against drift relative to that manifest. The reference assertions in the benchmark file cover v1/v2 agreement, synthetic data with a scikit-rf/Friis reference, and an analytical RC load. The specification calls for separately traceable external exports and a CI guard. No checked-in CI workflow or external reference generation record for those promised exports was found in the reviewed tree. Track fixture origin and the acceptance claim each oracle covers. Enforce fixture changes independently in CI without changing the existing fixture bytes or tolerances. [Specification verification strategy](../SPEC_v10.md#L447) · [Checksum enforcement](../../tests/test_physics_benchmarks.py#L34) · [Reference assertions](../../tests/test_physics_benchmarks.py#L52) · [Current fixture manifest](../../tests/fixture_hashes.sha256)

Phase 3 has analytical and invariant-level tests alongside scenario and rendering checks. Those establish behavior for the exercised model cases. The specified gate also calls for prior workflow evidence and human RF sign-off. The repository artifacts reviewed support software-level checks. Bench correlation, field validity, and human sign-off remain unverified by this review. [Phase 3 gate](../SPEC_v10.md#L430) · [Phase 3 tests](../../tests/test_phase3.py) · [Human sign-off requirement](../SPEC_v10.md#L396)

### 9. The executable package and source workbench are different products

A wheel build succeeded but its application payload consisted of `corede/__init__.py`. The engine, renderers, UI, presets, and data were absent. `uv run --locked corede` printed “Hello from corede!” The repository-root test setup adds the source tree to the import path, so the green test run provides no installed-artifact coverage. An explicitly documented checkout-only workflow is viable for a solo tool. If offering a wheel and console entry point, make their contents and launch behavior match that workflow. In either case, document and smoke-test the supported workbench launch and a headless evaluation from a fresh environment. [Build and test configuration](../../pyproject.toml#L17) · [Console entry point](../../src/corede/__init__.py#L1) · [Workbench launch function](../../ui/app.py#L1863)

## Strengths and review evidence

- Preserve the UI-independent engine and renderer, structured Python topology, and single-frequency-domain boundary. These make it possible to check the numerical kernel independently and to exercise the workbench state without a browser. The cross-validation and invariant suites, plus the new adversarial regressions, cover materially different kinds of failure. The green run includes the earlier review's regression cases for instability propagation, stage-local lookups, band-order invariance, rail accounting, and the same-name numeric edit. [Cross-validation](../../tests/test_cross_validation.py) · [Invariants](../../tests/test_invariants.py) · [Adversarial regressions](../../tests/test_adversarial_regressions.py)
- `UV_CACHE_DIR=/tmp/uv-cache uv run --locked pytest -q` completed with **80 passed in 36.44 s** on the available Linux environment. `sha256sum -c tests/fixture_hashes.sha256` verified **all five** entries. The test and fixture files were left untouched.
- The targeted probes used small in-memory bench networks, temporary YAML, the public report API, the workbench state, and a locally built wheel. Browser interaction, printed pagination, Windows checkout behavior, and measurement validation remain unverified.
- Lower-priority rendering issues can follow decision integrity. The print ladder contains signal and blocker traces, while the interactive ladder adds noise and device limits. The report silently substitutes a simpler diagram when system-SVG rendering fails. Selection changes also run expensive analyses in inactive tabs, because rendering and analysis share a refresh path. [Static ladder and diagram fallback](../../render/report.py#L130) · [Diagram export path](../../render/report.py#L551) · [Workbench refresh](../../ui/app.py#L874)

## Minimal reproduction of three decision failures

Run from the repository root. The inputs are synthetic and need no external data files.

```bash
uv run --locked python - <<'PY'
import re

import numpy as np

from engine.budget import BandSpec, synthesize_gain_distribution
from engine.cascade import evaluate_cascade
from engine.models import ADC, Chain, ConservatismConfig, DSA, LNA, RequirementSpec
from engine.montecarlo import run_monte_carlo
from render.report import generate_pdr_cdr_report

freqs = np.array([0.9e9, 1.0e9, 1.1e9])
amp = LNA(id="amp", gain_db=18, nf_db=2, iip3_dbm=15, iip2_dbm=40, p1db_dbm=5)
chain = Chain(name="bench", stages=[amp])
spec = RequirementSpec(
    f_min_hz=freqs[0], f_max_hz=freqs[-1], rbw_hz=1e5, rtbw_hz=20e6,
    ref_snr_db=20, target_mds_dbm=-125,
)
report = generate_pdr_cdr_report(chain, freqs, spec=spec)
print(re.search(r"<tr><td>MDS</td>.*?</tr>", report).group())
specified = chain.model_copy(update={"rbw_hz": spec.rbw_hz, "snr_min_db": spec.ref_snr_db})
print("MDS at required conditions", evaluate_cascade(specified, freqs).mds_rbw_dbm[0])

cfg = ConservatismConfig.nominal()
limits = {"NF_IEEE": 2.05}
changed = chain.model_copy(update={"stages": [amp.model_copy(update={"nf_tol_db": 6})]})
original = run_monte_carlo(chain, freqs, n_trials=200, conservatism=cfg, spec_limits=limits)
current = run_monte_carlo(changed, freqs, n_trials=200, conservatism=cfg, spec_limits=limits)
stale = generate_pdr_cdr_report(changed, freqs, conservatism=cfg, mc_result=original, spec_limits=limits)
print(re.search(r"<tr><td>NF_IEEE</td>.*?</tr>", stale).group())
print("Current yield", current.overall_yield_pct)

with_adc = chain.model_copy(update={
    "adc": ADC(id="adc", fs_hz=3e9, f_adc_bw_hz=1.5e9, v_fs_pp_v=0.4, enob=11),
    "stages": [amp, DSA(id="pad", attenuation_db=6)],
})
band = BandSpec(
    band_id="bench", f_low_hz=freqs[0], f_high_hz=freqs[-1], max_blocker_dbm=-20, n_points=30,
)
result = synthesize_gain_distribution(
    with_adc, ["pad"], [band], temp_corners=[25], min_clip_margin_db=100,
)
print("Synthesis", result.converged, result.band_clipping_margin_min_db)
PY
```
