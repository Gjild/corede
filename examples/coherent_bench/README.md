# Wideband coherent receiver bench

This Corede SystemSuite describes an eight-channel, 5 MHz–18 GHz instrument for cabled waveform characterization. It has three independently tunable receiver boards, a common reference and sample clock, and a shared acquisition backplane. Use it to review how a frequency partition changes sensitivity and linearity, inspect the member chains and their coherence assumptions, and track the bench evidence needed to qualify a capture.

Open [bench-a.corede-suite.json](bench-a.corede-suite.json) through **Open File**, or launch `uv run corede ui --workspace-dir examples/coherent_bench` and select it in **Workspace Files**. Start in **Evaluate** to see the full set of obligations. Open an embedded design from **Receivers** for its cascade, frequency plan, gain states, and member coherence.

## Receiver partition

| Board | Modeled tuning centers | Synchronous channels | Signal path |
| --- | --- | ---: | --- |
| Direct sampling | 5 MHz–1.10 GHz | 2 | Input coupling and gain, ganged attenuation, driver, 1.22 GHz anti-alias lowpass, balun, ADC. Digital tuning selects the analysis window. |
| Tuned single conversion | 0.90–6.35 GHz | 2 | RF gain, local calibration injection, ten-branch filter bank, high-side tuned LO to a fixed 450 MHz IF, IF gain and filtering, ADC. |
| Microwave dual conversion | 6.06–18.00 GHz | 4 | RF gain, local calibration injection, five-branch filter bank, high-side tuned LO to 3.2 GHz, roofing filter and first-IF gain, 2.4 GHz fixed LO to 800 MHz, final IF and ADC. |

The standalone center ranges overlap. A uses **1.00 and 6.15 GHz** crossovers. B uses **1.05 and 6.25 GHz**. The higher-frequency board owns the exact shared endpoint. The two-sided checks inspect both boards there. The microwave path's first LO spans 9.26–21.20 GHz across its standalone center range, and the midband LO spans 1.35–6.80 GHz. The translated paths have one spectral inversion. All boards model a 3 GS/s ADC, a 1.5 GHz first Nyquist boundary, and a 9 GHz analog input bandwidth. These are center-frequency and component-class checks. Capture also depends on the filter response, image and alias rejection, stimulus level, clocking, and digital configuration.

The converter model and nominal power are representative of a 3 GS/s converter class. The receiver gains, temperature coefficients, noise parameters, intercepts, and return losses are engineering estimates. The public parts below establish plausibility of the component classes and desired-signal frequency ranges. A complete design would need applicable measured data at the specific ports, frequencies, biases, impedances, and temperatures. The first images extend to 7.25 GHz and 24.40 GHz respectively on the translating paths, so image-frequency characterization must cover beyond the desired-signal bands.

| Modeled block | Public reference for scale |
| --- | --- |
| Broadband gain | The ADL8101 illustrates an amplifier that covers the low-frequency input, the HMC8410 illustrates midband gain, and the ADL8105 illustrates a microwave input amplifier. [ADL8101](https://www.analog.com/en/products/adl8101.html) · [HMC8410](https://www.analog.com/en/products/hmc8410lp2fe.html) · [ADL8105](https://www.analog.com/en/products/adl8105.html) |
| Mixing | The LTC5562 illustrates the midband active-conversion class. The MM1-0626SSM-2 illustrates the port ranges and LO drive of the first microwave converter. [LTC5562](https://www.analog.com/en/products/ltc5562.html) · [MM1-0626SSM-2](https://markimicrowave.com/products/surface-mount/mixers/mm1-0626ssm-2/) |
| Digitizing and synchronization | The modeled ADC uses the AD9208 class for sample rate, analog bandwidth, noise density, and per-channel power. The HMC7044B family illustrates shared clock and SYSREF distribution. [AD9208](https://www.analog.com/en/products/AD9208.html) · [HMC7044B](https://www.analog.com/en/products/hmc7044b.html) |

## Study brief

| Requirement | Authored condition and evidence |
| --- | --- |
| 5 MHz–18 GHz tuning | Contiguous allocated centers in separate dwells. Move the calibrated launch to mate directly with the selected 50 Ω board input. If the fixture adds a feed or selector past the calibrated plane, update the plane mapping and characterize its transfer before using member-input values there. |
| Narrow window | 2 MHz occupied and 250 kHz guard on each side, including the 5 MHz endpoint. Measure the complete window in one 25 °C dwell, with ≤2 dB gain variation and no clipping or aliasing. |
| Wide window | 100 MHz occupied and 5 MHz guard on each side at centers from 100 MHz to 18 GHz. The same 25 °C criterion applies at all centers and on both sides of each static crossover. |
| Sampled sensitivity and linearity | Fixed brief regions of 5 MHz–1 GHz, 1–6.15 GHz, and 6.15–18 GHz, with respective maximum MDS of −118, −117, and −115 dBm and minimum thermal SFDR3 of 80, 78, and 76 dB. Shared endpoints are checked against both adjacent limits. The brief fixes a 10 kHz RBW, 10 dB reference SNR, 50 Ω and 290 K source, −75 dBm available stimulus, nominal gain, and 0/25/55 °C corners. Applicable estimated inputs are admitted provisionally. Both crossover pairs are on the grid. |
| Static MDS step | ≤2.5 dB at each crossover, based on matched two-sided samples at the same temperature, plane, and stimulus settings. |
| Simultaneous capture | Independent leads around 250 MHz, 2.4 GHz, and 12 GHz with ±10 MHz of tuning tolerance. All three boards use the 12 dB pad state and share the clock and backplane. Distinct tuner assignment and measured joint operation have separate obligations. |
| Coherence and headroom | Target residual magnitude spread ≤0.5 dB and phase spread ≤3° after calibration within a window. Review a ≥6 dB member die-pin headroom target with a −24 dBm conducted CW tone 12 MHz above each member's reference center, at 55 °C with 12 dB attenuation. Establish the full capture and phase-transfer criteria with bench evidence. |
| 12 V chassis inlet | ≤75 W at the 25 °C steady conditions. Five included owners are the direct, midband and microwave boards, the clock and sync module, and the backplane. Nominal estimates are 9, 12, 28, and 4 W for the three boards and clock, plus 17 W stepped or 21 W concurrent for the backplane. The ledger is at the inlet and includes power conversion in its estimates. |

The 10 kHz thermal reference at 290 K is −133.975 dBm. Adding 10 dB reference SNR gives −123.975 dBm before input-referred receiver and ADC noise. The three MDS limits therefore correspond to total equivalent degradation budgets of roughly 6, 7, and 9 dB. Thermal SFDR3 is an analog third-order and noise result at the specified RBW. ADC fixed spurs and usable wideband dynamic range require additional checks.

## Coherence and member checks

The shared 3 GHz clock feeds all eight channels and references the digitizers to a common timebase. The model includes per-board LO and ADC clock distribution, channel-relative delays, clock-skew drift, and ganged attenuation. The two translating boards have independent LO chains deriving frequency references from the chassis. Their internal calibration tap is after the first RF gain block. The full input path needs external calibration at the launch, and phase repeatability after a retune or power cycle needs its own evidence. LO-tree drive values describe the selected reference tuning. Actual tune-range drive, phase-noise correlation, and deterministic acquisition latency remain characterization items. [Corede coherence model](../../docs/SPEC.md#83-common-path-coherence)

The direct member defaults to a 2 MHz RTBW to cover its 5 MHz endpoint. The translating members default to 100 MHz RTBW. The modeled RF delay excursions at half those bandwidths are 0.010°, 0.630°, and 0.756° respectively. The 100 MHz wide case starts at 100 MHz and gives a corresponding direct-board delay excursion of 0.504°. The named 55 °C headroom spots each give more than 8 dB of estimated die-pin margin. Use **Frequency Plan** to inspect image bands, **Coherence & Array** for delay and clock-skew terms, and the member headroom and spur audits for their recorded stimulus and tuning scope. Treat the array-bearing plots as outside the cabled instrument's scope.

The regression probes the 5 MHz guard edges, both sides of both crossover options, representative filter-bank edges, and the 18 GHz edge. It holds each LO and bank selection fixed over a dwell, maps the entire window into the first Nyquist zone, and checks ≤2 dB modeled gain variation at those points. The direct ADC sees 3.75–6.25 MHz at the narrow low edge. The two translated wide windows map to 395–505 MHz and 745–855 MHz. A swept center result alone cannot establish in-dwell flatness. The RF filter banks retain off-path leakage warnings, and the microwave model flags reactive image termination. Use image and alias measurements to qualify those paths. [Frequency translation and validation scope](../../docs/SPEC.md#53-frequency-translation-segment-launch-and-phase)

## Expected review outcome

| Governing numerical finding | A | B |
| --- | ---: | ---: |
| Worst sampled MDS · low region | −119.32 dBm | −119.32 dBm |
| Worst sampled MDS · middle region | −120.44 dBm | −119.99 dBm |
| Worst sampled MDS · upper region | −120.13 dBm | −120.13 dBm |
| Minimum sampled thermal SFDR3 · low region | 90.42 dB | 91.58 dB |
| Minimum sampled thermal SFDR3 · middle region | 86.29 dB | 90.07 dB |
| Minimum sampled thermal SFDR3 · upper region | 86.24 dB | 86.24 dB |
| Largest absolute static MDS step | 0.77 dB | 0.78 dB |
| Worst nominal chassis estimate | 74 W | 74 W |

Both candidates pass the allocation and tuner-assignment checks. All numerical findings in the table are provisional. B improves the middle-region minimum thermal SFDR3 by about 3.78 dB at the cost of about 0.45 dB in that region's worst sampled MDS. The candidate-specific limiting coordinates can differ, so compare the exact paired values as well as the extrema. Defer the crossover choice until the measured guarded windows, phase-transfer repeatability, and chassis power bound are available. The remaining evidence also includes the joint capture, gain-state behavior, cross-channel calibration, and image and alias checks. [SystemSuite governing methods](../../docs/corede_system_suite_spec.md#24-governing-methods)

## Run and replay the trade

Generate both candidates into a working directory from the repository root. A is also checked in and can be opened directly. The script forks its identity for B and changes the route endpoints and seam records together. The brief, embedded designs, states, and power ledger stay the same.

```bash
uv run python -m examples.coherent_bench.build bench-run
uv run corede eval --suite bench-run/bench-a.corede-suite.json --verbose --results bench-run/a.suite-result.json
uv run corede report --suite-result bench-run/a.suite-result.json --out bench-run/a.html

uv run corede compare-suite --a bench-run/bench-a.corede-suite.json --b bench-run/bench-b.corede-suite.json \
  --brief-from a --decision defer --decisive-metric seam_wide \
  --rationale "Compare both guarded crossover windows and phase transfer on the bench before selecting a partition." \
  --out bench-run/trade.suite-comparison.json --replay-bundle bench-run/trade.suite-replay.json
uv run corede replay bench-run/trade.suite-replay.json --strict
```

In the browser, open both editable files and compare them in **Review → A/B Trade Comparison** using A's brief. Use **Review → Strict Replay** to open the exported replay bundle. A full member report can be generated after exporting the selected receiver as a standalone design.

## Evolve the example

Edit `receivers.py` for the embedded members and `build.py` for the system and its common brief. Regenerate A and replace the checked-in snapshot and the [browser guide's downloadable copy](../../src/corede/ui/guide/bench-a.corede-suite.json). If the example results change, update the guide's expected results and figures. Keep the tuning-center support, window observations, member calibration scope, and measured versus modeled provenance explicit when extending the design. The regression checks snapshot reproducibility, exact-point member parity and coherence, fixed-dwell window probes, evidence gates, and replay.

```bash
uv run pytest -q tests/test_coherent_bench_example.py
```
