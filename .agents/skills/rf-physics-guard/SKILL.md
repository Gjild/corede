---
name: rf-physics-guard
description: Runs the full corede RF physics verification gate (scikit-rf cross-validation, Bosma/sympy checks, hypothesis invariants, immutable benchmark integrity check) and prepares a line-by-line human physics sign-off summary. Invoke via /rf-physics-guard before closing any implementation milestone.
---

# RF Physics Verification Gate (`/rf-physics-guard`)

Follow these steps in order whenever verifying `src/corede/engine/` changes or closing a phase gate:

1. **Check Immutable Benchmark Integrity:**
   - Run `git status --short tests/test_physics_benchmarks.py tests/fixtures/` and `git diff tests/test_physics_benchmarks.py tests/fixtures/`.
   - If any locked fixture or benchmark assertion was altered, stop immediately and alert the user.

2. **Run the Full Verification Suite via `uv`:**
   - Execute `uv run pytest -v` and confirm all four test layers pass with zero skipped tests:
     - `tests/test_cross_validation.py` (`scikit-rf` `cascade_list()`, Bosma uniform-$T_{\text{phys}}$ scalar identity, `sympy` mixed-$T_{\text{phys}}$ & mixer refs)
     - `tests/test_invariants.py` (`hypothesis` physical conservation laws, including standalone mismatched $50\,\Omega$ LNA $IIP_3$ identity and closed-sum $100\%$ attribution)
     - `tests/test_physics_benchmarks.py` (locked `<0.05 dB` fixtures)
     - `tests/test_integration.py` (end-to-end chains, native mutations, ID-aligned A/B diffing, `.s2p` override safety)

3. **Audit for Silent Fallbacks & Anti-Patterns:**
   - Scan `src/corede/engine/` for forbidden patterns: `cumprod` on stage $G_T$, $T$-matrix inversion (`inv` on transfer matrices), silent active $|\Gamma|$ clamping, bare `python`/`pytest` calls, or `nicegui` imports inside `src/corede/engine/` or `src/corede/render/`.
   - Verify every new solver boundary condition emits a structured `AuditWarning`.

4. **Produce the Human Physics Sign-Off Summary:**
   - List each modified physics function in `src/corede/engine/` with its exact file path, line numbers, cited textbook/spec equation, and maximum numerical delta against `scikit-rf` / `sympy` / fixtures so the human RF engineer can perform a fast line-by-line sign-off.