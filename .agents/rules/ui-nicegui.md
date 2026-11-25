---
trigger: glob
globs: "src/corede/ui/*.py, src/corede/render/*.py"
description: "NiceGUI 4.x, Plotly uirevision, and pure-Python SVG visualization standards for corede."
---

# UI & Visualization Rules (`src/corede/ui/` & `src/corede/render/`)

1. **Zero Physics in `src/corede/ui/`:** `src/corede/ui/app.py` is a thin presentation layer calling `corede.engine` and `corede.render` only.
2. **Interactive Stage Strip vs. Exportable SVG:**
   - Use **native NiceGUI Quasar cards** (horizontal flex strip) for the clickable in-browser stage editor (no fragile inline JS `emitEvent` hooks inside `ui.html`).
   - Use **pure-Python Jinja2 SVG** (`src/corede/render/diagram.py`, `src/corede/render/system_diagram.py`) for crisp, deterministic, Git-diffable schematic previews and exports (zero external Go/D2 binaries).
3. **Preserve Plotly Camera Zoom:** Set `layout.uirevision = "constant"` on **every** Plotly figure in `src/corede/render/plots.py` (including the Stage-by-Stage RF Level Ladder) so slider updates never reset zoom/pan.
4. **No Lost Interactive Tuning:** Include a **"Copy Python `.model_copy` Override"** button in NiceGUI so live parameter edits can be pasted directly back into `src/corede/designs/presets/<name>.py`.
5. **NiceGUI API Accuracy:** When unsure about NiceGUI 3.x/4.x APIs, inspect the installed `nicegui/llms.md` inside `.venv` rather than guessing legacy v1/v2 syntax.