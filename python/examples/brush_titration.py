"""pH titration of a short weak-polyacid brush, warm-starting each pH from the last.

Writes out_brush_titration/summary_brush_alpha.csv (step, pH, brush_height, alpha).

    cd python && python3 examples/brush_titration.py
"""
import os
from softdft.continuation import ph_titration

here = os.path.dirname(os.path.abspath(__file__))
inp = os.path.join(here, "..", "tests", "data", "brush_ph_1d.yaml")
res = ph_titration(inp, [3.0, 4.0, 5.0, 6.0], os.path.join(here, "out_brush_titration"),
                   write_analysis=False)
print(open(os.path.join(here, "out_brush_titration", "summary_brush_alpha.csv")).read())
