"""Salt between two oppositely charged hard walls (1D), as SoftDFT/input.yaml in 1D.

    cd python && python3 examples/salt_slit.py
"""
import os
import softdft as S

here = os.path.dirname(os.path.abspath(__file__))
inp = os.path.join(here, "..", "tests", "data", "salt_chargedwalls_1d.yaml")
dft = S.iDFT(inp, output_dir=os.path.join(here, "out_salt_slit"))
print("converged:", dft.solver_result.converged, "iterations:", int(dft.solver_result))
