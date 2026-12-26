"""Run the 1D salt slit on the GPU with CuPy (needs a CUDA GPU and `pip install cupy`).

    cd python && python3 examples/gpu_backend.py
"""
import os
import softdft as S
from softdft import backend

backend.set_backend("cupy")
here = os.path.dirname(os.path.abspath(__file__))
dft = S.iDFT(os.path.join(here, "..", "tests", "data", "salt_chargedwalls_1d.yaml"),
             write_outputs=False)
print("converged:", dft.solver_result.converged)
