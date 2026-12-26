# SoftDFT in Python

A Python port of the Julia packages in this repository: SoftDFT (bulk iLST,
inhomogeneous iDFT, phase equilibria, continuation) and SoftMC (SC-iDFT single-chain
Monte Carlo). It reads the same YAML inputs and writes the same output files, so
results can be compared line by line with the Julia code.

## Install

```bash
cd python
pip install -e .            # numpy, scipy, pyyaml
pip install -e ".[test]"    # adds pytest
pip install cupy            # optional, for the GPU backend
```

## Use

```python
import softdft as S

bulk = S.iLST("../SoftDFT/test_input.yaml")       # bulk state
dft = S.iDFT("../SoftDFT/test_input.yaml")        # inhomogeneous solve, writes the analysis files
print(dft.solver_result.converged)

sc = S.SCMF("tests/data/scmf_test.yaml", seed=1)   # SC-iDFT

from softdft.continuation import ph_titration     # Python addition: pH sweep with warm starts
ph_titration("tests/data/brush_ph_1d.yaml", [3, 4, 5, 6], "out")

from softdft import backend
backend.set_backend("numpy", workers=4)           # threaded FFTs
backend.set_backend("cupy")                       # GPU (untested here, see PORTING.md)
```

`examples/` has runnable scripts, `benchmarks/` times the objective with different
thread counts and on the GPU.

## Comparing with Julia

`julia_compare/` runs one input through both codes and compares every output file. On
the bulk state, a 1D and a 3D salt slit, a 25-segment brush and the topical review's
brush the two agree to the solver tolerance; see `julia_compare/README.md`.

## Tests

```bash
cd python && python3 -m pytest -q
```

The tests compare against Julia output files kept in `tests/data` (a 3D salt slit and
two binodal curves) and check internal consistency elsewhere. See `PORTING.md` for the
conventions, the places where the port keeps known Julia bugs behind switches in
`softdft/compat.py`, and what has and has not been compared with Julia.
