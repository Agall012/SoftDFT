"""Time one evaluation of the iDFT objective (densities, functionals, Poisson).

Usage:
    python3 benchmarks/bench_objective.py [--backend numpy|cupy] [--workers N] [--repeat R]

Each run prints the grid size and the mean seconds per objective call for
three cases: a 1D brush, a small 3D salt slit and a larger 3D salt slit.
Thread count for NumPy is set by --workers (scipy.fft workers) and by the
OMP_NUM_THREADS / OPENBLAS_NUM_THREADS environment variables, which must be
set before Python starts (run_benchmarks.sh does this).  With --backend cupy
the grid arrays live on the GPU; the first call includes kernel compilation
and is not counted.
"""
import argparse
import copy
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import softdft as S                                    # noqa: E402
from softdft import backend as B                       # noqa: E402
from softdft.idft import build_iDFT, objective_dft     # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))


def salt_case(dims, bw):
    d = S.load_yaml(os.path.join(REPO, "SoftDFT", "input.yaml"))
    d = copy.deepcopy(d)
    d["geometry"]["dimensions"] = dims
    d["geometry"]["bin_width"] = [bw] * len(dims)
    return d


def brush_case():
    return S.load_yaml(os.path.join(HERE, "..", "tests", "data", "brush_ph_1d.yaml"))


def sync():
    if B.backend_name() == "cupy":
        import cupy
        cupy.cuda.Stream.null.synchronize()


def time_case(name, dataset, repeat):
    d = build_iDFT(dataset)
    problem = (d.bulk_system, d.geometry, d.fields, d.functionals, d.coulomb)
    objective_dft(problem)          # warm-up (FFT plans, CuPy kernels)
    sync()
    t = time.perf_counter()
    for _ in range(repeat):
        objective_dft(problem)
    sync()
    dt = (time.perf_counter() - t) / repeat
    npts = 1
    for n in d.geometry.NP:
        npts *= int(n)
    print(f"{name:12s} points={npts:9d}  {dt*1e3:10.2f} ms/call", flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--cases", default="brush1d,salt3d_small,salt3d_large")
    a = ap.parse_args()
    B.set_backend(a.backend, workers=a.workers)
    print(f"backend={a.backend} workers={a.workers} "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    cases = {
        "brush1d": brush_case,
        "salt3d_small": lambda: salt_case([2.0, 2.0, 10.0], 0.1),
        "salt3d_large": lambda: salt_case([4.0, 4.0, 10.0], 0.1),
    }
    for c in a.cases.split(","):
        time_case(c, cases[c](), a.repeat)


if __name__ == "__main__":
    main()
