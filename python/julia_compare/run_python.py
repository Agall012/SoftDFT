"""Run a SoftDFT procedure in Python on one input, writing the same files as run_julia.jl.

    python3 python/julia_compare/run_python.py <procedure> <input.yaml> <output_dir>
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import softdft as S  # noqa: E402


def main():
    procedure, inp, outdir = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    t = time.time()
    if procedure == "iLST":
        b = S.iLST(inp)
        with open(os.path.join(outdir, "bulk.txt"), "w") as fh:
            j = lambda v: " ".join(repr(float(x)) for x in v)
            fh.write(f"rho_species {j(b.bulk.rho.species)}\n")
            fh.write(f"Pressure {float(b.bulk.Pressure[0])!r}\n")
            fh.write(f"mu_ex {j(b.bulk.mu_ex)}\n")
            fh.write(f"lng {j(b.bulk.lng)}\n")
    elif procedure == "iDFT":
        S.iDFT(inp, output_dir=outdir)
    else:
        raise SystemExit(f"unknown procedure {procedure}")
    print(f"Python {procedure} finished in {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
