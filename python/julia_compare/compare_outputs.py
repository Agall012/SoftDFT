"""Compare the output files that Julia and Python wrote for the same input.

    python3 python/julia_compare/compare_outputs.py <julia_dir> <python_dir> [--rtol 1e-6] [--atol 1e-9]

Every file present in both directories is read as numbers (labels and
comment lines are skipped) and compared entry by entry. A value passes when
|julia - python| <= atol + rtol * |julia|. Prints one line per file with the
largest absolute difference and exits 1 if any file fails or the two
directories hold different files of the same name with different shapes.
"""
import argparse
import os
import re
import sys

NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
SKIP = {"error_log.txt"}


def numbers(path):
    out = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            out.extend(float(tok) for tok in line.replace("(", " ").replace(")", " ")
                       .replace(",", " ").split() if NUM.match(tok))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("julia_dir")
    ap.add_argument("python_dir")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    a = ap.parse_args()
    common = sorted(set(os.listdir(a.julia_dir)) & set(os.listdir(a.python_dir)) - SKIP)
    if not common:
        print("no files in common")
        return 1
    bad = 0
    for name in common:
        x = numbers(os.path.join(a.julia_dir, name))
        y = numbers(os.path.join(a.python_dir, name))
        if len(x) != len(y):
            print(f"FAIL {name}: {len(x)} numbers in Julia, {len(y)} in Python")
            bad += 1
            continue
        worst = max((abs(u - v) for u, v in zip(x, y)), default=0.0)
        ok = all(abs(u - v) <= a.atol + a.rtol * abs(u) for u, v in zip(x, y))
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {len(x)} values, max |diff| {worst:.3g}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
