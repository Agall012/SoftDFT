#!/usr/bin/env bash
# Run bench_objective.py with 1, 2 and 4 threads on the CPU, then on the GPU if CuPy is installed.
set -e
cd "$(dirname "$0")"
for n in 1 2 4; do
  OMP_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n MKL_NUM_THREADS=$n python3 bench_objective.py --workers $n "$@"
done
if python3 -c "import cupy" 2>/dev/null; then
  python3 bench_objective.py --backend cupy "$@"
else
  echo "CuPy not installed: GPU run skipped"
fi
