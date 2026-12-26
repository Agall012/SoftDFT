"""Printing helpers that reproduce Julia's ``string(x)`` for the values the
phase-equilibria code writes, so CSV files can be compared line by line.

Julia prints a ``Float64`` with the shortest digits that round-trip (Ryu),
the same digits as Python's ``repr``, but lays them out differently:
``1.0e-5`` (Python ``1e-05``), ``100000.0``, ``1.0e6``.  Julia uses the plain
form when the decimal exponent ``pt`` (value = 0.d1d2... x 10^pt) satisfies
``-4 < pt <= 6`` (``Base.Ryu.writeshortest`` with ``precision = -1``).
"""

from __future__ import annotations

import math

import numpy as np

#: Set to False to silence the progress output that the Julia code prints.
VERBOSE = True


def jprint(*args):
    if VERBOSE:
        print(*args)


def julia_float_str(x) -> str:
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    sign = "-" if x < 0 else ""
    r = repr(abs(x))  # shortest round-trip digits
    mant, _, exp = r.partition("e")
    e = int(exp) if exp else 0
    ip, _, fp = mant.partition(".")
    digits = (ip + fp).lstrip("0")
    # position of the decimal point relative to the first significant digit
    if ip.strip("0"):
        pt = len(ip.lstrip("0")) + e
    else:
        pt = -(len(fp) - len(fp.lstrip("0"))) + e
    digits = digits.rstrip("0") or "0"
    olength = len(digits)
    if -4 < pt <= 6:
        if pt <= 0:
            return sign + "0." + "0" * (-pt) + digits
        if pt >= olength:
            return sign + digits + "0" * (pt - olength) + ".0"
        return sign + digits[:pt] + "." + digits[pt:]
    frac = digits[1:] or "0"
    return f"{sign}{digits[0]}.{frac}e{pt - 1}"


def julia_str(v) -> str:
    """``string(v)`` as Julia would print it, for the scalar types used here."""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return julia_float_str(v)
    return str(v)


def julia_vec_str(v) -> str:
    """``println(x)`` of a ``Vector{Float64}``: ``[1.0, 2.0e-5]``."""
    return "[" + ", ".join(julia_float_str(a) for a in np.asarray(v).ravel()) + "]"
