"""Switches that keep the Python port bit-for-bit faithful to the Julia code.

A code review of the Julia sources (Dec 2026) found places where the Julia code
very likely does something other than what was intended.  The Python port
reproduces the Julia behaviour by default, so the two codes give the same
numbers and can be compared directly.  Each place is marked in the source with
a comment that starts ``JULIA-COMPAT(<name>)``.

Set a flag to ``False`` to get the corrected behaviour instead, for example::

    from softdft import compat
    compat.FIXED_COORDINATE_SLOT = False

When the Julia code is fixed, flip the matching default here so both stay in
step.  The three flags below were fixed in Julia in Dec 2026 (branch
fix-review-bugs) and now default to ``False``; set one to ``True`` to reproduce
the old Julia numbers.

Flags
-----
FIXED_COORDINATE_SLOT
    Julia reads a grafted segment's grid point as ``coordinates[1][seg_i]``
    (element ``seg_i`` of segment 1's coordinate tuple) instead of
    ``coordinates[seg_i]``.  In 1D with segment 1 grafted the two agree; in
    3D, or when another segment is grafted, Julia indexes a different grid
    point.  Used in update_spatial_structures, compute_neutrality_shift,
    get_num_species, excess_adsorption, monomerbead handle_fixed and
    SoftMC's electroneutrality.
GC_INDEX_SWAP
    Two places index the child propagator ``gC`` with the child-slot and
    parent-state indices swapped (``parent_propagators.jl`` line 150 and
    ``freely_jointed/handle_fixed.jl`` line 55).  This only matters for
    branched chains or when the first free segment has no children.
SOFTMC_FIELD_WITHOUT_PSI
    SoftMC builds the one-body field from ``mu_ex_K + Ext + delta_muH`` and
    leaves out the mean electrostatic potential ``(Psi + PsiC) * valence``
    that iDFT includes.
"""

FIXED_COORDINATE_SLOT = False
GC_INDEX_SWAP = False
SOFTMC_FIELD_WITHOUT_PSI = False


def julia_index(shape_py, nd_spatial, jl_indices):
    """Translate a (possibly partial) 1-based Julia index into a Python index.

    The Python arrays use the layout ``(nonspatial reversed..., spatial...)``
    for a Julia array of shape ``(spatial..., nonspatial...)``.  Julia allows
    fewer indices than dimensions; the last index then runs linearly
    (column-major) over the remaining trailing dimensions.  This helper
    reproduces that rule so the ``JULIA-COMPAT`` paths index exactly the
    element Julia would.  Raises ``IndexError`` where Julia would raise a
    ``BoundsError``.
    """
    n_non = len(shape_py) - nd_spatial
    spatial = tuple(shape_py[n_non:])
    nonspatial_jl = tuple(reversed(shape_py[:n_non]))
    shape_jl = spatial + nonspatial_jl
    nd = len(shape_jl)
    jl = list(int(i) for i in jl_indices)
    if len(jl) > nd:
        extra = jl[nd:]
        if any(e != 1 for e in extra):
            raise IndexError(f"Julia index {jl_indices} out of bounds for {shape_jl}")
        jl = jl[:nd]
    if len(jl) < nd:
        head = jl[:-1]
        last = jl[-1] - 1
        trailing = shape_jl[len(head):]
        total = 1
        for t in trailing:
            total *= t
        if not 0 <= last < total:
            raise IndexError(f"Julia index {jl_indices} out of bounds for {shape_jl}")
        tail = []
        for t in trailing:
            tail.append(last % t + 1)
            last //= t
        jl = head + tail
    for i, (v, n) in enumerate(zip(jl, shape_jl)):
        if not 1 <= v <= n:
            raise IndexError(f"Julia index {jl_indices} out of bounds for {shape_jl}")
    z = [v - 1 for v in jl]
    sp = z[:nd_spatial]
    non = z[nd_spatial:]
    return tuple(reversed(non)) + tuple(sp)
