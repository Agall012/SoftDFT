"""Inhomogeneous Ising DFT (port of iDFT/).

``iDFT(input)`` solves the bulk state, builds the grid, solves the
inhomogeneous problem with Anderson mixing on ``(mu_ex_K, lng_K, Psi, PsiC)``
and writes the analysis files, as ``iDFT(input_file)`` does in Julia.
"""

from __future__ import annotations

from ..geometry import geometry_system
from ..ilst import iLST
from ..yaml_io import load_yaml
from .analysis import (brush_height, call_analysis, contact_value_theorem, degree_of_ionization,
                       excess_adsorption, get_num_species, grand_potential, load_dft_fields,
                       read_dft_fields, write_dft_fields)
from .core import (eval_external_field, objective_dft, process_guess, setup_iDFT,
                   solution_variables, solver_dft, update_dft_state)
from .functionals import FUNCTIONAL_REGISTRY
from .structures import IsingDFT

__all__ = ["iDFT", "setup_iDFT", "solver_dft", "eval_inhomogeneous", "IsingDFT",
           "call_analysis", "grand_potential", "brush_height", "degree_of_ionization",
           "update_dft_state", "solution_variables", "FUNCTIONAL_REGISTRY",
           "read_dft_fields", "write_dft_fields", "load_dft_fields"]


def eval_inhomogeneous(dft_system, write_outputs=True, output_dir=None, error_file=None,
                       verbose=False):
    res = solver_dft(dft_system, error_file=error_file, verbose=verbose)
    if write_outputs:
        call_analysis(dft_system, directory=output_dir)
    return res


def build_iDFT(source):
    """Build (but do not solve) the inhomogeneous system: bulk solve, geometry, setup."""
    dataset = load_yaml(source) if isinstance(source, str) else source
    bulk_system = iLST(dataset)
    geom = geometry_system(dataset)
    return setup_iDFT(dataset, bulk_system, geom)


def iDFT(source, write_outputs=True, output_dir=None, error_file=None, verbose=False):
    """Solve an iDFT problem from a YAML path or a parsed dict.

    Unlike Julia, outputs go to ``output_dir`` when given (default: the
    working directory, as in Julia), and ``write_outputs=False`` skips them.
    """
    d = build_iDFT(source)
    eval_inhomogeneous(d, write_outputs=write_outputs, output_dir=output_dir,
                       error_file=error_file, verbose=verbose)
    return d
