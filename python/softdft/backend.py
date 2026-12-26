"""Array backend used by the grid (iDFT) code.

Everything that touches large spatial arrays goes through :data:`xp` (the
array module) and :func:`fftn` / :func:`ifftn`.  The default is NumPy with
``scipy.fft``.  Calling :func:`set_backend("cupy")` swaps both for CuPy, so
the same code can run on a GPU once CuPy is installed.  The small bulk (iLST)
calculations always use NumPy.

Julia's FFTW plans ``plan_fft!`` / ``plan_ifft!`` use the same conventions as
``scipy.fft.fftn`` / ``ifftn`` (unnormalised forward, 1/N backward).
"""

from __future__ import annotations

import numpy as _np

try:  # scipy.fft is faster than numpy.fft and supports workers
    import scipy.fft as _sfft
except Exception:  # pragma: no cover - scipy is a hard dependency in practice
    _sfft = None

xp = _np
_name = "numpy"
_workers = None


def set_backend(name: str = "numpy", workers: int | None = None) -> None:
    """Select the array backend: ``"numpy"`` (default) or ``"cupy"``.

    ``workers`` sets the number of threads scipy.fft may use (NumPy only).
    """
    global xp, _name, _workers
    name = name.lower()
    if name == "numpy":
        xp = _np
    elif name == "cupy":
        import cupy  # noqa: F401  (raises ImportError when unavailable)
        xp = cupy
    else:
        raise ValueError(f"Unknown backend '{name}'. Use 'numpy' or 'cupy'.")
    _name = name
    _workers = workers


def backend_name() -> str:
    return _name


def fftn(a):
    """Forward n-dimensional FFT over all axes (in Julia: ``plan_fft! * a``)."""
    if _name == "cupy":
        return xp.fft.fftn(a)
    if _sfft is not None:
        return _sfft.fftn(a, workers=_workers)
    return _np.fft.fftn(a)


def ifftn(a):
    """Inverse n-dimensional FFT over all axes (in Julia: ``plan_ifft! * a``)."""
    if _name == "cupy":
        return xp.fft.ifftn(a)
    if _sfft is not None:
        return _sfft.ifftn(a, workers=_workers)
    return _np.fft.ifftn(a)


def fftn_batch(a, nd: int):
    """FFT over the last ``nd`` axes of ``a`` (leading axes are a batch)."""
    axes = tuple(range(a.ndim - nd, a.ndim))
    if _name == "cupy":
        return xp.fft.fftn(a, axes=axes)
    if _sfft is not None:
        return _sfft.fftn(a, axes=axes, workers=_workers)
    return _np.fft.fftn(a, axes=axes)


def ifftn_batch(a, nd: int):
    """Inverse FFT over the last ``nd`` axes of ``a``."""
    axes = tuple(range(a.ndim - nd, a.ndim))
    if _name == "cupy":
        return xp.fft.ifftn(a, axes=axes)
    if _sfft is not None:
        return _sfft.ifftn(a, axes=axes, workers=_workers)
    return _np.fft.ifftn(a, axes=axes)


def to_numpy(a):
    """Return a NumPy copy of an array from any backend."""
    if _name == "cupy" and not isinstance(a, _np.ndarray):
        return xp.asnumpy(a)
    return _np.asarray(a)
