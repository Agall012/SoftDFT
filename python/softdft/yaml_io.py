"""YAML loading that matches Julia's YAML.jl on numbers.

PyYAML follows YAML 1.1 and reads ``1e-3`` (no decimal point) as a string,
while YAML.jl reads it as a Float64.  SoftDFT inputs use that notation
(``damping: 1e-3``), so the loader here resolves such scalars as floats.
"""

from __future__ import annotations

import re

import yaml


class _Loader(yaml.SafeLoader):
    pass


_FLOAT_RE = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
    re.X,
)

_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float", _FLOAT_RE, list("-+0123456789.")
)


def load_yaml(path: str) -> dict:
    """Load a SoftDFT input file into a plain ``dict``."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.load(fh, Loader=_Loader)
    return data if data is not None else {}


def loads_yaml(text: str) -> dict:
    data = yaml.load(text, Loader=_Loader)
    return data if data is not None else {}
