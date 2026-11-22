"""Safe-ish evaluation of weaver-style expressions over (awkward) arrays.

Expressions may use numpy (``np``), awkward (``ak``), ``math`` and a few builtins,
e.g. ``np.log(part_pt / jet_pt)`` or ``(jet_pt > 500) & (jet_pt < 1000)``.
"""

from __future__ import annotations

import ast
import math
from functools import lru_cache
from typing import Any

import awkward as ak
import numpy as np

NAMESPACE: dict[str, Any] = {
    "np": np,
    "numpy": np,
    "ak": ak,
    "awkward": ak,
    "math": math,
    "len": len,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "float": float,
    "int": int,
}


@lru_cache(maxsize=1024)
def _compile(expr: str):
    return compile(ast.parse(expr.strip(), mode="eval"), "<beaver-expr>", "eval")


@lru_cache(maxsize=1024)
def variables_in(expr: str) -> frozenset[str]:
    """Names of data variables referenced by ``expr`` (excludes np/ak/math/builtins)."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        hint = " (use &, |, ~ instead of &&, ||, !)" if any(t in expr for t in ("&&", "||")) else ""
        raise ValueError(f"Invalid expression '{expr}'{hint}: {e}") from e
    names = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    return frozenset(names - NAMESPACE.keys())


def evaluate(expr: str, table: dict[str, Any]) -> Any:
    """Evaluate ``expr`` with variables taken from ``table``."""
    missing = variables_in(expr) - table.keys()
    if missing:
        raise KeyError(f"Expression '{expr}' needs unknown variables {sorted(missing)}")
    scope = {k: table[k] for k in variables_in(expr)}
    try:
        return eval(_compile(expr), {"__builtins__": {}, **NAMESPACE}, scope)  # noqa: S307
    except Exception as e:
        raise ValueError(f"Failed to evaluate '{expr}': {e}") from e


def build_new_variables(table: dict[str, Any], new_variables: dict[str, str]) -> dict[str, Any]:
    """Add derived variables to ``table`` (in place), resolving inter-dependencies."""
    pending = {k: v for k, v in new_variables.items() if k not in table}
    while pending:
        progressed = False
        for name, expr in list(pending.items()):
            if variables_in(expr) <= table.keys():
                table[name] = evaluate(expr, table)
                del pending[name]
                progressed = True
        if not progressed:
            unresolved = {k: sorted(variables_in(v) - table.keys()) for k, v in pending.items()}
            raise KeyError(f"Cannot build new_variables, missing inputs: {unresolved}")
    return table
