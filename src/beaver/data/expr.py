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


# --------------------------------------------------------------------------- native compilation

_UNARY = {
    "log": "log",
    "log10": "log10",
    "log1p": "log1p",
    "exp": "exp",
    "sqrt": "sqrt",
    "abs": "abs",
    "absolute": "abs",
    "fabs": "abs",
    "tanh": "tanh",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "arcsinh": "arcsinh",
    "arccosh": "arccosh",
    "arctanh": "arctanh",
    "arctan": "arctan",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "sinh": "sinh",
    "cosh": "cosh",
    "sign": "sign",
    "isnan": "isnan",
    "isfinite": "isfinite",
    "logical_not": "not",
    "asinh": "arcsinh",
    "acosh": "arccosh",
    "atanh": "arctanh",
    "atan": "arctan",
}
_BINARY = {
    "hypot": "hypot",
    "arctan2": "arctan2",
    "atan2": "arctan2",
    "minimum": "minimum",
    "maximum": "maximum",
    "power": "pow",
    "mod": "mod",
    "remainder": "mod",
    "logical_and": "and",
    "logical_or": "or",
}
_BINOPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Pow: "pow",
    ast.Mod: "mod",
    ast.BitAnd: "and",
    ast.BitOr: "or",
}
_CMPS = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}
_CONSTS = {"pi": math.pi, "e": math.e, "inf": math.inf, "nan": math.nan}
_MODULES = {"np", "numpy", "math", "ak", "awkward"}


class Unsupported(Exception):
    """Expression uses a construct the native engine does not implement."""


class _Compiler:
    def __init__(self):
        self.program: list[tuple[str, list[int], float, str]] = []
        self.names: dict[str, int] = {}
        self.inputs: set[str] = set()

    def emit(self, op: str, args=(), value: float = 0.0, name: str = "") -> int:
        self.program.append((op, list(args), float(value), name))
        return len(self.program) - 1

    def var(self, name: str) -> int:
        if name not in self.names:
            self.inputs.add(name)
            self.names[name] = self.emit("col", name=name)
        return self.names[name]

    def node(self, n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return self.node(n.body)
        if isinstance(n, ast.Name):
            if n.id in NAMESPACE:
                raise Unsupported(n.id)
            return self.var(n.id)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool)):
            return self.emit("const", value=float(n.value))
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id in _MODULES
        ):
            if n.attr in _CONSTS:
                return self.emit("const", value=_CONSTS[n.attr])
            raise Unsupported(f"{n.value.id}.{n.attr}")
        if isinstance(n, ast.UnaryOp):
            a = self.node(n.operand)
            if isinstance(n.op, ast.USub):
                return self.emit("neg", [a])
            if isinstance(n.op, ast.UAdd):
                return a
            if isinstance(n.op, (ast.Invert, ast.Not)):
                return self.emit("not", [a])
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            return self.emit(_BINOPS[type(n.op)], [self.node(n.left), self.node(n.right)])
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMPS:
            return self.emit(
                _CMPS[type(n.ops[0])], [self.node(n.left), self.node(n.comparators[0])]
            )
        if isinstance(n, ast.Call):
            return self.call(n)
        raise Unsupported(ast.dump(n)[:80])

    def call(self, n: ast.Call) -> int:
        f = n.func
        if isinstance(f, ast.Name) and f.id == "abs":
            fname = "abs"
        elif (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and f.value.id in _MODULES
        ):
            fname = f.attr
        else:
            raise Unsupported("call")
        kw = {k.arg: k.value for k in n.keywords}
        args = n.args
        if fname in ("sum", "num", "count") and len(args) == 1:
            axis = kw.pop("axis", None)
            if axis is not None and not (isinstance(axis, ast.Constant) and axis.value in (1, -1)):
                raise Unsupported("reduction axis")
            if kw:
                raise Unsupported("kwargs")
            return self.emit("sum" if fname == "sum" else "count", [self.node(args[0])])
        if kw:
            raise Unsupported("kwargs")
        if fname in ("ones_like", "zeros_like") and len(args) == 1:
            return self.emit(fname, [self.node(args[0])])
        if fname in _UNARY and len(args) == 1:
            return self.emit(_UNARY[fname], [self.node(args[0])])
        if fname in _BINARY and len(args) == 2:
            return self.emit(_BINARY[fname], [self.node(a) for a in args])
        if fname == "where" and len(args) == 3:
            return self.emit("where", [self.node(a) for a in args])
        if fname == "clip" and len(args) == 3:
            x, lo, hi = (self.node(a) for a in args)
            return self.emit("minimum", [self.emit("maximum", [x, lo]), hi])
        raise Unsupported(fname)


def compile_program(new_variables: dict[str, str], selection: str | None = None):
    """Compile new_variables (+ selection) into a native program.

    Returns ``(program, inputs, outputs, selection_register)`` where ``outputs`` maps each new
    variable to its register; raises ``Unsupported`` if any expression cannot be compiled.
    """
    c = _Compiler()
    pending = dict(new_variables)
    outputs: dict[str, int] = {}
    # dependency order: a new variable is compiled once its inputs are known names
    while pending:
        progressed = False
        for name, expr in list(pending.items()):
            deps = variables_in(expr)
            if all(d in outputs or d not in new_variables for d in deps):
                reg = c.node(ast.parse(expr.strip(), mode="eval"))
                outputs[name] = reg
                c.names[name] = reg
                del pending[name]
                progressed = True
        if not progressed:
            raise KeyError(f"Circular or unresolved new_variables: {sorted(pending)}")
    sel = c.node(ast.parse(selection.strip(), mode="eval")) if selection else None
    return c.program, sorted(c.inputs), outputs, sel


def native_new_variables(
    table: dict[str, Any], new_variables: dict[str, str], selection: str | None
):
    """Evaluate new_variables and the selection mask with the Rust engine.

    Returns ``(table_with_new_variables, mask_or_None)``; raises ``Unsupported`` if not compilable.
    """
    import beaver_native

    from .kernels import get_content_and_offsets

    program, inputs, outputs, sel = compile_program(new_variables, selection)
    missing = [n for n in inputs if n not in table]
    if missing:
        raise KeyError(f"new_variables/selection need unknown variables {missing}")
    nrows = len(next(iter(table.values())))
    args = []
    for name in inputs:
        a = table[name]
        if isinstance(a, ak.Array) and a.ndim == 2:
            co = get_content_and_offsets(a)
            if co is None:
                raise Unsupported(f"layout of '{name}'")
            args.append((name, np.ascontiguousarray(co[0], dtype=np.float32), co[1]))
        elif (isinstance(a, ak.Array) and a.ndim == 1) or (
            isinstance(a, np.ndarray) and a.ndim == 1
        ):
            args.append(
                (
                    name,
                    np.ascontiguousarray(
                        ak.to_numpy(a) if isinstance(a, ak.Array) else a, dtype=np.float32
                    ),
                    None,
                )
            )
        else:
            raise Unsupported(f"type of '{name}'")
    regs = list(outputs.values()) + ([sel] if sel is not None else [])
    results = beaver_native.eval_program(program, args, regs, nrows)
    out = dict(table)
    for (name, _), (values, offsets) in zip(outputs.items(), results, strict=False):
        out[name] = values if offsets is None else _jagged(values, offsets)
    mask = results[-1][0] != 0 if sel is not None else None
    return out, mask


def _jagged(content: np.ndarray, offsets: np.ndarray) -> ak.Array:
    layout = ak.contents.ListOffsetArray(ak.index.Index64(offsets), ak.contents.NumpyArray(content))
    return ak.Array(layout)
