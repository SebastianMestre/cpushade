# This module is AI generated.
from __future__ import annotations

import cpushade.core as core

_PREC = {
    "<": 1,
    ">": 1,
    "+": 2,
    "-": 2,
    "*": 3,
    "/": 3,
}


def format_stmt(stmt: core.Stmt) -> str:
    return _stmt(stmt, 0)


def _stmt(stmt: core.Stmt, indent: int) -> str:
    pad = "  " * indent
    match stmt:
        case core.Block(items):
            return _braces(pad, items, indent)
        case core.Store(index, value):
            return f"{pad}r{index} = {_expr(value)}"
        case core.If(condition, true_case, false_case):
            true_body = _items(true_case.items, indent + 1)
            false_body = _items(false_case.items, indent + 1)
            return (
                f"{pad}if {_expr(condition)} "
                f"{_brace_body(pad, true_body)} else {_brace_body(pad, false_body)}"
            )
        case core.Rep(count, body):
            return f"{pad}rep {count} {_brace_body(pad, _items(body.items, indent + 1))}"
        case _:
            raise TypeError(f"unknown statement {stmt!r}")


def _braces(pad: str, items: list[core.Stmt], indent: int) -> str:
    return f"{pad}{_brace_body(pad, _items(items, indent + 1))}"


def _brace_body(pad: str, body: str) -> str:
    if not body:
        return "{}"
    return "{\n" + body + "\n" + pad + "}"


def _items(items: list[core.Stmt], indent: int) -> str:
    return "\n".join(_stmt(item, indent) for item in items)


def _expr(expr: core.Expr, parent: int = 0, right: bool = False) -> str:
    match expr:
        case core.Register(index):
            return f"r{index}"
        case core.Const(value):
            return format(value, ".12g")
        case core.Call(func, args):
            rendered = ", ".join(_expr(arg) for arg in args)
            return f"{func}({rendered})"
        case core.Op(op, lhs, rhs):
            prec = _PREC[op]
            text = f"{_expr(lhs, prec, False)} {op} {_expr(rhs, prec, True)}"
            if prec < parent or (right and prec == parent):
                return f"({text})"
            return text
        case _:
            raise TypeError(f"unknown expression {expr!r}")


def _dump() -> None:
    from pathlib import Path

    from cpushade.harness import compile_program
    from cpushade.raymarch_vec import OUTPUTS as VEC_OUTPUTS
    from cpushade.raymarch_vec import UNIFORMS as VEC_UNIFORMS
    from cpushade.raymarch_vec import VARYINGS as VEC_VARYINGS
    from cpushade.raymarch_vec import program as vector
    from cpushade.raymarcher import OUTPUTS, UNIFORMS, VARYINGS
    from cpushade.raymarcher import program as scalar

    out = Path(__file__).resolve().parents[2] / "lowered"
    out.mkdir(exist_ok=True)
    programs = (
        ("scalar.core", scalar, VARYINGS, UNIFORMS, OUTPUTS),
        ("vector.core", vector, VEC_VARYINGS, VEC_UNIFORMS, VEC_OUTPUTS),
    )
    for filename, program, varyings, uniforms, outputs in programs:
        compiled = compile_program(program, varyings, {name: 0.0 for name in uniforms}, outputs)
        path = out / filename
        path.write_text(format_stmt(compiled.program) + "\n")
        print(path)


if __name__ == "__main__":
    _dump()
