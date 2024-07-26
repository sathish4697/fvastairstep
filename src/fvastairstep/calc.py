"""A small evaluator for the Tableau calculated fields this project defines.

The workbook's formulas use only SUM, COUNT and AVG over one field, numbers, + - * / and
parentheses. Parsing them here lets the validator list the fields a formula references and lets the
tests compute the formula over an exported CSV and compare it with the Python reference metrics.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence

TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<agg>[A-Za-z]+)\(\[(?P<field>[^\]]+)\]\)"
    r"|(?P<op>[-+*/()]))"
)
FIELD_REF = re.compile(r"\[([^\]]+)\]")

Row = Mapping[str, str]


class FormulaError(ValueError):
    pass


def referenced_fields(formula: str) -> list[str]:
    """Field names in square brackets, in order of first appearance."""
    return list(dict.fromkeys(FIELD_REF.findall(formula)))


def _tokens(formula: str) -> list[tuple[str, str, str]]:
    out, pos = [], 0
    text = formula.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise FormulaError(f"cannot parse {formula!r} at position {pos}: {text[pos:]!r}")
        pos = m.end()
        if m.group("num") is not None:
            out.append(("num", m.group("num"), ""))
        elif m.group("agg") is not None:
            out.append(("agg", m.group("agg").upper(), m.group("field")))
        else:
            out.append(("op", m.group("op"), ""))
    return out


def _aggregate(kind: str, values: Sequence[float]) -> float:
    if kind == "SUM":
        return float(sum(values)) if values else float("nan")
    if kind == "COUNT":
        return float(len(values))
    if kind == "AVG":
        return float(sum(values) / len(values)) if values else float("nan")
    raise FormulaError(f"unsupported aggregate {kind}")


def evaluate_formula(formula: str, rows: Sequence[Row]) -> float:
    """Evaluate a formula over rows. Empty cells are nulls: SUM, COUNT and AVG skip them."""
    tokens = _tokens(formula)
    pos = 0

    def values(field: str) -> list[float]:
        return [float(r[field]) for r in rows if r[field] not in ("", None)]

    def peek() -> tuple[str, str, str] | None:
        return tokens[pos] if pos < len(tokens) else None

    def take() -> tuple[str, str, str]:
        nonlocal pos
        if pos >= len(tokens):
            raise FormulaError(f"unexpected end of {formula!r}")
        pos += 1
        return tokens[pos - 1]

    def factor() -> float:
        kind, value, field = take()
        if kind == "num":
            return float(value)
        if kind == "agg":
            return _aggregate(value, values(field))
        if value == "-":
            return -factor()
        if value == "(":
            result = expr()
            if take()[1] != ")":
                raise FormulaError(f"missing ) in {formula!r}")
            return result
        raise FormulaError(f"unexpected {value!r} in {formula!r}")

    def binary(operand: Callable[[], float], ops: str) -> float:
        result = operand()
        while (t := peek()) is not None and t[0] == "op" and t[1] in ops:
            take()
            right = operand()
            if t[1] == "+":
                result += right
            elif t[1] == "-":
                result -= right
            elif t[1] == "*":
                result *= right
            else:
                result = result / right if right else float("nan")
        return result

    def term() -> float:
        return binary(factor, "*/")

    def expr() -> float:
        return binary(term, "+-")

    result = expr()
    if pos != len(tokens):
        raise FormulaError(f"trailing input in {formula!r}")
    return result
