from __future__ import annotations

import math

import pytest

from fvastairstep.calc import FormulaError, evaluate_formula, referenced_fields

ROWS = [
    {"a": "10", "b": "4", "c": ""},
    {"a": "20", "b": "6", "c": "3"},
    {"a": "30", "b": "", "c": "5"},
]


def test_sum_count_avg_skip_empty_cells():
    assert evaluate_formula("SUM([a])", ROWS) == 60
    assert evaluate_formula("SUM([b])", ROWS) == 10
    assert evaluate_formula("COUNT([c])", ROWS) == 2
    assert evaluate_formula("AVG([c])", ROWS) == 4


def test_precedence_parentheses_and_unary_minus():
    assert evaluate_formula("SUM([a]) - SUM([b]) / 2", ROWS) == 55
    assert evaluate_formula("(SUM([a]) - SUM([b])) / 2", ROWS) == 25
    assert evaluate_formula("-SUM([b]) + 1", ROWS) == -9
    assert evaluate_formula("2 * 3 + 4", ROWS) == 10


def test_division_by_zero_is_null_not_an_exception():
    assert math.isnan(evaluate_formula("SUM([a]) / (SUM([b]) - 10)", ROWS))


def test_all_null_sum_is_null():
    assert math.isnan(evaluate_formula("SUM([c])", [{"c": ""}]))


@pytest.mark.parametrize("bad", ["SUM([a]", "SUM(a)", "SUM([a]) +", "SUM([a]) $ 2", "MEDIAN([a])"])
def test_unparseable_formulas_raise(bad):
    with pytest.raises(FormulaError):
        evaluate_formula(bad, ROWS)


def test_referenced_fields_in_order_without_repeats():
    assert referenced_fields("(SUM([x y]) - SUM([z])) / SUM([x y])") == ["x y", "z"]
