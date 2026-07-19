"""Tests for the `math` domain: the restricted AST evaluator's allowlist and
bounds, and the `calculate` tool's contract that every failure comes back as
an "Error: ..." string rather than an exception into the model loop."""

import math

import pytest

from tools.math.evaluator import MAX_EXPRESSION_LENGTH, MathError, evaluate
from tools.math.tools import calculate


class TestEvaluate:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("1 + 1", 2),
            ("(1250 - 980) / 980 * 100", (1250 - 980) / 980 * 100),
            ("2 ** 16", 65536),
            ("7 // 2", 3),
            ("7 % 2", 1),
            ("-3 + 4", 1),
            ("sqrt(18225)", 135.0),
            ("round(47500 / 12, 2)", 3958.33),
            ("max(12, 19, 31, 44)", 44),
            ("factorial(5)", 120),
            ("log10(1000)", 3.0),
        ],
    )
    def test_supported_expressions(self, expression, expected):
        assert evaluate(expression) == pytest.approx(expected)

    def test_constants(self):
        assert evaluate("pi") == pytest.approx(math.pi)
        assert evaluate("e * 2") == pytest.approx(math.e * 2)

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('ls')",
            "open('/etc/passwd').read()",
            "(1).__class__",
            "[x for x in range(10)]",
            "lambda: 1",
            "unknown_name + 1",
            "'a' + 'b'",
            "True",
        ],
    )
    def test_rejects_unsupported_nodes(self, expression):
        with pytest.raises(MathError):
            evaluate(expression)

    def test_rejects_empty(self):
        with pytest.raises(MathError):
            evaluate("   ")

    def test_rejects_syntax_error(self):
        with pytest.raises(MathError):
            evaluate("1 +")

    def test_rejects_over_length(self):
        with pytest.raises(MathError):
            evaluate("1+" * MAX_EXPRESSION_LENGTH)

    def test_rejects_division_by_zero(self):
        with pytest.raises(MathError, match="division by zero"):
            evaluate("1 / 0")

    def test_bounds_exponent(self):
        # Guards the two-token expression that would otherwise spend minutes
        # in bignum arithmetic before any result exists to reject.
        with pytest.raises(MathError, match="exponent"):
            evaluate("9 ** 99999")

    def test_bounds_factorial(self):
        with pytest.raises(MathError, match="factorial"):
            evaluate("factorial(5000)")

    def test_rejects_non_finite_result(self):
        with pytest.raises(MathError, match="finite"):
            evaluate("1e308 * 10")

    def test_rejects_keyword_arguments(self):
        with pytest.raises(MathError, match="keyword"):
            evaluate("round(1.234, ndigits=2)")


class TestCalculateTool:
    def test_returns_expression_and_value(self):
        assert calculate.invoke({"expression": "2 + 2"}) == "2 + 2 = 4"

    @pytest.mark.parametrize(
        "expression",
        ["1 / 0", "__import__('os')", "1 +", "unknown_name", "9 ** 99999"],
    )
    def test_errors_come_back_as_strings(self, expression):
        result = calculate.invoke({"expression": expression})
        assert result.startswith("Error: ")

    def test_error_lists_the_allowlist(self):
        result = calculate.invoke({"expression": "solve(x)"})
        assert "sqrt" in result and "pi" in result
