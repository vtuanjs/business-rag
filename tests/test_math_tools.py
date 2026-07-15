"""Tests for the math domain tools: arithmetic, equation-solving, and
number theory."""

import pytest

from tools.math.tools import (
    calculate,
    factorial,
    fibonacci,
    gcd_lcm,
    is_perfect_square,
    is_prime,
    prime_factors,
    solve_equation,
)


class TestCalculate:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 3 * 4", "14"),
            ("(2 + 3) * 4", "20"),
            ("7 / 2", "3.5"),
            ("7 // 2", "3"),
            ("7 % 3", "1"),
            ("2 ** 10", "1024"),
            ("-5 + 2", "-3"),
            ("sqrt(3**2 + 4**2)", "5"),
            ("abs(-4.5)", "4.5"),
            ("round(2.675, 2)", "2.67"),
        ],
    )
    def test_arithmetic_operations(self, expression: str, expected: str):
        assert calculate.invoke({"expression": expression}) == expected

    def test_constants(self):
        assert calculate.invoke({"expression": "pi"}).startswith("3.14159")

    def test_division_by_zero_returns_error_string(self):
        assert calculate.invoke({"expression": "1 / 0"}) == "Error: division by zero."

    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('true')",
            "().__class__",
            "open('/etc/passwd')",
            "x + 1",
            "[1, 2]",
            "'a' * 3",
        ],
    )
    def test_unsafe_or_unsupported_input_rejected(self, expression: str):
        assert calculate.invoke({"expression": expression}).startswith("Error:")

    def test_huge_exponent_rejected(self):
        assert "exponent too large" in calculate.invoke({"expression": "9 ** 999999"})


class TestSolveEquation:
    def test_quadratic_two_roots(self):
        result = solve_equation.invoke({"a": 1, "b": -5, "c": 6})
        assert "x1 = 2" in result and "x2 = 3" in result

    def test_quadratic_double_root(self):
        assert "x = 3" in solve_equation.invoke({"a": 1, "b": -6, "c": 9})

    def test_quadratic_no_real_roots(self):
        assert "No real roots" in solve_equation.invoke({"a": 1, "b": 0, "c": 1})

    def test_linear(self):
        assert "x = 4" in solve_equation.invoke({"a": 0, "b": 2, "c": -8})

    def test_contradiction(self):
        assert "No solution" in solve_equation.invoke({"a": 0, "b": 0, "c": 5})

    def test_identity(self):
        assert "Every x" in solve_equation.invoke({"a": 0, "b": 0, "c": 0})


class TestIsPrime:
    @pytest.mark.parametrize("n", [2, 3, 5, 7, 97])
    def test_primes(self, n: int):
        assert is_prime.invoke({"n": n}) == f"{n} is prime"

    @pytest.mark.parametrize("n", [0, 1, 4, 9, 100])
    def test_non_primes(self, n: int):
        assert is_prime.invoke({"n": n}) == f"{n} is not prime"

    def test_out_of_range_rejected(self):
        assert is_prime.invoke({"n": 10**13}).startswith("Error:")


class TestPrimeFactors:
    def test_composite(self):
        assert prime_factors.invoke({"n": 360}) == "2^3 * 3^2 * 5"

    def test_prime_input(self):
        assert prime_factors.invoke({"n": 17}) == "17"

    def test_too_small_rejected(self):
        assert prime_factors.invoke({"n": 1}).startswith("Error:")


class TestGcdLcm:
    def test_basic_case(self):
        assert gcd_lcm.invoke({"a": 12, "b": 18}) == "gcd = 6, lcm = 36"

    def test_both_zero_rejected(self):
        assert gcd_lcm.invoke({"a": 0, "b": 0}).startswith("Error:")


class TestFactorial:
    def test_basic_case(self):
        assert factorial.invoke({"n": 10}) == "3628800"

    def test_zero(self):
        assert factorial.invoke({"n": 0}) == "1"

    def test_negative_rejected(self):
        assert factorial.invoke({"n": -1}).startswith("Error:")

    def test_too_large_rejected(self):
        assert factorial.invoke({"n": 10**6}).startswith("Error:")


class TestFibonacci:
    def test_basic_case(self):
        assert fibonacci.invoke({"n": 10}) == "55"

    def test_base_cases(self):
        assert fibonacci.invoke({"n": 0}) == "0"
        assert fibonacci.invoke({"n": 1}) == "1"

    def test_negative_rejected(self):
        assert fibonacci.invoke({"n": -1}).startswith("Error:")


class TestIsPerfectSquare:
    def test_perfect_square(self):
        assert is_perfect_square.invoke({"n": 144}) == "144 is a perfect square (12^2)"

    def test_not_perfect_square(self):
        assert is_perfect_square.invoke({"n": 143}) == "143 is not a perfect square"

    def test_negative_rejected(self):
        assert is_perfect_square.invoke({"n": -1}).startswith("Error:")
