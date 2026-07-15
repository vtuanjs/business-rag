"""Raw math domain tools: arithmetic, equation-solving, and number theory.
Wrapped as a single sub-agent for callers in `tools.math.agent`.

Design rules (the tool layer is a permission boundary, not a convenience):
- Tool descriptions are prompts — they say exactly when to use the tool.
- Arguments are validated before execution; failures return structured error
  strings the model can react to, never raw tracebacks.
- `calculate` evaluates expressions through a whitelisted AST walker — no
  `eval`, no names, no attribute access — so model-supplied input can't
  execute anything.
"""

import ast
import math
import operator
from typing import Any

from langchain_core.tools import tool

from pkg.utils import format_number

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

# Reject huge exponents before evaluating: 9**9**9 would hang the process.
_MAX_POW_EXPONENT = 1000


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"unsupported constant {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"unknown name {node.id!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXPONENT:
            raise ValueError(f"exponent too large (max {_MAX_POW_EXPONENT})")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS or node.keywords:
            raise ValueError("only these functions are allowed: " + ", ".join(sorted(_FUNCTIONS)))
        return _FUNCTIONS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


@tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Use this instead of doing
    arithmetic yourself whenever the user's problem needs a numeric result —
    LLM mental math is unreliable.

    Supports: + - * / // % **, parentheses, the constants pi and e, and the
    functions abs, round, sqrt, sin, cos, tan, log (natural), log10, exp,
    floor, ceil. Example: "sqrt(3**2 + 4**2)" -> "5".
    """
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "Error: division by zero."
    except (ValueError, SyntaxError, TypeError, OverflowError) as exc:
        return f"Error: could not evaluate {expression!r}: {exc}"
    return format_number(result)


@tool
def solve_equation(a: float, b: float, c: float = 0.0) -> str:
    """Solve the equation a*x^2 + b*x + c = 0 for x. Use it for both
    quadratic (a != 0) and linear (a == 0, so b*x + c = 0) equations.
    Rewrite the student's equation into this form first, e.g.
    "x^2 = 5x - 6" becomes a=1, b=-5, c=6.

    Returns the real roots, or says when there are none (negative
    discriminant) or infinitely many (0 = 0).
    """
    if a == 0:
        if b == 0:
            return "Every x is a solution (0 = 0)." if c == 0 else "No solution (contradiction)."
        return f"Linear equation: x = {format_number(-c / b)}"

    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return f"No real roots: discriminant = {format_number(discriminant)} < 0."
    if discriminant == 0:
        return f"One (double) root: x = {format_number(-b / (2 * a))}"
    sqrt_d = math.sqrt(discriminant)
    x1, x2 = (-b - sqrt_d) / (2 * a), (-b + sqrt_d) / (2 * a)
    return (
        f"Two real roots: x1 = {format_number(x1)}, x2 = {format_number(x2)} "
        f"(discriminant = {format_number(discriminant)})"
    )


_MAX_N = 10**12


@tool
def is_prime(n: int) -> str:
    """Determine whether an integer is prime exactly, via trial division.
    Use this instead of guessing for anything beyond tiny numbers. Example:
    is_prime(97) -> "97 is prime".
    """
    if n > _MAX_N or n < -_MAX_N:
        return f"Error: n out of supported range (max magnitude {_MAX_N:g})."
    if n < 2:
        return f"{n} is not prime"
    if n in (2, 3):
        return f"{n} is prime"
    if n % 2 == 0:
        return f"{n} is not prime"
    for divisor in range(3, math.isqrt(n) + 1, 2):
        if n % divisor == 0:
            return f"{n} is not prime"
    return f"{n} is prime"


@tool
def prime_factors(n: int) -> str:
    """Compute the prime factorization of a positive integer exactly. Use
    this instead of factoring by hand for anything beyond tiny numbers.
    Example: prime_factors(360) -> "2^3 * 3^2 * 5".
    """
    if n < 2:
        return "Error: n must be an integer >= 2."
    if n > _MAX_N:
        return f"Error: n too large (max {_MAX_N:g})."
    remaining = n
    factors: dict[int, int] = {}
    divisor = 2
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors[divisor] = factors.get(divisor, 0) + 1
            remaining //= divisor
        divisor += 1 if divisor == 2 else 2
    if remaining > 1:
        factors[remaining] = factors.get(remaining, 0) + 1
    return " * ".join(
        f"{base}^{exp}" if exp > 1 else str(base) for base, exp in sorted(factors.items())
    )


@tool
def gcd_lcm(a: int, b: int) -> str:
    """Compute the greatest common divisor and least common multiple of two
    integers exactly. Use this instead of computing them by hand. Example:
    gcd_lcm(12, 18) -> "gcd = 6, lcm = 36".
    """
    if abs(a) > _MAX_N or abs(b) > _MAX_N:
        return f"Error: inputs out of supported range (max magnitude {_MAX_N:g})."
    if a == 0 and b == 0:
        return "Error: gcd/lcm undefined for a = b = 0."
    g = math.gcd(a, b)
    lcm = abs(a * b) // g if g else 0
    return f"gcd = {g}, lcm = {lcm}"


_MAX_FACTORIAL_N = 5000


@tool
def factorial(n: int) -> str:
    """Compute n! (n factorial) exactly for a non-negative integer. Use this
    instead of multiplying it out by hand for anything beyond tiny numbers.
    Example: factorial(10) -> "3628800".
    """
    if n < 0:
        return "Error: n must be non-negative."
    if n > _MAX_FACTORIAL_N:
        return f"Error: n too large (max {_MAX_FACTORIAL_N})."
    return str(math.factorial(n))


_MAX_FIBONACCI_N = 100_000


@tool
def fibonacci(n: int) -> str:
    """Compute the n-th Fibonacci number exactly (0-indexed: fib(0) = 0,
    fib(1) = 1). Use this instead of counting the sequence out by hand.
    Example: fibonacci(10) -> "55".
    """
    if n < 0:
        return "Error: n must be non-negative."
    if n > _MAX_FIBONACCI_N:
        return f"Error: n too large (max {_MAX_FIBONACCI_N})."
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return str(a)


@tool
def is_perfect_square(n: int) -> str:
    """Determine whether a non-negative integer is a perfect square exactly.
    Use this instead of estimating a square root by hand. Example:
    is_perfect_square(144) -> "144 is a perfect square (12^2)".
    """
    if n < 0:
        return "Error: n must be non-negative."
    if n > _MAX_N:
        return f"Error: n too large (max {_MAX_N:g})."
    root = math.isqrt(n)
    if root * root == n:
        return f"{n} is a perfect square ({root}^2)"
    return f"{n} is not a perfect square"


RAW_TOOLS = [
    calculate,
    solve_equation,
    is_prime,
    prime_factors,
    gcd_lcm,
    factorial,
    fibonacci,
    is_perfect_square,
]
