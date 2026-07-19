"""A restricted arithmetic evaluator for the `calculate` tool.

Separate from `tools.py` for the same reason `data/registry.py` is:
the safety boundary is the interesting part and it deserves its own tests.
The model supplies the expression, so `eval()`/`exec()` are out of the
question — this walks a parsed AST and evaluates only an allowlist of
literal, operator, constant and function nodes. Anything else (a name, an
attribute access, a call to an unlisted function, a comprehension) raises
`MathError` rather than being executed.
"""

import ast
import math
import operator
from collections.abc import Callable

# Bounds against a hostile expression. `MAX_EXPRESSION_LENGTH` also bounds
# AST nesting depth, so the recursive walk below can't blow the stack; the
# exponent/factorial caps stop a two-token expression (`9**9**9`) from
# spending minutes in bignum arithmetic before any result exists to reject.
MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 1000
MAX_FACTORIAL = 170


class MathError(ValueError):
    """Expression rejected — malformed, unsupported, or out of bounds."""


_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}

_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "degrees": math.degrees,
    "radians": math.radians,
    "factorial": math.factorial,
}

SUPPORTED_FUNCTIONS = tuple(sorted(_FUNCTIONS))
SUPPORTED_CONSTANTS = tuple(sorted(_CONSTANTS))


def _power(base: float, exponent: float) -> float:
    if abs(exponent) > MAX_EXPONENT:
        raise MathError(f"exponent {exponent} exceeds the maximum of {MAX_EXPONENT}")
    return base**exponent


def _factorial(value: float) -> int:
    if value > MAX_FACTORIAL:
        raise MathError(f"factorial argument {value} exceeds the maximum of {MAX_FACTORIAL}")
    return math.factorial(value)


def _call(node: ast.Call) -> float:
    if not isinstance(node.func, ast.Name):
        raise MathError("only direct calls to supported functions are allowed")
    name = node.func.id
    func = _FUNCTIONS.get(name)
    if func is None:
        raise MathError(f"unsupported function {name!r}")
    if node.keywords:
        raise MathError(f"{name}() does not accept keyword arguments")
    args = [_eval(arg) for arg in node.args]
    if name == "factorial":
        return _factorial(*args)
    return func(*args)


def _eval(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise MathError(f"unsupported literal {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        constant = _CONSTANTS.get(node.id)
        if constant is None:
            raise MathError(f"unknown name {node.id!r}")
        return constant
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return _power(_eval(node.left), _eval(node.right))
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise MathError(f"unsupported operator {type(node.op).__name__}")
        return op(_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise MathError(f"unsupported operator {type(node.op).__name__}")
        return op(_eval(node.operand))
    if isinstance(node, ast.Call):
        return _call(node)
    raise MathError(f"unsupported expression element {type(node).__name__}")


def evaluate(expression: str) -> float:
    """Evaluate an arithmetic expression, or raise `MathError`.

    Every failure mode — a syntax error, an unsupported node, division by
    zero, an out-of-range result — surfaces as `MathError` so the caller has
    exactly one exception type to turn into a tool error string.
    """
    if not expression.strip():
        raise MathError("expression is empty")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise MathError(
            f"expression is {len(expression)} characters, "
            f"over the {MAX_EXPRESSION_LENGTH}-character limit"
        )
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise MathError(f"could not parse expression: {exc.msg}") from exc

    try:
        value = _eval(tree.body)
    except MathError:
        raise
    except ZeroDivisionError as exc:
        raise MathError("division by zero") from exc
    except (ArithmeticError, ValueError, TypeError) as exc:
        raise MathError(str(exc)) from exc

    if isinstance(value, float) and not math.isfinite(value):
        raise MathError("result is not a finite number")
    return value
