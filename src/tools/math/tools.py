"""Exact arithmetic the model shouldn't be guessing at. One tool,
`calculate`, evaluates an expression through the restricted AST walker in
`evaluator.py` — never `eval()`, never a name or call the allowlist doesn't
cover.
"""

from langchain_core.tools import BaseTool, tool

from tools.math.evaluator import SUPPORTED_CONSTANTS, SUPPORTED_FUNCTIONS, MathError, evaluate

_FUNCTION_LIST = ", ".join(SUPPORTED_FUNCTIONS)
_CONSTANT_LIST = ", ".join(SUPPORTED_CONSTANTS)


@tool
def calculate(expression: str) -> str:
    """Evaluate a numeric expression exactly. Use this for ANY arithmetic
    whose answer must be right — percentages, growth rates, unit
    conversions, totals over figures pulled from a document — rather than
    computing it yourself. Not for symbolic algebra, equation solving, or
    anything with an unknown variable.

    `expression` is a single arithmetic expression in Python syntax, e.g.
    `"(1250 - 980) / 980 * 100"` for a percentage change (returns
    `27.551020408163268`). Supports + - * / // % ** and parentheses, the
    functions sqrt/log/round/min/max/sin/... and the constants pi/e/tau.
    Substitute concrete numbers for any variable before calling — an
    expression containing an unknown name returns an error.
    """
    try:
        value = evaluate(expression)
    except MathError as exc:
        return (
            f"Error: {exc}. Supported functions: {_FUNCTION_LIST}. "
            f"Supported constants: {_CONSTANT_LIST}."
        )
    return f"{expression.strip()} = {value}"


RAW_TOOLS: list[BaseTool] = [calculate]
