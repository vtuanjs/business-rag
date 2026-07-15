"""Raw computer_science domain tools: number-base conversion, boolean/bitwise
logic, asymptotic complexity (Master theorem), search-algorithm tracing,
stack/queue simulation, and regex testing. Merges the former "coding_practice"
scope in here per `docs/tutor-domain-catalog.json`. Deliberately excludes
`evaluate_code`/`run_snippet` (would need a sandboxed interpreter — no such
infra in this repo). Wrapped as a single sub-agent for callers in
`tools.computer_science.agent`.
"""

import ast
import math
import operator
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from langchain_core.tools import tool

from tools.common import reject_out_of_range

from pkg.utils import format_number

_MAX_DIGITS = 128
_DIGIT_CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"


@tool
def base_convert(number: str, from_base: int, to_base: int) -> str:
    """Convert a non-negative integer literal between bases 2-36 (digits
    a-z stand for 10-35). Use this instead of doing the conversion by hand.
    Example: base_convert("ff", 16, 10) -> "255".
    """
    if not (2 <= from_base <= 36) or not (2 <= to_base <= 36):
        return "Error: from_base and to_base must be between 2 and 36."
    normalized = number.strip().lower()
    if not normalized or len(normalized) > _MAX_DIGITS:
        return f"Error: number must be 1-{_MAX_DIGITS} characters."
    if any(_DIGIT_CHARS[:from_base].find(ch) < 0 for ch in normalized):
        return f"Error: number contains digits invalid for base {from_base}."
    value = 0
    for ch in normalized:
        value = value * from_base + _DIGIT_CHARS.index(ch)
    if value == 0:
        return "0"
    digits = []
    while value > 0:
        digits.append(_DIGIT_CHARS[value % to_base])
        value //= to_base
    return "".join(reversed(digits))


_BOOL_BINARY_OPS = {
    ast.And: lambda a, b: a and b,
    ast.Or: lambda a, b: a or b,
}
_BOOL_XOR = operator.xor
_MAX_EXPR_LEN = 200


def _eval_bool_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Expression):
        return _eval_bool_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Constant) and node.value in (0, 1):
        return bool(node.value)
    if isinstance(node, ast.BoolOp) and type(node.op) in _BOOL_BINARY_OPS:
        values = [_eval_bool_node(v) for v in node.values]
        fn = _BOOL_BINARY_OPS[type(node.op)]
        result = values[0]
        for v in values[1:]:
            result = fn(result, v)
        return result
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_bool_node(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        return _BOOL_XOR(_eval_bool_node(node.left), _eval_bool_node(node.right))
    raise ValueError("unsupported expression")


@tool
def boolean_logic_evaluate(expression: str) -> str:
    """Evaluate a boolean expression of literal True/False (or 1/0) values
    using AND, OR, NOT, and XOR (write XOR as `^`), e.g. "True and (False or
    not True)". No variables — only literals and operators. Use this instead
    of working through the truth values yourself. Example:
    boolean_logic_evaluate("True and (False or not True)") -> "False".
    """
    if not expression or len(expression) > _MAX_EXPR_LEN:
        return f"Error: expression must be 1-{_MAX_EXPR_LEN} characters."
    normalized = re.sub(r"\btrue\b", "True", expression, flags=re.IGNORECASE)
    normalized = re.sub(r"\bfalse\b", "False", normalized, flags=re.IGNORECASE)
    try:
        tree = ast.parse(normalized, mode="eval")
        result = _eval_bool_node(tree)
    except (SyntaxError, ValueError, TypeError):
        return "Error: could not parse expression (only True/False/0/1, and/or/not/^, and parentheses are supported)."
    return str(result)


_BITWISE_OPS = {"and", "or", "xor", "not", "lshift", "rshift"}


@tool
def bitwise_op(a: int, op: str, b: int | None = None) -> str:
    """Compute a bitwise operation on non-negative integers. `op` is one of
    "and", "or", "xor", "not" (unary, ignores b), "lshift" (a << b), "rshift"
    (a >> b). Use this instead of doing the bit manipulation yourself.
    Example: bitwise_op(12, "and", 10) -> "8".
    """
    if op not in _BITWISE_OPS:
        return f"Error: op must be one of {', '.join(sorted(_BITWISE_OPS))}."
    if a < 0 or (b is not None and b < 0):
        return "Error: operands must be non-negative."
    if op != "not" and b is None:
        return f"Error: op {op!r} needs both a and b."
    if op == "and":
        return str(a & b)
    if op == "or":
        return str(a | b)
    if op == "xor":
        return str(a ^ b)
    if op == "not":
        return str(~a)
    if b > 63:
        return "Error: shift amount must be at most 63."
    return str(a << b) if op == "lshift" else str(a >> b)


@tool
def complexity_analysis(a: int, b: int, f_exponent: float) -> str:
    """Classify the asymptotic complexity of a divide-and-conquer recurrence
    T(n) = a*T(n/b) + n^f_exponent using the Master theorem, and return the
    resulting Big-O. Use this instead of applying the Master theorem
    yourself. Example: complexity_analysis(2, 2, 1) -> "O(n^1 log n) (case 2:
    f_exponent equals log_b(a) = 1)".
    """
    if a < 1 or b <= 1:
        return "Error: a must be at least 1 and b must be greater than 1."
    if f_exponent < 0:
        return "Error: f_exponent must be non-negative."
    if err := reject_out_of_range(a, b, f_exponent):
        return err
    critical_exponent = math.log(a) / math.log(b)
    if abs(f_exponent - critical_exponent) < 1e-9:
        return (
            f"O(n^{format_number(f_exponent)} log n) (case 2: f_exponent equals "
            f"log_b(a) = {format_number(critical_exponent)})"
        )
    if f_exponent < critical_exponent:
        return (
            f"O(n^{format_number(critical_exponent)}) (case 1: f_exponent < "
            f"log_b(a) = {format_number(critical_exponent)})"
        )
    return (
        f"O(n^{format_number(f_exponent)}) (case 3: f_exponent > "
        f"log_b(a) = {format_number(critical_exponent)}, assuming the regularity "
        "condition holds)"
    )


_MAX_TRACE_LEN = 1000


@tool
def binary_search_trace(sorted_values: list[float], target: float) -> str:
    """Run binary search for `target` over `sorted_values` (must already be
    sorted ascending) and return a step-by-step trace of each midpoint
    checked, the number of comparisons, and the final result. Use this
    instead of tracing the algorithm yourself. Example:
    binary_search_trace([1,3,5,7,9], 7) -> "steps: check index 2 (value 5,
    too low); check index 3 (value 7, found) | found at index 3 after 2
    comparisons".
    """
    if not sorted_values:
        return "Error: sorted_values must not be empty."
    if len(sorted_values) > _MAX_TRACE_LEN:
        return f"Error: at most {_MAX_TRACE_LEN} values supported."
    if sorted_values != sorted(sorted_values):
        return "Error: sorted_values must be sorted ascending."
    low, high = 0, len(sorted_values) - 1
    steps = []
    comparisons = 0
    found_index = None
    while low <= high:
        mid = (low + high) // 2
        comparisons += 1
        value = sorted_values[mid]
        if value == target:
            steps.append(f"check index {mid} (value {format_number(value)}, found)")
            found_index = mid
            break
        if value < target:
            steps.append(f"check index {mid} (value {format_number(value)}, too low)")
            low = mid + 1
        else:
            steps.append(f"check index {mid} (value {format_number(value)}, too high)")
            high = mid - 1
    trace = "; ".join(steps)
    if found_index is None:
        return f"steps: {trace} | not found after {comparisons} comparisons"
    return f"steps: {trace} | found at index {found_index} after {comparisons} comparisons"


_STACK_QUEUE_STRUCTURES = {"stack", "queue"}
_MAX_OPERATIONS = 500


@tool
def simulate_stack_queue(structure: str, operations: list[str]) -> str:
    """Simulate a sequence of operations on a "stack" (LIFO) or "queue"
    (FIFO) and return the values produced by each pop/dequeue plus the final
    contents. Each operation is a string: "push X" / "pop" for a stack,
    "enqueue X" / "dequeue" for a queue. Use this instead of tracing the
    structure yourself. Example: simulate_stack_queue("stack", ["push 1",
    "push 2", "pop", "push 3"]) -> "popped: [2] | final: [1, 3]".
    """
    if structure not in _STACK_QUEUE_STRUCTURES:
        return f"Error: structure must be one of {', '.join(sorted(_STACK_QUEUE_STRUCTURES))}."
    if not operations:
        return "Error: operations must not be empty."
    if len(operations) > _MAX_OPERATIONS:
        return f"Error: at most {_MAX_OPERATIONS} operations supported."
    push_op, pop_op = ("push", "pop") if structure == "stack" else ("enqueue", "dequeue")
    container: list[str] = []
    popped: list[str] = []
    for raw in operations:
        parts = raw.strip().split(maxsplit=1)
        if not parts:
            return f"Error: invalid operation {raw!r}."
        action = parts[0].lower()
        if action == push_op:
            if len(parts) != 2:
                return f"Error: {push_op!r} requires a value, got {raw!r}."
            container.append(parts[1])
        elif action == pop_op:
            if not container:
                return f"Error: cannot {pop_op} from an empty {structure}."
            popped.append(container.pop(0 if structure == "queue" else -1))
        else:
            return f"Error: unknown operation {raw!r}; expected {push_op!r} or {pop_op!r}."
    return f"popped: [{', '.join(popped)}] | final: [{', '.join(container)}]"


_MAX_PATTERN_LEN = 200
_MAX_TEST_STRING_LEN = 2000
_REGEX_TIMEOUT_SECONDS = 1.0
_regex_executor = ThreadPoolExecutor(max_workers=4)


@tool
def regex_test(pattern: str, test_string: str) -> str:
    """Test a Python-flavor regular expression against a string and return
    whether it matches plus any captured groups. Use this instead of
    tracing the regex by hand. Example: regex_test(r"(\\d+)-(\\d+)",
    "room 12-34") -> "match: '12-34', groups: ('12', '34')".
    """
    if not pattern or len(pattern) > _MAX_PATTERN_LEN:
        return f"Error: pattern must be 1-{_MAX_PATTERN_LEN} characters."
    if len(test_string) > _MAX_TEST_STRING_LEN:
        return f"Error: test_string must be at most {_MAX_TEST_STRING_LEN} characters."
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        return f"Error: invalid regex pattern ({exc})."
    future = _regex_executor.submit(compiled.search, test_string)
    try:
        match = future.result(timeout=_REGEX_TIMEOUT_SECONDS)
    except FutureTimeoutError:
        return "Error: pattern took too long to evaluate (possible catastrophic backtracking)."
    if match is None:
        return "no match"
    groups = match.groups()
    if groups:
        return f"match: {match.group(0)!r}, groups: {groups!r}"
    return f"match: {match.group(0)!r}"


RAW_TOOLS = [
    base_convert,
    boolean_logic_evaluate,
    bitwise_op,
    complexity_analysis,
    binary_search_trace,
    simulate_stack_queue,
    regex_test,
]
