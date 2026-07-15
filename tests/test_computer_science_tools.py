"""Tests for the computer_science domain tools: base conversion,
boolean/bitwise logic, Master-theorem complexity, binary-search tracing,
stack/queue simulation, and regex testing."""

from tools.computer_science.tools import (
    base_convert,
    binary_search_trace,
    bitwise_op,
    boolean_logic_evaluate,
    complexity_analysis,
    regex_test,
    simulate_stack_queue,
)


class TestBaseConvert:
    def test_hex_to_decimal(self):
        assert base_convert.invoke({"number": "ff", "from_base": 16, "to_base": 10}) == "255"

    def test_decimal_to_binary(self):
        assert base_convert.invoke({"number": "255", "from_base": 10, "to_base": 2}) == "11111111"

    def test_zero(self):
        assert base_convert.invoke({"number": "0", "from_base": 10, "to_base": 2}) == "0"

    def test_invalid_digit_rejected(self):
        assert base_convert.invoke({"number": "12", "from_base": 2, "to_base": 10}).startswith(
            "Error:"
        )

    def test_out_of_range_base_rejected(self):
        assert base_convert.invoke({"number": "1", "from_base": 1, "to_base": 10}).startswith(
            "Error:"
        )


class TestBooleanLogicEvaluate:
    def test_and_or_not(self):
        assert (
            boolean_logic_evaluate.invoke({"expression": "True and (False or not True)"}) == "False"
        )

    def test_xor(self):
        assert boolean_logic_evaluate.invoke({"expression": "True ^ False"}) == "True"

    def test_numeric_literals(self):
        assert boolean_logic_evaluate.invoke({"expression": "1 and 0"}) == "False"

    def test_invalid_expression_rejected(self):
        assert boolean_logic_evaluate.invoke({"expression": "import os"}).startswith("Error:")

    def test_empty_rejected(self):
        assert boolean_logic_evaluate.invoke({"expression": ""}).startswith("Error:")


class TestBitwiseOp:
    def test_and(self):
        assert bitwise_op.invoke({"a": 12, "op": "and", "b": 10}) == "8"

    def test_lshift(self):
        assert bitwise_op.invoke({"a": 3, "op": "lshift", "b": 2}) == "12"

    def test_not(self):
        assert bitwise_op.invoke({"a": 0, "op": "not"}) == "-1"

    def test_missing_b_rejected(self):
        assert bitwise_op.invoke({"a": 1, "op": "and"}).startswith("Error:")

    def test_negative_operand_rejected(self):
        assert bitwise_op.invoke({"a": -1, "op": "and", "b": 1}).startswith("Error:")


class TestComplexityAnalysis:
    def test_case_two(self):
        result = complexity_analysis.invoke({"a": 2, "b": 2, "f_exponent": 1})
        assert result == "O(n^1 log n) (case 2: f_exponent equals log_b(a) = 1)"

    def test_case_one(self):
        result = complexity_analysis.invoke({"a": 4, "b": 2, "f_exponent": 1})
        assert result.startswith("O(n^2) (case 1")

    def test_case_three(self):
        result = complexity_analysis.invoke({"a": 1, "b": 2, "f_exponent": 2})
        assert result.startswith("O(n^2) (case 3")

    def test_invalid_b_rejected(self):
        assert complexity_analysis.invoke({"a": 2, "b": 1, "f_exponent": 1}).startswith("Error:")


class TestBinarySearchTrace:
    def test_finds_target(self):
        result = binary_search_trace.invoke({"sorted_values": [1, 3, 5, 7, 9], "target": 7})
        assert result == (
            "steps: check index 2 (value 5, too low); check index 3 (value 7, found) "
            "| found at index 3 after 2 comparisons"
        )

    def test_not_found(self):
        result = binary_search_trace.invoke({"sorted_values": [1, 3, 5], "target": 4})
        assert "not found" in result

    def test_unsorted_rejected(self):
        assert binary_search_trace.invoke({"sorted_values": [3, 1, 2], "target": 1}).startswith(
            "Error:"
        )

    def test_empty_rejected(self):
        assert binary_search_trace.invoke({"sorted_values": [], "target": 1}).startswith("Error:")


class TestSimulateStackQueue:
    def test_stack(self):
        result = simulate_stack_queue.invoke(
            {"structure": "stack", "operations": ["push 1", "push 2", "pop", "push 3"]}
        )
        assert result == "popped: [2] | final: [1, 3]"

    def test_queue(self):
        result = simulate_stack_queue.invoke(
            {
                "structure": "queue",
                "operations": ["enqueue 1", "enqueue 2", "dequeue", "enqueue 3"],
            }
        )
        assert result == "popped: [1] | final: [2, 3]"

    def test_pop_from_empty_rejected(self):
        assert simulate_stack_queue.invoke(
            {"structure": "stack", "operations": ["pop"]}
        ).startswith("Error:")

    def test_unknown_structure_rejected(self):
        assert simulate_stack_queue.invoke(
            {"structure": "deque", "operations": ["push 1"]}
        ).startswith("Error:")


class TestRegexTest:
    def test_match_with_groups(self):
        result = regex_test.invoke({"pattern": r"(\d+)-(\d+)", "test_string": "room 12-34"})
        assert result == "match: '12-34', groups: ('12', '34')"

    def test_no_match(self):
        assert regex_test.invoke({"pattern": r"^\d+$", "test_string": "abc"}) == "no match"

    def test_invalid_pattern_rejected(self):
        assert regex_test.invoke({"pattern": "(", "test_string": "abc"}).startswith("Error:")

    def test_empty_pattern_rejected(self):
        assert regex_test.invoke({"pattern": "", "test_string": "abc"}).startswith("Error:")
