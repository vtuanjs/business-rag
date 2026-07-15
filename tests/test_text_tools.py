"""Tests for the text domain tools: string manipulation and text encoding."""

import pytest

from tools.text.tools import (
    change_case,
    count_occurrences,
    count_words,
    find_and_replace,
    from_base64,
    is_palindrome,
    reverse_string,
    to_base64,
    url_decode,
    url_encode,
)


class TestReverseString:
    def test_reverses_text(self):
        assert reverse_string.invoke({"text": "hello"}) == "olleh"

    def test_empty_string(self):
        assert reverse_string.invoke({"text": ""}) == ""

    def test_too_long_rejected(self):
        assert reverse_string.invoke({"text": "a" * 10_001}).startswith("Error:")


class TestCountWords:
    def test_counts_words_and_characters(self):
        assert count_words.invoke({"text": "the quick brown fox"}) == "4 words, 19 characters"

    def test_empty_string(self):
        assert count_words.invoke({"text": ""}) == "0 words, 0 characters"

    def test_too_long_rejected(self):
        assert count_words.invoke({"text": "a" * 10_001}).startswith("Error:")


class TestChangeCase:
    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            ("upper", "HELLO WORLD"),
            ("lower", "hello world"),
            ("title", "Hello World"),
            ("capitalize", "Hello world"),
        ],
    )
    def test_modes(self, mode: str, expected: str):
        assert change_case.invoke({"text": "hello world", "mode": mode}) == expected

    def test_unknown_mode_rejected(self):
        assert change_case.invoke({"text": "hi", "mode": "spongebob"}).startswith("Error:")


class TestFindAndReplace:
    def test_replaces_all_occurrences(self):
        assert (
            find_and_replace.invoke({"text": "a cat sat", "find": "at", "replace": "og"})
            == "a cog sog"
        )

    def test_empty_find_rejected(self):
        assert find_and_replace.invoke({"text": "hi", "find": "", "replace": "x"}).startswith(
            "Error:"
        )


class TestIsPalindrome:
    def test_palindrome_with_punctuation_and_case(self):
        result = is_palindrome.invoke({"text": "A man, a plan, a canal: Panama"})
        assert result == "'A man, a plan, a canal: Panama' is a palindrome"

    def test_not_palindrome(self):
        assert is_palindrome.invoke({"text": "hello"}) == "'hello' is not a palindrome"

    def test_too_long_rejected(self):
        assert is_palindrome.invoke({"text": "a" * 10_001}).startswith("Error:")


class TestCountOccurrences:
    def test_counts_non_overlapping_occurrences(self):
        assert count_occurrences.invoke({"text": "banana", "substring": "an"}) == "2"

    def test_no_occurrences(self):
        assert count_occurrences.invoke({"text": "banana", "substring": "xyz"}) == "0"

    def test_empty_substring_rejected(self):
        assert count_occurrences.invoke({"text": "hi", "substring": ""}).startswith("Error:")


class TestToBase64:
    def test_encodes_text(self):
        assert to_base64.invoke({"text": "hello"}) == "aGVsbG8="

    def test_too_long_rejected(self):
        assert to_base64.invoke({"text": "a" * 10_001}).startswith("Error:")


class TestFromBase64:
    def test_decodes_text(self):
        assert from_base64.invoke({"encoded": "aGVsbG8="}) == "hello"

    def test_invalid_base64_rejected(self):
        assert from_base64.invoke({"encoded": "not valid base64!!"}).startswith("Error:")


class TestUrlEncode:
    def test_encodes_special_characters(self):
        assert url_encode.invoke({"text": "a b&c"}) == "a%20b%26c"


class TestUrlDecode:
    def test_decodes_special_characters(self):
        assert url_decode.invoke({"encoded": "a%20b%26c"}) == "a b&c"


class TestRoundTrip:
    def test_base64_round_trip(self):
        original = "The quick brown fox jumps over the lazy dog! 123"
        encoded = to_base64.invoke({"text": original})
        assert from_base64.invoke({"encoded": encoded}) == original

    def test_url_round_trip(self):
        original = "a query with spaces & symbols?"
        encoded = url_encode.invoke({"text": original})
        assert url_decode.invoke({"encoded": encoded}) == original
