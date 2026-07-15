"""Raw text domain tools: string manipulation and text encoding/decoding.
Wrapped as a single sub-agent for callers in `tools.text.agent`.
"""

import base64
import urllib.parse

from langchain_core.tools import tool

_MAX_INPUT_LEN = 10_000


@tool
def reverse_string(text: str) -> str:
    """Reverse a string exactly, character by character. Use this instead of
    reversing text yourself whenever exactness matters (e.g. checking a
    palindrome). Example: "hello" -> "olleh".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    return text[::-1]


@tool
def count_words(text: str) -> str:
    """Count words and characters in a piece of text exactly. Use this
    instead of counting yourself for anything longer than a sentence.
    Example: "the quick brown fox" -> "4 words, 19 characters".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    words = text.split()
    return f"{len(words)} words, {len(text)} characters"


@tool
def change_case(text: str, mode: str) -> str:
    """Convert text case exactly. `mode` must be one of: "upper", "lower",
    "title", "capitalize". Use this instead of retyping the text yourself.
    Example: change_case("hello world", "title") -> "Hello World".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    modes = {
        "upper": str.upper,
        "lower": str.lower,
        "title": str.title,
        "capitalize": str.capitalize,
    }
    if mode not in modes:
        return f"Error: unknown mode {mode!r}. Use one of: {', '.join(modes)}."
    return modes[mode](text)


@tool
def find_and_replace(text: str, find: str, replace: str) -> str:
    """Replace every exact occurrence of `find` with `replace` in `text`.
    Use this instead of doing find-and-replace yourself, which is error-prone
    on long text. Example: find_and_replace("a cat sat", "at", "og") ->
    "a cog sog".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    if find == "":
        return "Error: `find` must not be empty."
    return text.replace(find, replace)


@tool
def is_palindrome(text: str) -> str:
    """Determine exactly whether text reads the same forwards and backwards,
    ignoring case, spaces, and punctuation. Use this instead of checking by
    eye. Example: is_palindrome("A man, a plan, a canal: Panama") ->
    "'A man, a plan, a canal: Panama' is a palindrome".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    normalized = "".join(ch.lower() for ch in text if ch.isalnum())
    verdict = "is a palindrome" if normalized == normalized[::-1] else "is not a palindrome"
    return f"{text!r} {verdict}"


@tool
def count_occurrences(text: str, substring: str) -> str:
    """Count exactly how many non-overlapping times `substring` occurs in
    `text`. Use this instead of scanning by eye on anything longer than a
    sentence. Example: count_occurrences("banana", "an") -> "2".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    if substring == "":
        return "Error: `substring` must not be empty."
    return str(text.count(substring))


@tool
def to_base64(text: str) -> str:
    """Encode UTF-8 text to base64 exactly. Use this instead of doing the
    encoding by hand. Example: to_base64("hello") -> "aGVsbG8=".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


@tool
def from_base64(encoded: str) -> str:
    """Decode a base64 string back to UTF-8 text exactly. Use this instead
    of doing the decoding by hand. Example: from_base64("aGVsbG8=") ->
    "hello".
    """
    if len(encoded) > _MAX_INPUT_LEN:
        return f"Error: input too long (max {_MAX_INPUT_LEN} chars)."
    try:
        return base64.b64decode(encoded, validate=True).decode("utf-8")
    except Exception as exc:  # noqa: BLE001 — surfaced to the model
        return f"Error: could not decode base64: {exc}"


@tool
def url_encode(text: str) -> str:
    """Percent-encode text for safe use in a URL exactly. Use this instead
    of doing the escaping by hand. Example: url_encode("a b&c") ->
    "a%20b%26c".
    """
    if len(text) > _MAX_INPUT_LEN:
        return f"Error: text too long (max {_MAX_INPUT_LEN} chars)."
    return urllib.parse.quote(text)


@tool
def url_decode(encoded: str) -> str:
    """Decode a percent-encoded URL string back to plain text exactly. Use
    this instead of doing the unescaping by hand. Example:
    url_decode("a%20b%26c") -> "a b&c".
    """
    if len(encoded) > _MAX_INPUT_LEN:
        return f"Error: input too long (max {_MAX_INPUT_LEN} chars)."
    return urllib.parse.unquote(encoded)


RAW_TOOLS = [
    reverse_string,
    count_words,
    change_case,
    find_and_replace,
    is_palindrome,
    count_occurrences,
    to_base64,
    from_base64,
    url_encode,
    url_decode,
]
