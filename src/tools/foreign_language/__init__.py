"""Foreign language domain: regular-verb conjugation, noun pluralization,
definite articles, and number-to-words spelling for English/Spanish/
French/German — selected/bound directly by the 2-layer tool router
(`tools.router`), no sub-agent wrapper."""

from tools.foreign_language.tools import RAW_TOOLS

__all__ = ["RAW_TOOLS"]
