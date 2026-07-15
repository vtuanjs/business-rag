"""Finance domain: compound interest, loan amortization, NPV/IRR, progressive
tax estimation, budget splitting, and tipping — selected/bound directly by
the 2-layer tool router (`tools.router`), no sub-agent wrapper."""

from tools.finance.tools import RAW_TOOLS

__all__ = ["RAW_TOOLS"]
