"""Raw quant domain tools: descriptive statistics and finance arithmetic.
Wrapped as a single sub-agent for callers in `tools.quant.agent`.
"""

import statistics

from langchain_core.tools import tool

from pkg.utils import format_number

_MAX_VALUES = 1000
_MAX_YEARS = 1000
_MAX_RATE_PERCENT = 1000


@tool
def descriptive_stats(values: list[float]) -> str:
    """Compute mean, median, and mode(s) of a list of numbers exactly. Use
    this instead of computing these yourself for more than a handful of
    values. Example: descriptive_stats([1, 2, 2, 3]) -> "mean = 2, median =
    2, mode = 2".
    """
    if not values:
        return "Error: values must not be empty."
    if len(values) > _MAX_VALUES:
        return f"Error: too many values (max {_MAX_VALUES})."
    mean = statistics.fmean(values)
    median = statistics.median(values)
    try:
        modes = statistics.multimode(values)
    except statistics.StatisticsError:
        modes = []
    mode_str = (
        ", ".join(format_number(m) for m in modes)
        if len(modes) < len(values)
        else "none (no repeats)"
    )
    return f"mean = {format_number(mean)}, median = {format_number(median)}, mode = {mode_str}"


@tool
def standard_deviation(values: list[float], population: bool = False) -> str:
    """Compute the standard deviation of a list of numbers exactly. Set
    `population` to true for the population standard deviation, false
    (default) for the sample standard deviation. Use this instead of
    computing it yourself. Example: standard_deviation([2, 4, 4, 4, 5, 5, 7,
    9], population=True) -> "2".
    """
    if len(values) < 2 and not population:
        return "Error: sample standard deviation needs at least 2 values."
    if not values:
        return "Error: values must not be empty."
    if len(values) > _MAX_VALUES:
        return f"Error: too many values (max {_MAX_VALUES})."
    stdev = statistics.pstdev(values) if population else statistics.stdev(values)
    return format_number(stdev)


@tool
def variance(values: list[float], population: bool = False) -> str:
    """Compute the variance of a list of numbers exactly. Set `population`
    to true for population variance, false (default) for sample variance.
    Use this instead of computing it yourself. Example:
    variance([2, 4, 4, 4, 5, 5, 7, 9], population=True) -> "4".
    """
    if not values:
        return "Error: values must not be empty."
    if len(values) < 2 and not population:
        return "Error: sample variance needs at least 2 values."
    if len(values) > _MAX_VALUES:
        return f"Error: too many values (max {_MAX_VALUES})."
    var = statistics.pvariance(values) if population else statistics.variance(values)
    return format_number(var)


@tool
def z_score(value: float, mean: float, standard_deviation: float) -> str:
    """Compute the z-score of a value given a distribution's mean and
    standard deviation exactly: z = (value - mean) / standard_deviation. Use
    this instead of doing the arithmetic yourself. Example:
    z_score(85, 70, 10) -> "1.5".
    """
    if standard_deviation <= 0:
        return "Error: standard_deviation must be positive."
    return format_number((value - mean) / standard_deviation)


@tool
def compound_interest(
    principal: float, annual_rate_percent: float, years: float, compounds_per_year: int = 1
) -> str:
    """Compute the future value of a principal under compound interest
    exactly: A = P * (1 + r/n)^(n*t). `annual_rate_percent` is e.g. 5 for 5%.
    Use this instead of doing the exponent arithmetic yourself. Example:
    compound_interest(1000, 5, 10) -> "1628.894627".
    """
    if principal < 0 or years < 0:
        return "Error: principal and years must be non-negative."
    if compounds_per_year <= 0:
        return "Error: compounds_per_year must be positive."
    if years > _MAX_YEARS or abs(annual_rate_percent) > _MAX_RATE_PERCENT:
        return "Error: inputs out of supported range."
    rate = annual_rate_percent / 100
    amount = principal * (1 + rate / compounds_per_year) ** (compounds_per_year * years)
    return format_number(amount)


@tool
def simple_interest(principal: float, annual_rate_percent: float, years: float) -> str:
    """Compute simple interest earned exactly: interest = P * r * t.
    `annual_rate_percent` is e.g. 5 for 5%. Use this instead of doing the
    arithmetic yourself. Example: simple_interest(1000, 5, 3) -> "150".
    """
    if principal < 0 or years < 0:
        return "Error: principal and years must be non-negative."
    if years > _MAX_YEARS or abs(annual_rate_percent) > _MAX_RATE_PERCENT:
        return "Error: inputs out of supported range."
    return format_number(principal * (annual_rate_percent / 100) * years)


@tool
def percentage_change(old_value: float, new_value: float) -> str:
    """Compute the exact percentage change from `old_value` to `new_value`.
    Use this instead of doing the arithmetic yourself. Example:
    percentage_change(50, 75) -> "50% increase".
    """
    if old_value == 0:
        return "Error: old_value must not be zero."
    change = (new_value - old_value) / old_value * 100
    direction = "increase" if change >= 0 else "decrease"
    return f"{format_number(abs(change))}% {direction}"


@tool
def loan_monthly_payment(principal: float, annual_rate_percent: float, years: float) -> str:
    """Compute the fixed monthly payment on an amortizing loan exactly,
    given the principal, annual interest rate (e.g. 5 for 5%), and loan term
    in years. Use this instead of doing the amortization formula yourself.
    Example: loan_monthly_payment(200000, 6, 30) -> "1199.101"
    (approximately).
    """
    if principal < 0 or years <= 0:
        return "Error: principal must be non-negative and years must be positive."
    if years > _MAX_YEARS or abs(annual_rate_percent) > _MAX_RATE_PERCENT:
        return "Error: inputs out of supported range."
    months = years * 12
    if annual_rate_percent == 0:
        return format_number(principal / months)
    monthly_rate = annual_rate_percent / 100 / 12
    payment = principal * monthly_rate / (1 - (1 + monthly_rate) ** (-months))
    return format_number(payment)


RAW_TOOLS = [
    descriptive_stats,
    standard_deviation,
    variance,
    z_score,
    compound_interest,
    simple_interest,
    percentage_change,
    loan_monthly_payment,
]
