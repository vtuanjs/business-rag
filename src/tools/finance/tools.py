"""Raw finance domain tools: everyday quantitative finance a student or
early professional runs into — savings growth with regular contributions,
loan amortization, NPV/IRR, progressive tax estimation, budget splitting, and
tipping. Deliberately does not re-implement `tools.quant`'s
`compound_interest`/`simple_interest` (lump-sum interest already lives
there); `savings_with_contributions` below is the annuity-growth
complement to those. Also excludes `currency_convert` (would need a live FX
rate feed; see `docs/tutor-domain-catalog.json`) and anything needing a
jurisdiction's real tax code (`tax_estimate` instead takes the bracket
schedule as an argument, never a hardcoded table). Wrapped as a single
sub-agent for callers in `tools.finance.agent`.
"""

from langchain_core.tools import tool

from tools.common import reject_out_of_range

from pkg.utils import format_number

_MAX_PERIODS = 100_000
_MAX_CASH_FLOWS = 500


@tool
def savings_with_contributions(
    principal: float, monthly_contribution: float, annual_rate_percent: float, years: float
) -> str:
    """Compute the future value of a savings/investment balance that starts
    at `principal` and receives a fixed `monthly_contribution` every month,
    compounded monthly. Returns the future value and total contributed
    (principal + all contributions, before growth). Use this instead of
    doing the arithmetic yourself. Example: savings_with_contributions(1000,
    100, 6, 10) -> "future_value = 18207.33141, total_contributed = 13000".
    """
    if principal < 0:
        return "Error: principal must be non-negative."
    if monthly_contribution < 0:
        return "Error: monthly_contribution must be non-negative."
    if years <= 0:
        return "Error: years must be positive."
    if err := reject_out_of_range(principal, monthly_contribution, annual_rate_percent, years):
        return err
    months = round(years * 12)
    if months > _MAX_PERIODS:
        return f"Error: at most {_MAX_PERIODS} total months supported."
    rate = annual_rate_percent / 100 / 12
    if rate == 0:
        future_value = principal + monthly_contribution * months
    else:
        future_value = principal * (1 + rate) ** months + monthly_contribution * (
            ((1 + rate) ** months - 1) / rate
        )
    total_contributed = principal + monthly_contribution * months
    return (
        f"future_value = {format_number(future_value)}, "
        f"total_contributed = {format_number(total_contributed)}"
    )


@tool
def loan_amortization(
    principal: float, annual_rate_percent: float, years: float, payments_per_year: int = 12
) -> str:
    """Compute a fixed-payment loan's periodic payment, total paid, and total
    interest, using the standard amortization formula. Use this instead of
    doing the arithmetic yourself. Example: loan_amortization(200000, 6, 30,
    12) -> "payment = 1199.10105, total_paid = 431676.3781,
    total_interest = 231676.3781".
    """
    if principal <= 0:
        return "Error: principal must be positive."
    if years <= 0:
        return "Error: years must be positive."
    if payments_per_year <= 0:
        return "Error: payments_per_year must be positive."
    if annual_rate_percent < 0:
        return "Error: annual_rate_percent must be non-negative."
    if err := reject_out_of_range(principal, annual_rate_percent, years, payments_per_year):
        return err
    num_payments = payments_per_year * years
    if num_payments > _MAX_PERIODS:
        return f"Error: at most {_MAX_PERIODS} total payments supported."
    periodic_rate = annual_rate_percent / 100 / payments_per_year
    if periodic_rate == 0:
        payment = principal / num_payments
    else:
        payment = (
            principal
            * periodic_rate
            * (1 + periodic_rate) ** num_payments
            / ((1 + periodic_rate) ** num_payments - 1)
        )
    total_paid = payment * num_payments
    return (
        f"payment = {format_number(payment)}, total_paid = {format_number(total_paid)}, "
        f"total_interest = {format_number(total_paid - principal)}"
    )


@tool
def npv(rate_percent: float, cash_flows: list[float]) -> str:
    """Compute the net present value of a series of cash flows at a given
    discount rate. `cash_flows[0]` is period 0 (typically the negative
    initial investment); each later entry is one period later. Use this
    instead of doing the arithmetic yourself. Example: npv(10, [-1000, 500,
    500, 500]) -> "243.4259955".
    """
    if not cash_flows:
        return "Error: cash_flows must not be empty."
    if len(cash_flows) > _MAX_CASH_FLOWS:
        return f"Error: at most {_MAX_CASH_FLOWS} cash flows supported."
    if rate_percent <= -100:
        return "Error: rate_percent must be greater than -100."
    if err := reject_out_of_range(rate_percent, *cash_flows):
        return err
    rate = rate_percent / 100
    total = sum(cf / (1 + rate) ** t for t, cf in enumerate(cash_flows))
    return format_number(total)


def _npv_value(rate: float, cash_flows: list[float]) -> float:
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(cash_flows))


@tool
def irr(cash_flows: list[float]) -> str:
    """Compute the internal rate of return (as a percent) of a series of
    cash flows via bisection — the rate at which their NPV is zero.
    `cash_flows[0]` is period 0 (typically the negative initial investment).
    Needs at least one sign change across the series. Use this instead of
    doing the arithmetic yourself. Example: irr([-1000, 500, 500, 500]) ->
    "23.37519285".
    """
    if len(cash_flows) < 2:
        return "Error: cash_flows must have at least 2 entries."
    if len(cash_flows) > _MAX_CASH_FLOWS:
        return f"Error: at most {_MAX_CASH_FLOWS} cash flows supported."
    if err := reject_out_of_range(*cash_flows):
        return err
    if not (any(cf > 0 for cf in cash_flows) and any(cf < 0 for cf in cash_flows)):
        return "Error: cash_flows must contain at least one sign change."
    low, high = -0.99, 10.0
    low_value, high_value = _npv_value(low, cash_flows), _npv_value(high, cash_flows)
    if low_value * high_value > 0:
        return "Error: could not bracket a root in the supported rate range (-99% to 1000%)."
    for _ in range(200):
        mid = (low + high) / 2
        mid_value = _npv_value(mid, cash_flows)
        if abs(mid_value) < 1e-9:
            break
        if low_value * mid_value < 0:
            high, high_value = mid, mid_value
        else:
            low, low_value = mid, mid_value
    else:
        mid = (low + high) / 2
    return format_number(mid * 100)


@tool
def tax_estimate(income: float, brackets: list[list[float]]) -> str:
    """Compute progressive (marginal) tax owed on `income` given a bracket
    schedule: `brackets` is a list of [upper_bound, rate_percent] pairs,
    sorted ascending, where each rate applies only to the slice of income
    between the previous bracket's upper_bound and this one's. Use a very
    large upper_bound (e.g. 1e12) on the final bracket to represent "and
    above". This tool never assumes a specific country's tax code — always
    pass the bracket schedule. Use this instead of doing the arithmetic
    yourself. Example: tax_estimate(50000, [[10000, 10], [40000, 12],
    [1000000000000, 22]]) -> "tax = 6800, effective_rate_percent = 13.6".
    """
    if income < 0:
        return "Error: income must be non-negative."
    if not brackets:
        return "Error: brackets must not be empty."
    thresholds = [b[0] for b in brackets]
    if thresholds != sorted(thresholds):
        return "Error: brackets must be sorted ascending by upper_bound."
    if any(len(b) != 2 for b in brackets):
        return "Error: each bracket must be an [upper_bound, rate_percent] pair."
    if any(rate < 0 for _, rate in brackets):
        return "Error: rate_percent must be non-negative."
    if err := reject_out_of_range(income, *thresholds, *(r for _, r in brackets)):
        return err
    tax = 0.0
    prev_threshold = 0.0
    for threshold, rate in brackets:
        if income > threshold:
            tax += (threshold - prev_threshold) * (rate / 100)
            prev_threshold = threshold
        else:
            tax += (income - prev_threshold) * (rate / 100)
            prev_threshold = income
            break
    effective_rate = (tax / income * 100) if income > 0 else 0.0
    return f"tax = {format_number(tax)}, effective_rate_percent = {format_number(effective_rate)}"


@tool
def budget_split(total_amount: float, percentages: list[float]) -> str:
    """Split a total amount across categories by percentage (e.g. the
    50/30/20 rule: `budget_split(total, [50, 30, 20])`). `percentages` must
    sum to at most 100. Returns one dollar amount per percentage, in order.
    Use this instead of doing the arithmetic yourself. Example:
    budget_split(4000, [50, 30, 20]) -> "[2000, 1200, 800]".
    """
    if total_amount <= 0:
        return "Error: total_amount must be positive."
    if not percentages:
        return "Error: percentages must not be empty."
    if any(p < 0 for p in percentages):
        return "Error: percentages must be non-negative."
    if sum(percentages) > 100 + 1e-9:
        return "Error: percentages must sum to at most 100."
    if err := reject_out_of_range(total_amount, *percentages):
        return err
    amounts = [format_number(total_amount * p / 100) for p in percentages]
    return f"[{', '.join(amounts)}]"


@tool
def tip_calc(bill_amount: float, tip_percent: float, num_people: int = 1) -> str:
    """Compute a tip, the total bill, and the per-person share. Use this
    instead of doing the arithmetic yourself. Example: tip_calc(80, 20, 4)
    -> "tip = 16, total = 96, per_person = 24".
    """
    if bill_amount <= 0:
        return "Error: bill_amount must be positive."
    if tip_percent < 0:
        return "Error: tip_percent must be non-negative."
    if num_people <= 0:
        return "Error: num_people must be positive."
    if err := reject_out_of_range(bill_amount, tip_percent, num_people):
        return err
    tip = bill_amount * tip_percent / 100
    total = bill_amount + tip
    return (
        f"tip = {format_number(tip)}, total = {format_number(total)}, "
        f"per_person = {format_number(total / num_people)}"
    )


RAW_TOOLS = [
    savings_with_contributions,
    loan_amortization,
    npv,
    irr,
    tax_estimate,
    budget_split,
    tip_calc,
]
