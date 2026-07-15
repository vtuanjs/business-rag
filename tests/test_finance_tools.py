"""Tests for the finance domain tools: savings growth with contributions,
loan amortization, NPV/IRR, progressive tax estimation, budget splitting,
and tipping."""

from tools.finance.tools import (
    budget_split,
    irr,
    loan_amortization,
    npv,
    savings_with_contributions,
    tax_estimate,
    tip_calc,
)


class TestSavingsWithContributions:
    def test_computes_future_value_and_total_contributed(self):
        result = savings_with_contributions.invoke(
            {
                "principal": 1000,
                "monthly_contribution": 100,
                "annual_rate_percent": 6,
                "years": 10,
            }
        )
        assert result == "future_value = 18207.33141, total_contributed = 13000"

    def test_zero_rate(self):
        result = savings_with_contributions.invoke(
            {"principal": 0, "monthly_contribution": 100, "annual_rate_percent": 0, "years": 1}
        )
        assert result == "future_value = 1200, total_contributed = 1200"

    def test_negative_principal_rejected(self):
        assert savings_with_contributions.invoke(
            {
                "principal": -1000,
                "monthly_contribution": 100,
                "annual_rate_percent": 5,
                "years": 10,
            }
        ).startswith("Error:")


class TestLoanAmortization:
    def test_computes_payment_and_totals(self):
        result = loan_amortization.invoke(
            {
                "principal": 200000,
                "annual_rate_percent": 6,
                "years": 30,
                "payments_per_year": 12,
            }
        )
        assert (
            result == "payment = 1199.10105, total_paid = 431676.3781, total_interest = 231676.3781"
        )

    def test_zero_rate(self):
        result = loan_amortization.invoke(
            {"principal": 1200, "annual_rate_percent": 0, "years": 1, "payments_per_year": 12}
        )
        assert result == "payment = 100, total_paid = 1200, total_interest = 0"

    def test_negative_principal_rejected(self):
        assert loan_amortization.invoke(
            {"principal": -1, "annual_rate_percent": 6, "years": 30}
        ).startswith("Error:")


class TestNpv:
    def test_computes_npv(self):
        result = npv.invoke({"rate_percent": 10, "cash_flows": [-1000, 500, 500, 500]})
        assert result == "243.4259955"

    def test_empty_cash_flows_rejected(self):
        assert npv.invoke({"rate_percent": 10, "cash_flows": []}).startswith("Error:")

    def test_rate_at_or_below_negative_100_rejected(self):
        assert npv.invoke({"rate_percent": -100, "cash_flows": [-1000, 500]}).startswith("Error:")


class TestIrr:
    def test_computes_irr(self):
        result = irr.invoke({"cash_flows": [-1000, 500, 500, 500]})
        assert result == "23.37519285"

    def test_no_sign_change_rejected(self):
        assert irr.invoke({"cash_flows": [100, 200, 300]}).startswith("Error:")

    def test_too_few_flows_rejected(self):
        assert irr.invoke({"cash_flows": [-1000]}).startswith("Error:")


class TestTaxEstimate:
    def test_computes_progressive_tax(self):
        result = tax_estimate.invoke(
            {"income": 50000, "brackets": [[10000, 10], [40000, 12], [1000000000000, 22]]}
        )
        assert result == "tax = 6800, effective_rate_percent = 13.6"

    def test_income_within_first_bracket(self):
        result = tax_estimate.invoke({"income": 5000, "brackets": [[10000, 10], [40000, 12]]})
        assert result == "tax = 500, effective_rate_percent = 10"

    def test_unsorted_brackets_rejected(self):
        assert tax_estimate.invoke(
            {"income": 50000, "brackets": [[40000, 12], [10000, 10]]}
        ).startswith("Error:")

    def test_negative_income_rejected(self):
        assert tax_estimate.invoke({"income": -1, "brackets": [[10000, 10]]}).startswith("Error:")


class TestBudgetSplit:
    def test_fifty_thirty_twenty(self):
        assert budget_split.invoke({"total_amount": 4000, "percentages": [50, 30, 20]}) == (
            "[2000, 1200, 800]"
        )

    def test_percentages_over_100_rejected(self):
        assert budget_split.invoke({"total_amount": 100, "percentages": [60, 60]}).startswith(
            "Error:"
        )


class TestTipCalc:
    def test_computes_tip_total_and_per_person(self):
        result = tip_calc.invoke({"bill_amount": 80, "tip_percent": 20, "num_people": 4})
        assert result == "tip = 16, total = 96, per_person = 24"

    def test_negative_bill_rejected(self):
        assert tip_calc.invoke({"bill_amount": -1, "tip_percent": 20}).startswith("Error:")
