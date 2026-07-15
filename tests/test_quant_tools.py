"""Tests for the quant domain tools: descriptive statistics and finance."""

from tools.quant.tools import (
    compound_interest,
    descriptive_stats,
    loan_monthly_payment,
    percentage_change,
    simple_interest,
    standard_deviation,
    variance,
    z_score,
)


class TestDescriptiveStats:
    def test_mean_median_mode(self):
        result = descriptive_stats.invoke({"values": [1, 2, 2, 3]})
        assert "mean = 2" in result and "median = 2" in result and "mode = 2" in result

    def test_no_repeats_reports_no_mode(self):
        assert "mode = none (no repeats)" in descriptive_stats.invoke({"values": [1, 2, 3]})

    def test_empty_rejected(self):
        assert descriptive_stats.invoke({"values": []}).startswith("Error:")

    def test_too_many_values_rejected(self):
        assert descriptive_stats.invoke({"values": [1.0] * 1001}).startswith("Error:")


class TestStandardDeviation:
    def test_population_stdev(self):
        result = standard_deviation.invoke({"values": [2, 4, 4, 4, 5, 5, 7, 9], "population": True})
        assert result == "2"

    def test_sample_stdev_needs_two_values(self):
        assert standard_deviation.invoke({"values": [5], "population": False}).startswith("Error:")

    def test_empty_rejected(self):
        assert standard_deviation.invoke({"values": [], "population": True}).startswith("Error:")


class TestVariance:
    def test_population_variance(self):
        result = variance.invoke({"values": [2, 4, 4, 4, 5, 5, 7, 9], "population": True})
        assert result == "4"

    def test_sample_variance_needs_two_values(self):
        assert variance.invoke({"values": [5], "population": False}).startswith("Error:")

    def test_empty_rejected(self):
        assert variance.invoke({"values": [], "population": True}).startswith("Error:")


class TestZScore:
    def test_basic_case(self):
        assert z_score.invoke({"value": 85, "mean": 70, "standard_deviation": 10}) == "1.5"

    def test_zero_stdev_rejected(self):
        assert z_score.invoke({"value": 85, "mean": 70, "standard_deviation": 0}).startswith(
            "Error:"
        )


class TestCompoundInterest:
    def test_annual_compounding(self):
        result = compound_interest.invoke(
            {"principal": 1000, "annual_rate_percent": 5, "years": 10}
        )
        assert result.startswith("1628.89")

    def test_negative_principal_rejected(self):
        assert compound_interest.invoke(
            {"principal": -1, "annual_rate_percent": 5, "years": 1}
        ).startswith("Error:")

    def test_zero_compounds_per_year_rejected(self):
        assert compound_interest.invoke(
            {"principal": 100, "annual_rate_percent": 5, "years": 1, "compounds_per_year": 0}
        ).startswith("Error:")


class TestSimpleInterest:
    def test_basic_case(self):
        assert (
            simple_interest.invoke({"principal": 1000, "annual_rate_percent": 5, "years": 3})
            == "150"
        )

    def test_negative_years_rejected(self):
        assert simple_interest.invoke(
            {"principal": 1000, "annual_rate_percent": 5, "years": -1}
        ).startswith("Error:")


class TestPercentageChange:
    def test_increase(self):
        assert percentage_change.invoke({"old_value": 50, "new_value": 75}) == "50% increase"

    def test_decrease(self):
        assert percentage_change.invoke({"old_value": 100, "new_value": 60}) == "40% decrease"

    def test_zero_old_value_rejected(self):
        assert percentage_change.invoke({"old_value": 0, "new_value": 10}).startswith("Error:")


class TestLoanMonthlyPayment:
    def test_amortizing_loan(self):
        result = loan_monthly_payment.invoke(
            {"principal": 200000, "annual_rate_percent": 6, "years": 30}
        )
        assert result.startswith("1199.1")

    def test_zero_rate_is_flat_amortization(self):
        assert (
            loan_monthly_payment.invoke({"principal": 1200, "annual_rate_percent": 0, "years": 1})
            == "100"
        )

    def test_zero_years_rejected(self):
        assert loan_monthly_payment.invoke(
            {"principal": 1000, "annual_rate_percent": 5, "years": 0}
        ).startswith("Error:")
