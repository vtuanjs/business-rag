"""Tests for the date arithmetic tools."""

from datetime import datetime
from zoneinfo import ZoneInfo

from tools.datetime.tools import (
    add_days_to_date,
    age_in_years,
    business_days_between,
    day_of_week,
    days_between_dates,
    get_current_time,
    is_leap_year,
)


class TestDaysBetweenDates:
    def test_computes_day_span(self):
        assert (
            days_between_dates.invoke({"start_date": "2024-01-01", "end_date": "2024-03-01"})
            == "60"
        )

    def test_negative_span(self):
        assert (
            days_between_dates.invoke({"start_date": "2024-03-01", "end_date": "2024-01-01"})
            == "-60"
        )

    def test_invalid_date_rejected(self):
        assert days_between_dates.invoke(
            {"start_date": "not-a-date", "end_date": "2024-01-01"}
        ).startswith("Error:")


class TestAddDaysToDate:
    def test_crosses_month_boundary(self):
        assert add_days_to_date.invoke({"start_date": "2024-02-20", "days": 10}) == "2024-03-01"

    def test_negative_days(self):
        assert add_days_to_date.invoke({"start_date": "2024-03-01", "days": -10}) == "2024-02-20"

    def test_invalid_date_rejected(self):
        assert add_days_to_date.invoke({"start_date": "bogus", "days": 1}).startswith("Error:")

    def test_out_of_range_rejected(self):
        assert add_days_to_date.invoke({"start_date": "2024-01-01", "days": 10**8}).startswith(
            "Error:"
        )


class TestDayOfWeek:
    def test_known_date(self):
        assert day_of_week.invoke({"date_value": "2024-07-04"}) == "Thursday"

    def test_invalid_date_rejected(self):
        assert day_of_week.invoke({"date_value": "2024-13-40"}).startswith("Error:")


class TestIsLeapYear:
    def test_leap_year(self):
        assert is_leap_year.invoke({"year": 2000}) == "2000 is a leap year"

    def test_century_non_leap_year(self):
        assert is_leap_year.invoke({"year": 1900}) == "1900 is not a leap year"

    def test_ordinary_non_leap_year(self):
        assert is_leap_year.invoke({"year": 2023}) == "2023 is not a leap year"


class TestAgeInYears:
    def test_before_birthday(self):
        assert age_in_years.invoke({"birth_date": "2000-06-15", "as_of_date": "2024-06-14"}) == "23"

    def test_on_or_after_birthday(self):
        assert age_in_years.invoke({"birth_date": "2000-06-15", "as_of_date": "2024-06-15"}) == "24"

    def test_as_of_before_birth_rejected(self):
        assert age_in_years.invoke(
            {"birth_date": "2024-01-01", "as_of_date": "2000-01-01"}
        ).startswith("Error:")


class TestGetCurrentTime:
    def test_defaults_to_utc(self):
        result = get_current_time.invoke({})
        now = datetime.now(ZoneInfo("UTC"))
        assert result.startswith(now.strftime("%Y-%m-%dT%H"))
        assert now.strftime("%A") in result

    def test_named_timezone(self):
        result = get_current_time.invoke({"timezone": "Asia/Ho_Chi_Minh"})
        now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
        assert result.startswith(now.strftime("%Y-%m-%dT%H"))
        assert "+07:00" in result

    def test_unknown_timezone_rejected(self):
        assert get_current_time.invoke({"timezone": "Not/AZone"}).startswith("Error:")


class TestBusinessDaysBetween:
    def test_full_week(self):
        result = business_days_between.invoke(
            {"start_date": "2024-01-01", "end_date": "2024-01-08"}
        )
        assert result == "5"

    def test_end_before_start_rejected(self):
        assert business_days_between.invoke(
            {"start_date": "2024-01-08", "end_date": "2024-01-01"}
        ).startswith("Error:")
