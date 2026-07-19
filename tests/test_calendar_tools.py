"""Tests for the `date` domain's three tools — clock reading, signed day
differences and calendar shifting — plus the contract that a malformed date
or timezone comes back as an "Error: ..." string, never an exception."""

import datetime as dt

import pytest

from tools.calendar.tools import current_datetime, date_difference, shift_date


class TestCurrentDatetime:
    def test_defaults_to_utc(self):
        result = current_datetime.invoke({})
        assert result.endswith("UTC)")
        # Parses back as an aware datetime at (or near) now.
        stamp = dt.datetime.fromisoformat(result.split(" (")[0])
        assert abs((stamp - dt.datetime.now(dt.UTC)).total_seconds()) < 60

    def test_named_timezone(self):
        result = current_datetime.invoke({"timezone": "Asia/Ho_Chi_Minh"})
        assert "Asia/Ho_Chi_Minh)" in result

    def test_unknown_timezone_is_an_error_string(self):
        result = current_datetime.invoke({"timezone": "Mars/Olympus_Mons"})
        assert result.startswith("Error: unknown timezone")


class TestDateDifference:
    @pytest.mark.parametrize(
        ("start", "end", "days"),
        [
            ("2026-01-01", "2026-03-01", 59),
            ("2026-03-01", "2026-01-01", -59),
            ("2026-07-19", "2026-07-19", 0),
            ("2024-02-28", "2024-03-01", 2),  # leap year
        ],
    )
    def test_signed_difference(self, start, end, days):
        result = date_difference.invoke({"start_date": start, "end_date": end})
        assert f"signed difference: {days} days" in result

    @pytest.mark.parametrize(
        ("start", "end", "field"),
        [("19/07/2026", "2026-07-20", "start_date"), ("2026-07-19", "not-a-date", "end_date")],
    )
    def test_malformed_dates_are_error_strings(self, start, end, field):
        result = date_difference.invoke({"start_date": start, "end_date": end})
        assert result.startswith("Error: ") and field in result


class TestShiftDate:
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"days": 30}, "2026-08-18"),
            ({"days": -30}, "2026-06-19"),
            ({"weeks": 2}, "2026-08-02"),
            ({"months": 6}, "2027-01-19"),
            ({"years": -1}, "2025-07-19"),
            ({"months": -1, "days": 3}, "2026-06-22"),
            ({}, "2026-07-19"),
        ],
    )
    def test_offsets(self, kwargs, expected):
        result = shift_date.invoke({"date": "2026-07-19", **kwargs})
        assert result.startswith(expected)

    def test_month_shift_clamps_to_month_end(self):
        result = shift_date.invoke({"date": "2026-01-31", "months": 1})
        assert result.startswith("2026-02-28")

    def test_reports_weekday(self):
        assert shift_date.invoke({"date": "2026-07-19"}) == "2026-07-19 (Sunday)"

    def test_malformed_date_is_an_error_string(self):
        result = shift_date.invoke({"date": "yesterday", "days": 1})
        assert result.startswith("Error: could not read date=")

    def test_out_of_range_shift_is_an_error_string(self):
        result = shift_date.invoke({"date": "2026-07-19", "years": 100_000})
        assert result.startswith("Error: shifting")
