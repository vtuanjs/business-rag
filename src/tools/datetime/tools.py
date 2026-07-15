"""Raw datetime domain tools: calendar arithmetic (leap years, month
lengths), which is easy to get wrong by counting on fingers, plus reading
the current wall-clock time, which the model has no other way to know.
Wrapped as a single sub-agent for callers in `tools.datetime.agent`.
"""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time. `timezone` is an IANA timezone name
    (e.g. "UTC", "America/New_York", "Asia/Ho_Chi_Minh"); defaults to UTC.
    Use this instead of assuming or guessing "now" — the model has no other
    way to know the current time. Example: get_current_time("UTC") ->
    "2024-07-04T15:30:00+00:00 (Thursday)".
    """
    try:
        zone = ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return f"Error: unknown timezone: {timezone}"
    now = datetime.now(zone)
    return f"{now.isoformat()} ({now.strftime('%A')})"


@tool
def days_between_dates(start_date: str, end_date: str) -> str:
    """Compute the number of days between two dates exactly. Dates must be
    in "YYYY-MM-DD" format. Use this instead of counting days yourself.
    Example: days_between_dates("2024-01-01", "2024-03-01") -> "60".
    """
    try:
        start, end = _parse_date(start_date), _parse_date(end_date)
    except ValueError as exc:
        return f"Error: invalid date: {exc}"
    return str((end - start).days)


@tool
def add_days_to_date(start_date: str, days: int) -> str:
    """Add (or subtract, with a negative number) a number of days to a date
    exactly, accounting for month lengths and leap years. Date must be in
    "YYYY-MM-DD" format. Use this instead of counting yourself. Example:
    add_days_to_date("2024-02-20", 10) -> "2024-03-01".
    """
    try:
        start = _parse_date(start_date)
    except ValueError as exc:
        return f"Error: invalid date: {exc}"
    if abs(days) > 3_650_000:
        return "Error: days out of supported range."
    try:
        result = start + timedelta(days=days)
    except OverflowError:
        return "Error: resulting date out of range."
    return result.isoformat()


@tool
def day_of_week(date_value: str) -> str:
    """Determine the day of the week for a date exactly. Date must be in
    "YYYY-MM-DD" format. Use this instead of guessing. Example:
    day_of_week("2024-07-04") -> "Thursday".
    """
    try:
        parsed = _parse_date(date_value)
    except ValueError as exc:
        return f"Error: invalid date: {exc}"
    return parsed.strftime("%A")


@tool
def is_leap_year(year: int) -> str:
    """Determine exactly whether a year is a leap year (handles the
    divisible-by-100-but-not-400 exception). Use this instead of guessing.
    Example: is_leap_year(2000) -> "2000 is a leap year".
    """
    is_leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return f"{year} is {'a leap year' if is_leap else 'not a leap year'}"


@tool
def age_in_years(birth_date: str, as_of_date: str) -> str:
    """Compute exact age in whole years given a birth date and a reference
    date, both "YYYY-MM-DD". Use this instead of counting yourself, since
    it's easy to be off by one around the birthday. Example:
    age_in_years("2000-06-15", "2024-06-14") -> "23".
    """
    try:
        birth, as_of = _parse_date(birth_date), _parse_date(as_of_date)
    except ValueError as exc:
        return f"Error: invalid date: {exc}"
    if as_of < birth:
        return "Error: as_of_date must not be before birth_date."
    years = as_of.year - birth.year
    if (as_of.month, as_of.day) < (birth.month, birth.day):
        years -= 1
    return str(years)


@tool
def business_days_between(start_date: str, end_date: str) -> str:
    """Count the number of weekdays (Monday-Friday, excluding weekends but
    not holidays) from `start_date` (inclusive) up to `end_date`
    (exclusive), both "YYYY-MM-DD". Use this instead of counting on a
    calendar. Example: business_days_between("2024-01-01", "2024-01-08") ->
    "5".
    """
    try:
        start, end = _parse_date(start_date), _parse_date(end_date)
    except ValueError as exc:
        return f"Error: invalid date: {exc}"
    if end < start:
        return "Error: end_date must not be before start_date."
    span = (end - start).days
    if span > 3_650_000:
        return "Error: date range too large."
    count = sum(1 for offset in range(span) if (start + timedelta(days=offset)).weekday() < 5)
    return str(count)


RAW_TOOLS = [
    days_between_dates,
    add_days_to_date,
    day_of_week,
    is_leap_year,
    age_in_years,
    business_days_between,
    get_current_time,
]
