"""Calendar grounding: what "today" is, and exact date arithmetic.

A model has no clock and cannot see the current date, so anything relative
("last quarter", "30 days from the invoice date") is otherwise a guess
anchored to its training cutoff. These three tools keep that reasoning
deterministic: read the clock, subtract two dates, shift one date. All are
pure calendar work — no persistence, no business-domain knowledge.
"""

import calendar
import datetime as dt
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import BaseTool, tool

_DATE_FORMAT_HINT = "expected an ISO-8601 date like '2026-07-19'"


def _parse(value: str, field: str) -> dt.date | str:
    """The parsed date, or the error string the tool should return."""
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError:
        return f"Error: could not read {field}={value!r} — {_DATE_FORMAT_HINT}."


def _shift_months(value: dt.date, months: int) -> dt.date:
    # Clamp the day to the target month's length so month-shifting the 31st
    # lands on the 30th/28th rather than raising — the arithmetic every
    # calendar app does for "one month later".
    total = value.year * 12 + (value.month - 1) + months
    year, month_index = divmod(total, 12)
    month = month_index + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


@tool
def current_datetime(timezone: str = "UTC") -> str:
    """Get the current date, time and weekday. Call this before answering
    ANY question involving "today", "now", "this month", "last quarter",
    "how old", "how long until/since", or any other relative time reference
    — you have no clock of your own and must not guess the date.

    `timezone` is an IANA name such as `"UTC"`, `"America/New_York"` or
    `"Asia/Ho_Chi_Minh"`; it defaults to UTC. Returns e.g.
    `"2026-07-19T09:41:02+00:00 (Sunday, UTC)"`.
    """
    try:
        zone = ZoneInfo(timezone.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return (
            f"Error: unknown timezone {timezone!r}. Use an IANA timezone name "
            "such as 'UTC', 'America/New_York' or 'Asia/Ho_Chi_Minh'."
        )
    now = dt.datetime.now(zone)
    return f"{now.isoformat(timespec='seconds')} ({now.strftime('%A')}, {timezone.strip()})"


@tool
def date_difference(start_date: str, end_date: str) -> str:
    """Count the days between two known dates. Use this for "how many days
    between X and Y", "how long ago was X", or "how overdue is this" once
    you have both dates — get today's date from `current_datetime` first if
    one side is relative.

    Both arguments are ISO-8601 dates (`"2026-07-19"`). The result is signed
    from `start_date` to `end_date`, so
    `date_difference("2026-01-01", "2026-03-01")` returns 59 days and
    swapping them returns -59.
    """
    start = _parse(start_date, "start_date")
    if isinstance(start, str):
        return start
    end = _parse(end_date, "end_date")
    if isinstance(end, str):
        return end

    days = (end - start).days
    direction = "after" if days > 0 else "before" if days < 0 else "the same day as"
    return (
        f"{end.isoformat()} is {abs(days)} day(s) {direction} {start.isoformat()} "
        f"(signed difference: {days} days)."
    )


@tool
def shift_date(date: str, days: int = 0, weeks: int = 0, months: int = 0, years: int = 0) -> str:
    """Add or subtract a calendar offset from a known date. Use this for
    "30 days after X", "the same day next quarter", "six months before the
    renewal" — anything where you need the resulting date rather than a
    duration. Get today's date from `current_datetime` first if the starting
    point is relative.

    `date` is an ISO-8601 date; the offsets may be negative and combine, so
    `shift_date("2026-07-19", months=-1, days=3)` returns 2026-06-22. Month
    and year shifts clamp to the target month's last day, so one month after
    2026-01-31 is 2026-02-28.
    """
    start = _parse(date, "date")
    if isinstance(start, str):
        return start

    try:
        shifted = _shift_months(start, years * 12 + months)
        shifted += dt.timedelta(days=days, weeks=weeks)
    except (ValueError, OverflowError) as exc:
        return f"Error: shifting {date!r} by that offset leaves the supported date range ({exc})."

    return f"{shifted.isoformat()} ({shifted.strftime('%A')})"


RAW_TOOLS: list[BaseTool] = [current_datetime, date_difference, shift_date]
