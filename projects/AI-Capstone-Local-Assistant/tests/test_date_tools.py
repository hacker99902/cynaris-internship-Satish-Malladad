
import re
import pytest

from datetime import date, datetime
from zoneinfo import ZoneInfo

from app.tools.date_tools import (
    get_current_date,
    get_current_datetime,
    days_between_dates,
    INDIA_TIMEZONE,
)


def test_current_date_format():
    result = get_current_date()

    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", result)
    date.fromisoformat(result)


def test_current_date_matches_india_timezone():
    expected = datetime.now(INDIA_TIMEZONE).date().isoformat()

    assert get_current_date() == expected


def test_current_datetime_format():
    result = get_current_datetime()

    parsed = datetime.fromisoformat(result)

    assert parsed.tzinfo is not None


def test_current_datetime_uses_india_timezone():
    result = datetime.fromisoformat(get_current_datetime())

    assert result.utcoffset().total_seconds() == 19800


def test_india_timezone_configuration():
    assert INDIA_TIMEZONE == ZoneInfo("Asia/Kolkata")


@pytest.mark.parametrize(
    "start_date, end_date, expected",
    [
        ("2026-01-01", "2026-01-02", 1),
        ("2026-01-01", "2026-01-10", 9),
        ("2026-01-01", "2026-02-01", 31),
        ("2024-02-28", "2024-03-01", 2),
        ("2026-12-13", "2026-12-13", 0),
        ("2026-01-10", "2026-01-01", 9),
    ],
)
def test_days_between_dates(start_date, end_date, expected):
    assert days_between_dates(start_date, end_date) == expected


@pytest.mark.parametrize(
    "start_date, end_date",
    [
        ("invalid", "2026-01-01"),
        ("2026-01-01", "invalid"),
        ("2026-13-01", "2026-01-01"),
        ("2026-02-30", "2026-03-01"),
        ("", "2026-01-01"),
    ],
)
def test_invalid_dates(start_date, end_date):
    with pytest.raises(ValueError):
        days_between_dates(start_date, end_date)
