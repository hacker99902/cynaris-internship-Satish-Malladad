from datetime import date, datetime
from zoneinfo import ZoneInfo

INDIA_TIMEZONE = ZoneInfo("Asia/Kolkata")

def get_current_date() -> str:
    return datetime.now(INDIA_TIMEZONE).date().isoformat()


def get_current_datetime() -> str:
    return datetime.now(INDIA_TIMEZONE).isoformat()


def days_between_dates(start_date: str, end_date: str) -> int:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)

    return abs((end - start).days)
