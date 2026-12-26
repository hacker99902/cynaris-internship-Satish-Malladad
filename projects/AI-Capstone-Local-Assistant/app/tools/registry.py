
from app.tools.calculator import calculate
from app.tools.date_tools import (
    get_current_date,
    get_current_datetime,
    days_between_dates,
)
from app.tools.unit_converter import convert_units
from app.tools.web_search import web_search
from app.tools.weather import get_weather


TOOLS = {
    "calculate": calculate,
    "get_current_date": get_current_date,
    "get_current_datetime": get_current_datetime,
    "days_between_dates": days_between_dates,
    "convert_units": convert_units,
    "web_search": web_search,
    "get_weather": get_weather,
}


def execute_tool(tool_name: str, arguments: dict):
    """Execute a registered Python tool."""

    tool = TOOLS.get(tool_name)

    if tool is None:
        raise ValueError(f"Unknown tool: {tool_name}")

    return tool(**arguments)
