import re
import ollama
from app.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    SYSTEM_PROMPT,
)
from app.tools.registry import execute_tool

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Expression such as 245 * 67"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_date",
            "description": "Get today's date.",
            "parameters": {
                "type": "object",
                "properties": {},
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "days_between_dates",
            "description": "Calculate the number of days between two dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format"
                    }
                },
                "required": ["start_date", "end_date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert between supported length, weight, and temperature units.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The numeric value to convert"
                    },
                    "from_unit": {
                        "type": "string",
                        "description": "The original unit, such as km, kg, or c"
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "The target unit, such as mile, g, or f"
                    }
                },
                "required": ["value", "from_unit", "to_unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet for current information, recent news, documentation, and facts. Use this tool when the user asks about recent or changing information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results, between 1 and 10"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Retrieve current weather and a seven-day weather forecast for a city, including temperature, humidity, wind speed, weather conditions, and precipitation probability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, such as Bengaluru, Mumbai, or Delhi"
                    }
                },
                "required": ["city"]
            }
        }
    },



]


class OllamaClient:

    def __init__(self):
        self.client = ollama.AsyncClient(
            host=OLLAMA_BASE_URL
        )
        self.model = OLLAMA_MODEL

    # --------------------------------
    # 1. Detect forecast requests
    # --------------------------------
    def is_forecast_request(self, message: str) -> bool:
        """Identify whether the user is asking for a weather forecast."""

        text = message.lower()

        forecast_phrases = [
            "forecast",
            "tomorrow",
            "next 7 days",
            "next seven days",
            "this week",
            "next week",
            "will it rain",
            "rain tomorrow",
        ]

        return any(
            phrase in text
            for phrase in forecast_phrases
        )

    def should_allow_web_search(self, message: str) -> bool:
        """Allow web search only for current or explicitly requested information."""

        text = message.lower()

        search_indicators = [
            "search the web",
            "search online",
            "search the internet",
            "look up online",
            "find online",
            "latest",
            "recent",
            "current news",
            "today's news",
            "breaking news",
            "latest news",
            "latest developments",
            "current price",
            "latest version",
            "as of today",
        ]

        return any(
            phrase in text
            for phrase in search_indicators
        )

    # --------------------------------
    # 2. Detect direct tool requests
    # --------------------------------
    def detect_direct_tool(self, message: str):
        """
        Detect requests that should always use Python tools.
        """

        text = message.lower().strip()
        # --------------------------------
        # Date and time detection
        # Check time before date because
        # "current date and time" contains
        # the phrase "current date".
        # --------------------------------

        if any(phrase in text for phrase in [
            "current date and time",
            "current time",
            "what time is it",
            "what is the time",
        ]):
            return "get_current_datetime", {}

        if any(phrase in text for phrase in [
            "today's date",
            "current date",
            "what date is it",
            "date today",
            "what is today's date",
        ]):
            return "get_current_date", {}

        # --------------------------------
        # Unit conversion detection
        # --------------------------------

        unit_aliases = {
            "kilometers": "km",
            "kilometer": "km",
            "kilometres": "km",
            "kilometre": "km",
            "meters": "m",
            "metres": "m",
            "meter": "m",
            "metre": "m",
            "centimeters": "cm",
            "centimetres": "cm",
            "millimeters": "mm",
            "millimetres": "mm",
            "miles": "mile",
            "feet": "ft",
            "foot": "ft",
            "kilograms": "kg",
            "kilogram": "kg",
            "grams": "g",
            "gram": "g",
            "milligrams": "mg",
            "pounds": "lb",
            "pound": "lb",
            "celsius": "c",
            "fahrenheit": "f",
            "kelvin": "k",
        }

        unit_pattern = "|".join(
            sorted(unit_aliases.keys(), key=len, reverse=True)
        )

        match = re.search(
            rf"\b(-?\d+(?:\.\d+)?)\s*"
            rf"({unit_pattern}|km|cm|mm|kg|mg|lb|ft|mile|m|g|c|f|k)"
            rf"\b.*?\b(?:to|into|in)\s+"
            rf"({unit_pattern}|km|cm|mm|kg|mg|lb|ft|mile|m|g|c|f|k)\b",
            text
        )

        if match:
            value = float(match.group(1))
            from_unit = match.group(2)
            to_unit = match.group(3)

            from_unit = unit_aliases.get(from_unit, from_unit)
            to_unit = unit_aliases.get(to_unit, to_unit)

            return "convert_units", {
                "value": value,
                "from_unit": from_unit,
                "to_unit": to_unit,
            }

        # --------------------------------
        # Web search detection
        # --------------------------------

        search_patterns = [
            r"^(?:please\s+)?search\s+(?:the\s+web|online|the\s+internet)"
            r"(?:\s+for)?\s+",
            r"^(?:please\s+)?look\s+up\s+online\s+",
            r"^(?:please\s+)?find\s+online\s+",
        ]

        if any(
            re.search(pattern, text)
            for pattern in search_patterns
        ) or any(
            phrase in text
            for phrase in [
                "latest news",
                "latest developments",
            ]
        ):

            query = text

            for pattern in search_patterns:
                query = re.sub(pattern, "", query, count=1)

            query = query.strip(" .?!")

            return "web_search", {
                "query": query or message.strip(),
                "max_results": 5
            }

        # --------------------------------
        # Weather detection
        # --------------------------------

        weather_patterns = [
            r"\b(?:weather|temperature|forecast)\s+(?:in|at|for)\s+(.+)",
            r"\bwill\s+it\s+rain\s+(?:in|at)\s+(.+)",
            r"\b(?:next\s+7\s+days|next\s+seven\s+days)"
            r"(?:\s+of\s+weather)?\s+(?:in|for)\s+(.+)",
        ]

        for pattern in weather_patterns:

            weather_match = re.search(pattern, text)

            if weather_match:

                city = weather_match.group(1).strip(" .?!")

                # Remove time-related words after the city.
                city = re.sub(
                    r"\s+(?:tomorrow|today|this week|next week)$",
                    "",
                    city
                ).strip()

                if city:
                    return "get_weather", {
                        "city": city
                    }

        return None
    
    def format_weather_forecast(self, result: dict) -> str:
        """Format a seven-day forecast directly from Python data."""

        lines = [
            f"Here is the 7-day weather forecast for "
            f"{result['city']}, {result['country']}:"
        ]

        for day in result["forecast"]:
            lines.extend([
                "",
                f"**{day['weekday']}, {day['formatted_date']}**",
                f"Condition: {day['weather_description']}",
                f"Maximum temperature: {day['temperature_max']} "
                f"{day['temperature_unit']}",
                f"Minimum temperature: {day['temperature_min']} "
                f"{day['temperature_unit']}",
                f"Precipitation probability: "
                f"{day['precipitation_probability']}%",
            ])

        lines.extend([
            "",
            "Forecasts are predictions, not guarantees, "
            "and may change."
        ])

        return "\n".join(lines)
    
    # --------------------------------
    # 3. Format weather data for Llama
    # --------------------------------
    def build_weather_context(
        self,
        result: dict,
        forecast_requested: bool
    ) -> tuple[str, str]:

        if forecast_requested:

            forecast_context = "\n\n".join(
                (
                    f"Date: {day['formatted_date']}\n"
                    f"Weekday: {day['weekday']}\n"
                    f"Condition: {day['weather_description']}\n"
                    f"Maximum temperature: {day['temperature_max']} "
                    f"{day['temperature_unit']}\n"
                    f"Minimum temperature: {day['temperature_min']} "
                    f"{day['temperature_unit']}\n"
                    f"Maximum precipitation probability: "
                    f"{day['precipitation_probability']}%"
                )
                for day in result["forecast"]
            )

            weather_context = (
                f"City: {result['city']}, {result['country']}\n"
                f"Timezone: {result['timezone']}\n"
                f"Seven-day weather forecast:\n\n"
                f"{forecast_context}"
            )

            instructions = (
                "You are presenting a seven-day weather forecast.\n"
                "Give a clear and readable forecast for each day.\n"
                "Include the date, weather condition, minimum and maximum "
                "temperatures, and precipitation probability.\n"
                "Do not invent weather information.\n"
                "Do not display numerical weather codes, latitude, or longitude.\n"
                "Explain that forecasts are predictions, not guarantees.\n"
                "Do not claim that a particular day will have rain unless "
                "the supplied data supports that statement.\n"
                "Use the supplied weekday and formatted date exactly. "
                "Never calculate or invent weekday names.\n"
            )

        else:

            current = result["current"]

            weather_context = (
                f"City: {result['city']}, {result['country']}\n"
                f"Weather conditions: {current['weather_description']}\n"
                f"Temperature: {current['temperature']} "
                f"{current['temperature_unit']}\n"
                f"Feels-like temperature: {current['feels_like']} "
                f"{current['temperature_unit']}\n"
                f"Humidity: {current['humidity']}%\n"
                f"Precipitation: {current['precipitation']} mm\n"
                f"Wind speed: {current['wind_speed']} km/h\n"
                f"Daytime indicator: {current['is_day']}\n"
                f"Timezone: {result['timezone']}"
            )

            instructions = (
                "You are presenting current weather information.\n"
                "Give a concise, natural-language weather summary.\n"
                "Mention the city, weather description, temperature, "
                "feels-like temperature, humidity, and wind speed.\n"
                "Mention precipitation when useful.\n"
                "Interpret daytime indicator 1 as daytime and 0 as nighttime.\n"
                "Do not display latitude, longitude, or numerical weather codes.\n"
                "Do not invent weather conditions or measurements.\n"
                "Do not claim future weather conditions from current measurements.\n"
                "Do not infer why the feels-like temperature differs.\n"
                "Do not mention the time of day or observation time.\n"
                "Do not infer how a person feels from the measurements.\n"
                "Describe the supplied measurements without inventing details.\n"
            )

        return instructions, weather_context

    # --------------------------------
    # 4. Generate assistant response
    # --------------------------------
    
    async def generate_response(
        self,
        user_message: str,
        history=None,
        relevant_memories=None
    ) -> str:

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        # Add semantic memories
        if relevant_memories:
            memory_context = "\n".join(
                f"- {memory['content']}"
                for memory in relevant_memories
            )

            messages.append({
                "role": "system",
                "content": (
                    "Relevant remembered information:\n"
                    f"{memory_context}\n"
                    "Use these memories only when relevant."
                )
            })

        # Add conversation history
        if history:
            for item in history:
                messages.append({
                    "role": item["role"],
                    "content": item["content"],
                })

        # Add current user message
        messages.append({
            "role": "user",
            "content": user_message,
        })

        # Detect whether a Python tool is explicitly needed
        direct_tool = self.detect_direct_tool(user_message)

        if direct_tool:
            tool_name, arguments = direct_tool

            try:
                result = execute_tool(tool_name, arguments)

            except Exception as error:
                if tool_name == "web_search":
                    return (
                        "I couldn't retrieve web search results. "
                        "Please try again later or use a different query."
                    )

                if tool_name == "get_weather":
                    return (
                        "I couldn't retrieve weather information. "
                        "Please check the city name and try again."
                    )

                return f"Tool execution failed: {error}"

            # Handle web search
            if tool_name == "web_search":
                if not result:
                    return (
                        "I couldn't retrieve any web search results. "
                        "Please try again with a different search query."
                    )

                search_context = "\n\n".join(
                    (
                        f"Title: {item['title']}\n"
                        f"URL: {item['url']}\n"
                        f"Snippet: {item['snippet']}"
                    )
                    for item in result
                )

                messages.append({
                    "role": "system",
                    "content": (
                        "Answer using only information supported by these "
                        "search results for current information. Do not "
                        "invent facts. Include relevant source URLs.\n\n"
                        f"WEB SEARCH RESULTS:\n{search_context}"
                    )
                })

            # Handle weather
            elif tool_name == "get_weather":
                forecast_requested = self.is_forecast_request(user_message)

                if forecast_requested:
                    return self.format_weather_forecast(result)

                instructions, weather_context = self.build_weather_context(
                    result,
                    forecast_requested
                )

                messages.append({
                    "role": "system",
                    "content": (
                        instructions
                        + "\nUse only the following weather data:\n"
                        + weather_context
                    )
                })

            else:
                messages.append({
                    "role": "system",
                    "content": (
                        f"The Python tool {tool_name} returned: {result}. "
                        "Use this exact result to answer the user."
                    )
                })

            response = await self.client.chat(
                model=self.model,
                messages=messages,
            )

            return re.sub(
                r"^\s*assistant\s*\n+",
                "",
                response.message.content,
                flags=re.IGNORECASE
            ).strip()

        # Normal conversation: NEVER expose tools to the model.
        # This prevents accidental weather/search/calculator calls.
        response = await self.client.chat(
            model=self.model,
            messages=messages,
        )

        return re.sub(
            r"^\s*assistant\s*\n+",
            "",
            response.message.content,
            flags=re.IGNORECASE
        ).strip()

    # --------------------------------
    # 5. Check Ollama connection
    # --------------------------------
    async def check_connection(self) -> bool:

        try:

            models = await self.client.list()

            available_models = [
                model.model for model in models.models
            ]

            return self.model in available_models

        except Exception:
            return False


ollama_client = OllamaClient()