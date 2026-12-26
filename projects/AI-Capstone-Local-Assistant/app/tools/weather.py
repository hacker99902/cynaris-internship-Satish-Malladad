import httpx
from datetime import date

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

def get_weather_description(code: int) -> str:
    """Convert Open-Meteo weather codes into readable descriptions."""
    weather_codes = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snowfall",
        73: "Moderate snowfall",
        75: "Heavy snowfall",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with slight hail",
        99: "Thunderstorm with heavy hail",
    }

    return weather_codes.get(code, "Unknown weather conditions")


def get_weather(city: str) -> dict:
    """
    Retrieve current weather and a 7-day forecast
    for a given city using Open-Meteo.
    """

    if not city or not city.strip():
        raise ValueError("City name cannot be empty")

    try:
        with httpx.Client(timeout=20) as client:

            # --------------------------------
            # Step 1: Convert city into coordinates
            # --------------------------------
            geo_response = client.get(
                GEOCODING_URL,
                params={
                    "name": city.strip(),
                    "count": 1,
                    "language": "en",
                    "format": "json",
                },
            )

            geo_response.raise_for_status()
            geo_data = geo_response.json()

            locations = geo_data.get("results")

            if not locations:
                raise ValueError(f"Location not found: {city}")

            location = locations[0]

            latitude = location["latitude"]
            longitude = location["longitude"]

            # --------------------------------
            # Step 2: Retrieve current weather
            # and 7-day forecast
            # --------------------------------
            weather_response = client.get(
                WEATHER_URL,
                params={
                    "latitude": latitude,
                    "longitude": longitude,

                    "current": [
                        "temperature_2m",
                        "relative_humidity_2m",
                        "apparent_temperature",
                        "is_day",
                        "precipitation",
                        "weather_code",
                        "wind_speed_10m",
                    ],

                    "daily": [
                        "weather_code",
                        "temperature_2m_max",
                        "temperature_2m_min",
                        "precipitation_probability_max",
                    ],

                    "forecast_days": 7,
                    "timezone": "auto",
                },
            )

            weather_response.raise_for_status()
            weather_data = weather_response.json()

            # --------------------------------
            # Step 3: Process current weather
            # --------------------------------
            current = weather_data["current"]
            current_units = weather_data["current_units"]

            weather_code = current["weather_code"]

            current_weather = {
                "temperature": current["temperature_2m"],
                "temperature_unit": current_units["temperature_2m"],
                "feels_like": current["apparent_temperature"],
                "humidity": current["relative_humidity_2m"],
                "precipitation": current["precipitation"],
                "wind_speed": current["wind_speed_10m"],
                "weather_code": weather_code,
                "weather_description": get_weather_description(
                    weather_code
                ),
                "is_day": current["is_day"],
                "time": current["time"],
            }

            # --------------------------------
            # Step 4: Process 7-day forecast
            # --------------------------------
            daily = weather_data["daily"]
            daily_units = weather_data["daily_units"]

            forecast = []

            for index in range(len(daily["time"])):

                daily_code = daily["weather_code"][index]

                forecast_date = date.fromisoformat(
                    daily["time"][index]
                )

                forecast.append({
                    "date": daily["time"][index],
                    "weekday": forecast_date.strftime("%A"),
                    "formatted_date": forecast_date.strftime("%d %B %Y"),

                    "weather_code": daily_code,

                    "weather_description": get_weather_description(
                        daily_code
                    ),

                    "temperature_max": daily["temperature_2m_max"][index],
                    "temperature_min": daily["temperature_2m_min"][index],

                    "temperature_unit": daily_units[
                        "temperature_2m_max"
                    ],

                    "precipitation_probability": daily[
                        "precipitation_probability_max"
                    ][index],

                    "precipitation_probability_unit": daily_units.get(
                        "precipitation_probability_max", "%"
                    ),
                })

            # --------------------------------
            # Step 5: Return complete weather data
            # --------------------------------
            return {
                "city": location["name"],
                "country": location.get("country", ""),

                "latitude": latitude,
                "longitude": longitude,

                "current": current_weather,

                "forecast": forecast,

                "forecast_days": len(forecast),

                "timezone": weather_data.get("timezone"),
            }

    except httpx.HTTPError as error:
        raise RuntimeError(
            f"Weather API request failed: {error}"
        ) from error
