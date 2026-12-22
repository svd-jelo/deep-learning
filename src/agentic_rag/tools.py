from geopy.geocoders import Nominatim
import requests
from huggingface_hub import list_models
from pathlib import Path
from langchain.tools import tool
from tavily import TavilyClient
from dotenv import load_dotenv
import os

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT_DIR / '.env'
load_dotenv(ENV_PATH, override=True)

# Search tool
@tool
def search_web(query: str) -> str:
    """Useful for using the web to answer questions."""
    client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    return str(client.search(query))

# Weather tool
@tool
def get_weather(location_name: str) -> str:
    """Get the current weather at the specified location."""
    WMO_CODES = {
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
        71: "Slight snow fall",
        73: "Moderate snow fall",
        75: "Heavy snow fall",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with slight hail",
        99: "Thunderstorm with heavy hail",
    }

    geolocator = Nominatim(user_agent="my_city_locator_app")
    location = geolocator.geocode(location_name)

    if location:
        latitude = location.latitude
        longitude = location.longitude
    else:
        raise Exception(f"Location not found: {location_name}")

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current_weather": True
    }

    response = requests.get(url, params=params)
    response.raise_for_status()  # Raises an error if the request failed

    data = response.json()
    current = data["current_weather"]
    return (
        f"The weather in {location_name} is "
        f"{WMO_CODES[current['weathercode']]} "
        f"with temperatures of around {current['temperature']}°C "
        f"and wind speeds of around {current['windspeed']} km/h"
    )

# Hugging face stats tool
@tool
def get_hub_stats(author: str) -> str:
    """Fetches the most downloaded model from a specific author on the Hugging Face Hub."""
    try:
        models = list(list_models(author=author, sort="downloads", limit=1))

        if models:
            model = models[0]
            return f"The most downloaded model by {author} is {model.id} with {model.downloads:,} downloads."
        else:
            return f"No models found for author {author}."

    except Exception as e:
        return f"Error fetching models for {author}: {str(e)}"