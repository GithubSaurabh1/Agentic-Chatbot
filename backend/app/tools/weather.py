"""
Weather tool using wttr.in API.

wttr.in is a free weather service that provides:
- Current weather conditions
- Temperature, humidity, wind
- Location-based data worldwide
- No API key required!

Examples:
- wttr.in/London - Weather in London
- wttr.in/Tokyo - Weather in Tokyo
- wttr.in/~Eiffel+Tower - Weather near Eiffel Tower

Website: https://github.com/chubin/wttr.in
"""

from langchain_core.tools import tool
import requests


@tool
def get_weather(input: str) -> str:
    """
    Get current weather for any location worldwide.
    
    This tool fetches real-time weather data including:
    - Temperature (current and feels like)
    - Conditions (sunny, cloudy, rainy, etc.)
    - Humidity percentage
    - Wind speed
    - Visibility
    
    Args:
        input: Location name (e.g., "London", "Tokyo", "New York")
    
    Returns:
        Formatted weather report with emoji icons
    
    Examples:
        get_weather.invoke({"input": "London"})
        get_weather.invoke({"input": "Tokyo"})
        get_weather.invoke({"input": "New York"})
    """
    location = input.strip() or "London"
    
    try:
        # wttr.in API endpoint (JSON format)
        url = f"http://wttr.in/{location}?format=j1"
        
        # Make request with timeout
        response = requests.get(url, timeout=5)
        
        # Check if location was found
        if response.status_code != 200:
            return f"❌ Could not find weather for '{location}'. Please check the location name."
        
        # Parse JSON response
        data = response.json()
        
        # Extract data
        current = data['current_condition'][0]
        location_info = data['nearest_area'][0]
        today = data['weather'][0]
        
        # Get location details
        area_name = location_info['areaName'][0]['value']
        country = location_info['country'][0]['value']
        
        # Get current conditions
        temp_c = current['temp_C']
        feels_like_c = current['FeelsLikeC']
        weather_desc = current['weatherDesc'][0]['value']
        humidity = current['humidity']
        wind_speed = current['windspeedKmph']
        visibility = current['visibility']
        
        # Get today's range
        min_temp = today['mintempC']
        max_temp = today['maxtempC']
        
        # Format response with emojis
        response_text = f"""🌤️ **Weather in {area_name}, {country}**

🌡️ **Current:** {temp_c}°C (Feels like: {feels_like_c}°C)
📊 **Today's Range:** {min_temp}°C - {max_temp}°C
☁️ **Conditions:** {weather_desc}
💧 **Humidity:** {humidity}%
🌬️ **Wind:** {wind_speed} km/h
👁️ **Visibility:** {visibility} km"""

        return response_text
    
    except requests.Timeout:
        return f"⏱️ Weather request timed out for '{location}'. Please try again."
    
    except requests.RequestException as e:
        return f"❌ Network error: {str(e)}"
    
    except KeyError as e:
        return f"❌ Could not parse weather data for '{location}'. Location might not exist."
    
    except Exception as e:
        return f"❌ Unexpected error getting weather: {str(e)}"


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the weather tool:
    python backend/app/tools/weather.py
    """
    
    print("=" * 70)
    print("TESTING WEATHER TOOL")
    print("=" * 70)
    
    # Test multiple locations
    test_locations = ["London", "Tokyo", "New York", "Mumbai"]
    
    for location in test_locations:
        print(f"\n📍 Location: {location}")
        print("-" * 70)
        
        try:
            result = get_weather.invoke({"input": location})
            print(result)
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print()
    
    print("=" * 70)
    print("✓ Weather tool test complete!")
    print("=" * 70)
    
    # Usage tips
    print("\n💡 Usage Tips:")
    print("- Works with city names: 'Paris', 'Berlin', 'Sydney'")
    print("- Works with landmarks: '~Eiffel Tower', '~Big Ben'")
    print("- Works with coordinates: '48.8567,2.3508'")
    print("- No API key required!")