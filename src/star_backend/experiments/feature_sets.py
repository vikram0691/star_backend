# src/star_backend/experiments/feature_sets.py

"""
Feature subsets used for scientific ablation studies.

IMPORTANT:
- Do NOT include:
    time_stamp
    case_count

These are automatically added by the ablation runner.
"""

FEATURE_SETS = {
    # --------------------------------------------------
    # Full production model
    # --------------------------------------------------
    "full": [
        "rain_fall",
        "evaporation",
        "minimum_humidity",
        "maximum_humidity",
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
        "wind_speed_kmph",
        "sin_month",
        "cos_month",
        "is_covid_period",
    ],

    # --------------------------------------------------
    # Remove all weather
    # Tests whether weather actually helps
    # --------------------------------------------------
    "no_weather": [
        "sin_month",
        "cos_month",
        "is_covid_period",
    ],

    # --------------------------------------------------
    # Remove seasonality encodings
    # Tests whether explicit seasonal features help
    # --------------------------------------------------
    "no_seasonality": [
        "rain_fall",
        "evaporation",
        "minimum_humidity",
        "maximum_humidity",
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
        "wind_speed_kmph",
        "is_covid_period",
    ],

    # --------------------------------------------------
    # Remove covid indicator
    # Tests whether pandemic-era information matters
    # --------------------------------------------------
    "no_covid": [
        "rain_fall",
        "evaporation",
        "minimum_humidity",
        "maximum_humidity",
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
        "wind_speed_kmph",
        "sin_month",
        "cos_month",
    ],

    # --------------------------------------------------
    # Weather only
    # No seasonality encoding
    # --------------------------------------------------
    "weather_only": [
        "rain_fall",
        "evaporation",
        "minimum_humidity",
        "maximum_humidity",
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
        "wind_speed_kmph",
    ],

    # --------------------------------------------------
    # Seasonality only
    # No weather
    # --------------------------------------------------
    "seasonality_only": [
        "sin_month",
        "cos_month",
    ],

    # --------------------------------------------------
    # Humidity only
    # --------------------------------------------------
    "humidity_only": [
        "minimum_humidity",
        "maximum_humidity",
    ],

    # --------------------------------------------------
    # Temperature only
    # --------------------------------------------------
    "temperature_only": [
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
    ],

    # --------------------------------------------------
    # Rainfall only
    # --------------------------------------------------
    "rainfall_only": [
        "rain_fall",
    ],

    # --------------------------------------------------
    # Wind only
    # --------------------------------------------------
    "wind_only": [
        "wind_speed_kmph",
    ],

    # --------------------------------------------------
    # Humidity + Temperature
    # --------------------------------------------------
    "humidity_temperature": [
        "minimum_humidity",
        "maximum_humidity",
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
    ],
}