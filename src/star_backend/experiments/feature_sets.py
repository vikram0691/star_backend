# src/star_backend/experiments/feature_sets.py

"""
Feature subsets used for scientific ablation studies.

IMPORTANT:
- Do NOT include:
    time_stamp
    case_count

These are automatically added by the ablation runner.
"""

# ==========================================================
# TABLE 2 / FIGURE 4
# Main scientific ablations
# ==========================================================

MAIN_ABLATIONS = {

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

    "no_weather": [
        "sin_month",
        "cos_month",
        "is_covid_period",
    ],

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

    "seasonality_only": [
        "sin_month",
        "cos_month",
    ],
}


# ==========================================================
# TABLE 3 / FIGURE 5
# Weather decomposition
# ==========================================================

WEATHER_ABLATIONS = {

    "humidity_only": [
        "minimum_humidity",
        "maximum_humidity",
    ],

    "temperature_only": [
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
    ],

    "rainfall_only": [
        "rain_fall",
    ],

    "wind_only": [
        "wind_speed_kmph",
    ],

    "humidity_temperature": [
        "minimum_humidity",
        "maximum_humidity",
        "atm_min_temp",
        "atm_max_temp",
        "soil_min_temp",
        "soil_max_temp",
    ],
}