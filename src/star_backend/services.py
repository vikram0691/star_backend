import pandas as pd
import structlog
from pathlib import Path
from typing import List, Dict, Any

from star_backend.config import get_settings, ForecastConfig
from star_backend.data import load_weather, aggregate_weather, impute_weather
from star_backend.pipeline import validate_observations, generate_cyclical_features
from star_backend.persistance import load_champion_model

logger = structlog.get_logger()

def prepare_inference_payload(weather_path: Path) -> pd.DataFrame:
    """Prepares the weather-only dataframe for recursive forecasting."""
    # ETL Process
    weather_df = load_weather(weather_path)
    weather_df = aggregate_weather(impute_weather(weather_df))

    # Mock case_count to satisfy validation schemas
    df = weather_df.copy()
    df["case_count"] = 0.0 
    
    # Apply historical domain flags
    # df["is_outbreak_2019"] = (df["time_stamp"].dt.year == 2019)
    df["is_covid_period"] = df["time_stamp"].between("2020-03-01", "2021-12-31")

    # Feature Engineering
    df = validate_observations(df)
    df = generate_cyclical_features(df)
    
    # Format for Nixtla MLForecast
    X_df = df.rename(columns={"time_stamp": "ds"})
    X_df["unique_id"] = "bilaspur_HP"
    return X_df

def run_forecast_service(horizon: int) -> List[Dict[str, Any]]:
    """
    Executes the prediction and returns a JSON-friendly list of objects.
    Bridges the gap from the end of training (Dec 2023) to the target date.
    """
    settings = get_settings()
    # Assuming models/ is at the same level as data/
    model_path = settings.model_file
    
    if not model_path.exists():
        logger.error("model_not_found", path=str(model_path))
        raise FileNotFoundError(f"Champion model not found at {model_path}")

    # Load Artifact
    artifact = load_champion_model(model_path)
    engine = artifact["engine"]

    # Build Input Features
    X_df = prepare_inference_payload(settings.future_weather_file)

    # Predict
    logger.info("running_recursive_forecast", horizon=horizon)
    forecast = engine.predict(horizon=horizon, X_df=X_df)
    
    # Identify the prediction column (usually 'LGBMRegressor')
    model_col = [c for c in forecast.columns if c not in ['unique_id', 'ds']][0]
    
    # --- CONVERT TO PERSONS ---
    # Apply expm1 is done internally by Nixtla; we now round to integers
    forecast[model_col] = forecast[model_col].clip(0).round(0).astype(int)
    
    # Format for Frontend (JSON)
    output = forecast[['ds', model_col]].rename(columns={model_col: "cases", "ds": "date"})
    output["date"] = output["date"].dt.strftime("%Y-%m-%d")
    
    return output.to_dict(orient="records")