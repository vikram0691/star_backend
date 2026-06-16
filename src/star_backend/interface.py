import typer
import structlog
import pandas as pd
from pathlib import Path
from typing import Optional

# Using your existing Pydantic structure
from star_backend.config import get_settings, ForecastConfig
from star_backend.data import load_weather, impute_weather, aggregate_weather
from star_backend.pipeline import validate_observations, generate_cyclical_features
from star_backend.persistance import load_champion_model

app = typer.Typer(help="STAR: Scrub Typhus Analysis & Reporting System")
logger = structlog.get_logger()

@app.callback()
def main():
    """
    Main entry point for the STAR CLI.
    Ensures that commands like 'predict' and 'run' are recognized as subcommands.
    """
    pass

def create_prediction_payload(weather_path: Path, horizon: int) -> pd.DataFrame:
    """
    Core logic to build the 'Future Gold' dataset for inference.
    Zero Clinical Data required.
    """
    # 1. Weather ETL
    weather_df = load_weather(weather_path)
    weather_df = aggregate_weather(impute_weather(weather_df))

    # 2. Mocking for Schema Consistency
    # We add a dummy 'case_count' so it passes TrainingObservation validation
    gold_df = weather_df.copy()
    gold_df["case_count"] = 0.0 

    # gold_df["is_outbreak_2019"] = (
    #     gold_df["time_stamp"].dt.year == 2019
    # )
    gold_df["is_covid_period"] = gold_df["time_stamp"].between(
        "2020-03-01", "2021-12-31"
    )

    # 3. Apply the same mathematical/domain features used in training
    gold_df = validate_observations(gold_df)
    gold_df = generate_cyclical_features(gold_df)

    # 4. Nixtla Alignment (rename time_stamp to ds)
    X_df = gold_df.rename(columns={"time_stamp": "ds"}).head(horizon)
    X_df["unique_id"] = "bilaspur_HP"
    
    return X_df

@app.command()
def predict(
    weather_file: Optional[Path] = typer.Option(None, "--weather-file", "-wf"),
    horizon: Optional[int] = typer.Option(None, "--horizon", "-h")
):
    """Generate future forecasts using weather data only."""
    settings = get_settings()
    config = ForecastConfig()
    
    w_path = weather_file or settings.weather_file
    h_count = horizon or config.horizon
    model_path = Path("models") / "champion_model.joblib"

    try:
        # Load the fitted brain
        artifact = load_champion_model(model_path)
        engine = artifact["engine"]

        # Build the inputs (No Clinical Data used)
        X_df = create_prediction_payload(w_path, h_count)

        # Run model
        forecast = engine.predict(horizon=h_count, X_df=X_df)
        
        # Format for output
        model_col = [c for c in forecast.columns if c not in ['unique_id', 'ds']][0]
        output = forecast[['ds', model_col]].rename(columns={model_col: "forecasted_cases"})
        
        output["forecasted_cases"] = output["forecasted_cases"].clip(0).round(0).astype(int)
        
        typer.secho("\n📈 Forecast Results:", fg=typer.colors.CYAN, bold=True)
        typer.echo(output.to_string(index=False))

    except Exception as e:
        logger.error("prediction_failed", error=str(e))
        typer.secho(f"Error: {e}", fg=typer.colors.RED)

if __name__ == "__main__":
    app()