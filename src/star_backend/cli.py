# src/star_backend/cli.py
import typer
import structlog
import json
from pathlib import Path
from typing import Annotated, Optional

from star_backend.logging_conf import configure_logging
from star_backend.config import get_settings, ForecastConfig
from star_backend.pipeline import process_forecast

from star_backend.experiments.ablation import run_ablation_study
from star_backend.pipeline import build_gold_dataset

from star_backend.reporting.artifacts import (
    save_json,
    load_json,
)


from star_backend.experiments.feature_sets import (
    MAIN_ABLATIONS,
    WEATHER_ABLATIONS,
)

from star_backend.experiments.temporal_ablation import (
    run_temporal_ablation,
)


app = typer.Typer(add_completion=False)
logger = structlog.get_logger()

@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging")):
    """
    This function runs ALWAYS, before any specific command.
    """
    configure_logging(verbose = verbose)
    if verbose:
        logger.info("Verbose mode enabled")
        
@app.command()
def run(
    clinical_file: Annotated[
        Optional[Path], 
        typer.Option(
            "--clinical-file", "-cf", 
            help="Path to the Excel file containing clinical case data (individual records)."
        )
    ] = None,
    weather_file: Annotated[
        Optional[Path], 
        typer.Option(
            "--weather-file", "-wf", 
            help="Path to the weather data file containing daily temperature and rainfall measures."
        )
    ] = None,
    output_dir: Annotated[
        Optional[Path], 
        typer.Option(
            "--output-dir", "-o", 
            help="Directory where the validated gold_dataset.csv and forecast results will be saved."
        )
    ] = None,
    ):
    """
    Main command that greets the user.
    """
    settings = get_settings()
    config = ForecastConfig()


    clinical_file = clinical_file or settings.clinical_file
    weather_file = weather_file or settings.weather_file
    output_dir = output_dir or settings.output_dir

    if output_dir is None:
        output_dir = settings.output_dir

    try:
        result = process_forecast(clinical_file, weather_file, output_dir, config)
        typer.secho("Forecast processing completed successfully!", fg=typer.colors.GREEN, bold = True)
    except Exception as e:
        logger.error(f"Error processing forecast:", error=str(e))
        raise typer.Exit(code=1)

    logger.info(f"Data files loaded successfully. Output will be saved to {output_dir}")



@app.command()
def ablation(
    clinical_file: Annotated[
        Optional[Path],
        typer.Option(
            "--clinical-file",
            "-cf",
            help="Path to clinical dataset.",
        ),
    ] = None,
    weather_file: Annotated[
        Optional[Path],
        typer.Option(
            "--weather-file",
            "-wf",
            help="Path to weather dataset.",
        ),
    ] = None,
):
    """
    Run feature ablation experiments.
    """

    settings = get_settings()
    config = ForecastConfig()

    clinical_file = clinical_file or settings.clinical_file
    weather_file = weather_file or settings.weather_file

    gold_df = build_gold_dataset(
        clinical_path=clinical_file,
        weather_path=weather_file,
    )

    evaluation = load_json(
        "model_evaluation.json"
    )

    # LOAD BEST PARAMS FROM TRAINING RUN
    evaluation = load_json(
        "model_evaluation.json"
    )

    if evaluation["best_model"] != "lightgbm":
        raise ValueError(
            "Ablation studies require a LightGBM champion model."
        )

    best_params = evaluation["best_params"]

    if best_params is None:
        raise ValueError(
            "No LightGBM best_params found. "
            "Run training first."
        )

    main_results = run_ablation_study(
        gold_df=gold_df,
        config=config,
        feature_sets=MAIN_ABLATIONS,
        best_params=best_params,
    )

    weather_results = run_ablation_study(
        gold_df=gold_df,
        config=config,
        feature_sets=WEATHER_ABLATIONS,
        best_params=best_params,
    )

    temporal_results = run_temporal_ablation(
        gold_df=gold_df,
        config=config,
        best_params=best_params,
    )
    
    save_json(
        main_results,
        "ablation_results.json",
    )

    save_json(
        weather_results,
        "weather_ablation.json",
    )

    save_json(
        temporal_results,
        "temporal_experiment.json",
    )

    typer.echo(
        json.dumps(
            {
                "main_ablations":
                    main_results,
                "weather_ablations":
                    weather_results,
                "temporal_ablations":
                    temporal_results,
            },
            indent=2,
            default=str,
        )
    )