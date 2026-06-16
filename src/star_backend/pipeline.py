# src/star_backend/pipeline.py
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import structlog
import json

from star_backend.data import (
    load_clinical,
    load_weather,
    impute_weather,
    aggregate_cases,
    aggregate_weather,
)
from star_backend.schemas.observations import TrainingObservation
from star_backend.exceptions import DataValidationError
from star_backend.models.base import ModelRegistry
from star_backend.config import ForecastConfig
from star_backend.persistance import save_champion_model
from star_backend.models.statistical import StatisticalEngine

import star_backend.models.ml
import star_backend.models.statistical
from star_backend.evaluation import evaluate_models

from star_backend.reporting.artifacts import (
    save_dataframe,
    save_json,
)

logger = structlog.get_logger()

def validate_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validates the physical reality of each monthly observation using Pydantic.
    This function is the ONLY defensive gatekeeper in the system.
    """
    try:
        records = df.to_dict(orient="records")
        validated = [
            TrainingObservation(**rec).model_dump()
            for rec in records
        ]

        validated_df = pd.DataFrame(validated)

        # Preserve pandas datetime dtype after Pydantic validation
        validated_df["time_stamp"] = pd.to_datetime(
            validated_df["time_stamp"]
        )

        logger.info(
            "observation_validation_success",
            rows=len(validated_df)
        )

        return validated_df

    except Exception as e:
        logger.error("observation_validation_failed", error=str(e))
        raise DataValidationError(
            "Gold dataset failed physical reality validation"
        ) from e

def generate_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds derived cyclical features AFTER validation.
    These are mathematical encodings, not physical observations.
    """
    ts = pd.to_datetime(df["time_stamp"])

    df["sin_month"] = np.sin(2 * np.pi * ts.dt.month / 12)
    df["cos_month"] = np.cos(2 * np.pi * ts.dt.month / 12)

    return df

def build_gold_dataset(
    clinical_path: Path,
    weather_path: Path,
) -> pd.DataFrame:
    """
    Builds the validated monthly gold dataset used for all modeling.
    """

    logger.info("loading_raw_data")

    clinical_df = load_clinical(clinical_path)
    weather_df = load_weather(weather_path)

    weather_df = impute_weather(weather_df)

    cases_monthly = aggregate_cases(clinical_df)
    weather_monthly = aggregate_weather(weather_df)

    gold_df = pd.merge(
        cases_monthly,
        weather_monthly,
        on="time_stamp",
        how="left",
    )

    # Domain flags (still reality, not modeling tricks)
    # gold_df["is_outbreak_2019"] = (
    #     gold_df["time_stamp"].dt.year == 2019
    # )
    gold_df["is_covid_period"] = gold_df["time_stamp"].between(
        "2020-03-01", "2021-12-31"
    )

    # 🔐 SINGLE VALIDATION POINT
    gold_df = validate_observations(gold_df)

    # Derived features come AFTER validation
    gold_df = generate_cyclical_features(gold_df)

    save_dataframe(
        gold_df,
        "gold_dataset.csv",
    )

    return gold_df

def run_training_pipeline(
    gold_df: pd.DataFrame,
    config: ForecastConfig,
):
    """
    Trains the selected forecasting model.
    Assumes `gold_df` has already passed validation.
    """

    logger.info(
        "starting_training_pipeline",
        model_type=config.model_type,
    )

    # Nixtla schema alignment
    nixtla_df = gold_df.rename(
        columns={
            "time_stamp": "ds",
            "case_count": "y",
        }
    )
    nixtla_df["ds"] = pd.to_datetime(nixtla_df["ds"])
    nixtla_df["unique_id"] = "bilaspur_HP"

   # ---- Model Evaluation (CV + Tuning + Selection) ----
    champion, eval_summary = evaluate_models(
        nixtla_df=nixtla_df,
        config=config,
    )

    save_json(
        eval_summary,
        "model_evaluation.json",
    )

    logger.info(
        "champion_selected",
        champion=champion,
        scores=eval_summary["scores"],
    )

    # ---- Final Training on Full Data ----
    if champion == "lightgbm":

        engine_cls = ModelRegistry.get_model("lightgbm")

        champion_engine = engine_cls(
            config,
            eval_summary["best_params"],
        )

    else:

        champion_engine = StatisticalEngine(
            config=config,
            model_name=champion,
        )

    champion_engine.fit(nixtla_df)

    logger.info("model_training_complete", champion=champion)

    # ---- Step 3: Persistence ----
    model_path = Path("models/champion_model.joblib")
    
    # FIX: Use 'champion_engine' and pull metrics from 'eval_summary'
    save_champion_model(
        engine=champion_engine,
        eval_summary=eval_summary,
        path=model_path,
    )

    return champion_engine, eval_summary


def process_forecast(
    clinical_path: Path,    
    weather_path: Path,
    output_dir: Path,
    config: ForecastConfig,
) -> Dict[str, Any]:
    """
    High-level orchestration used by CLI and API.
    """

    gold_df = build_gold_dataset(
        clinical_path=clinical_path,
        weather_path=weather_path,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    gold_path = output_dir / "gold_dataset.csv"
    gold_df.to_csv(gold_path, index=False)

    # ---- Train & Select Model ----
    engine, eval_summary = run_training_pipeline(
        gold_df=gold_df,
        config=config,
    )

    logger.info(
        "forecast_pipeline_complete",
        model=eval_summary["best_model"],
        gold_rows=len(gold_df),
        output=str(gold_path),
    )

    return {
        "status": "success",
        "champion_model": eval_summary["best_model"],
        "evaluation": eval_summary,
        "gold_dataset": str(gold_path),
        "rows": len(gold_df),
    }