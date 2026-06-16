# src/star_backend/experiments/ablation.py

from typing import Dict, Any

import pandas as pd
import structlog
import copy

from star_backend.evaluation import evaluate_models
from star_backend.experiments.feature_sets import (
    MAIN_ABLATIONS,
    WEATHER_ABLATIONS,
)

logger = structlog.get_logger()


def run_ablation_study(
    gold_df: pd.DataFrame,
    config,
    feature_sets,
    best_params,
) -> Dict[str, Any]:
    """
    Runs feature ablation experiments.

    Each feature set is evaluated independently using
    the exact same tournament pipeline:

        SeasonalNaive
        AutoETS
        AutoARIMA
        Ensemble
        LightGBM

    Returns
    -------
    {
        feature_set_name: {
            champion: ...,
            scores: ...
        }
    }
    """

    ablation_config = copy.deepcopy(config)
    ablation_config.tuning.enabled = False

    ablation_config.lgbm_params = best_params
    
    results: Dict[str, Any] = {}

    logger.info(
        "starting_ablation_study",
        experiments=list(feature_sets.keys()),
    )

    for feature_set_name, feature_columns in feature_sets.items():

        logger.info(
            "running_ablation_experiment",
            feature_set=feature_set_name,
        )

        required_cols = [
            "time_stamp",
            "case_count",
            *feature_columns,
        ]

        experiment_df = (
            gold_df[required_cols]
            .copy()
            .rename(
                columns={
                    "time_stamp": "ds",
                    "case_count": "y",
                }
            )
        )

        experiment_df["ds"] = pd.to_datetime(
            experiment_df["ds"]
        )

        experiment_df["unique_id"] = "bilaspur_HP"

        champion, summary = evaluate_models(
            nixtla_df=experiment_df,
            config=ablation_config,
        )

        results[feature_set_name] = {
            "champion": champion,
            "champion_rmse":
                summary["scores"][champion]["rmse"],
            "scores": summary["scores"],
        }

        logger.info(
            "ablation_experiment_complete",
            feature_set=feature_set_name,
            champion=champion,
            champion_rmse=summary["scores"][champion]["rmse"],
        )

    logger.info(
        "ablation_study_complete",
        experiments=len(results),
    )

    return results