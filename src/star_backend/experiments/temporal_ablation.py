from typing import Dict, Any
import copy

import pandas as pd
import structlog

from star_backend.evaluation import evaluate_models

logger = structlog.get_logger()


TEMPORAL_CONFIGS = {

    # -----------------------------------------
    # Lag 1 only
    # -----------------------------------------
    "lag1_only": {
        "lags": [1],
        "lag_transforms": {
            1: ["rolling_mean_3"],
        },
    },

    # -----------------------------------------
    # Lag 1 + seasonal lag
    # -----------------------------------------
    "lag1_lag12": {
        "lags": [1, 12],
        "lag_transforms": {
            1: ["rolling_mean_3"],
        },
    },

    # -----------------------------------------
    # Same lags, no rolling means
    # Useful baseline
    # -----------------------------------------
    "lag1_lag12_no_rolling": {
        "lags": [1, 12],
        "lag_transforms": {},
    },

    # -----------------------------------------
    # Current production model
    # -----------------------------------------
    "production_model": {
        "lags": [1, 12],
        "lag_transforms": {
            1: ["rolling_mean_3"],
            12: ["rolling_mean_3"],
        },
    },
}


def run_temporal_ablation(
    gold_df: pd.DataFrame,
    config,
    best_params,
) -> Dict[str, Any]:

    logger.info(
        "starting_temporal_ablation",
        experiments=list(
            TEMPORAL_CONFIGS.keys()
        ),
    )

    results: Dict[str, Any] = {}

    experiment_df = (
        gold_df.rename(
            columns={
                "time_stamp": "ds",
                "case_count": "y",
            }
        )
        .copy()
    )

    experiment_df["ds"] = pd.to_datetime(
        experiment_df["ds"]
    )

    experiment_df["unique_id"] = "bilaspur_HP"

    for name, temporal_cfg in (
        TEMPORAL_CONFIGS.items()
    ):

        logger.info(
            "running_temporal_experiment",
            experiment=name,
        )

        temp_config = copy.deepcopy(
            config
        )

        temp_config.tuning.enabled = False
        temp_config.lgbm_params = best_params

        temp_config.lags = (
            temporal_cfg["lags"]
        )

        temp_config.lag_transforms = (
            temporal_cfg["lag_transforms"]
        )

        champion, summary = evaluate_models(
            nixtla_df=experiment_df,
            config=temp_config,
        )

        results[name] = {
            "champion": champion,
            "champion_rmse":
                summary["scores"][champion]["rmse"],
            "scores":
                summary["scores"],
            "lags":
                temporal_cfg["lags"],
            "lag_transforms":
                temporal_cfg["lag_transforms"],
        }

        logger.info(
            "temporal_experiment_complete",
            experiment=name,
            champion=champion,
            champion_rmse=
                summary["scores"][champion]["rmse"],
        )

    logger.info(
        "temporal_ablation_complete",
        experiments=len(results),
    )

    return results