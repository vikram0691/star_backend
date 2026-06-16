# src/star_backend/evaluation.py

from typing import Dict, Any, Tuple

import pandas as pd
import structlog

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from star_backend.models.base import ModelRegistry
from star_backend.models.ml import MLEngine
from star_backend.models.statistical import StatisticalEngine
from star_backend.tuning import HyperparameterTuner

logger = structlog.get_logger()


def calculate_metrics(
    actuals: pd.Series,
    preds: pd.Series,
) -> dict:
    """
    Calculates a suite of metrics for comparison.
    """
    mask = ~actuals.isna() & ~preds.isna()

    y_true = actuals[mask].astype(float)
    y_pred = preds[mask].astype(float)

    return {
        "rmse": float(
            root_mean_squared_error(
                y_true,
                y_pred,
            )
        ),
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),
        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),
    }


def evaluate_models(
    nixtla_df: pd.DataFrame,
    config,
) -> Tuple[str, Dict[str, Any]]:
    """
    Tournament evaluation.

    Competitors:
        - SeasonalNaive
        - AutoETS
        - AutoARIMA
        - ensemble
        - LightGBM

    Returns
    -------
    (champion_model_name, evaluation_summary)
    """

    results: Dict[str, Dict[str, float]] = {}

    logger.info("starting_model_evaluation")

    # ---------------------------------------------------------
    # 1. Statistical Tournament
    # ---------------------------------------------------------

    stat_candidates = (
        list(StatisticalEngine.AVAILABLE_MODELS.keys())
        + ["ensemble"]
    )

    for candidate in stat_candidates:

        stat_engine = StatisticalEngine(
            config=config,
            model_name=candidate,
        )

        metrics = stat_engine.cross_validate(
            df=nixtla_df,
            horizon=config.horizon,
            n_windows=config.tuning.cv_folds,
        )

        results[candidate] = metrics

        logger.info(
            "statistical_model_evaluated",
            model=candidate,
            metrics=metrics,
        )

    # ---------------------------------------------------------
    # 2. LightGBM Tournament Entry
    # ---------------------------------------------------------

    tuner = HyperparameterTuner(
        nixtla_df,
        config,
    )

    best_params = tuner.run()
    logger.info(
        "best_params_from_optuna",
        best_params=best_params,
    )
    ml_cls = ModelRegistry.get_model("lightgbm")

    ml_engine = ml_cls(
        config,
        best_params=best_params,
    )

    ml_metrics = ml_engine.cross_validate(
        nixtla_df,
        horizon=config.horizon,
        n_windows=config.tuning.cv_folds,
    )

    results["lightgbm"] = ml_metrics

    logger.info(
        "ml_evaluated",
        model="lightgbm",
        metrics=ml_metrics,
    )

    # ---------------------------------------------------------
    # 3. Champion Selection
    # ---------------------------------------------------------

    champion = min(
        results,
        key=lambda k: results[k]["rmse"],
    )

    logger.info(
        "tournament_complete",
        champion=champion,
        champion_rmse=results[champion]["rmse"],
    )

    logger.info(
        "tournament_scores",
        scores=results,
    )

    return champion, {
        "scores": results,
        "best_model": champion,
        "best_params": (
            best_params
            if champion == "lightgbm"
            else None
        ),
    }