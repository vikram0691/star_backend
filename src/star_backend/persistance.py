import joblib
import structlog
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from sklearn.preprocessing import FunctionTransformer
from mlforecast.target_transforms import GlobalSklearnTransformer

from star_backend.models.base import Forecaster

logger = structlog.get_logger()

_log1p_transformer = FunctionTransformer(
    func=np.log1p,
    inverse_func=np.expm1,
    validate=True,
)


def save_champion_model(
    engine: Forecaster, 
    eval_summary: Dict[str, Any], 
    path: Path
) -> None:
    """
    Saves the fitted engine and its performance metadata to a joblib file.

    Parameters:
        engine: The fitted Forecaster instance (e.g., MLEngine).
        metrics: The CV metrics dictionary (RMSE, MAE, R2).
        path: Destination file path (e.g., models/champion.joblib).
    """
    try:
        # Ensure the directory exists
        path.parent.mkdir(parents=True, exist_ok=True)

        # Build the artifact payload
        artifact = {
            "engine": engine,
            "champion": eval_summary["best_model"],
            "champion_metrics":
                eval_summary["scores"][
                    eval_summary["best_model"]
                ],
            "all_scores":
                eval_summary["scores"],
            "best_params":
                eval_summary["best_params"],
            "metadata": {
                "framework": "star_backend",
                "version": "1.0.0",
            },
        }

        joblib.dump(artifact, path)

        champion_metrics = artifact["champion_metrics"]

        logger.info(
            "model_persistence_success",
            path=str(path),
            champion=artifact["champion"],
            rmse=f"{champion_metrics['rmse']:.4f}",
            r2=f"{champion_metrics['r2']:.4f}",
        )
    except Exception as e:
        logger.error("model_persistence_failed", error=str(e))
        raise


def load_champion_model(path: Path) -> Dict[str, Any]:
    """
    Loads a saved model artifact from disk.

    Returns:
        A dictionary containing 'engine', 'metrics', and 'metadata'.
    """
    if not path.exists():
        logger.error("model_load_failed_not_found", path=str(path))
        raise FileNotFoundError(f"No model artifact found at {path}")

    try:
        artifact = joblib.load(path)
        logger.info(
            "model_load_success",
            path=str(path),
            model_type=type(artifact["engine"]).__name__,
        )
        return artifact
    except Exception as e:
        logger.error("model_load_failed", error=str(e))
        raise
