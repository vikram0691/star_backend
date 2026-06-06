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
    engine: Forecaster, metrics: Dict[str, float], path: Path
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
            "metrics": metrics,
            "metadata": {
                "framework": "nixtla-lightgbm",
                "version": "1.0.0",
                "sample_size": 60,  # Based on your current dataset
            },
        }

        joblib.dump(artifact, path)

        logger.info(
            "model_persistence_success",
            path=str(path),
            rmse=f"{metrics['rmse']:.4f}",
            r2=f"{metrics['r2']:.4f}",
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
