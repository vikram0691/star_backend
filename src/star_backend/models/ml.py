# src/star_backend/models/ml.py

import structlog
import numpy as np
import pandas as pd
from typing import Optional

from mlforecast import MLForecast
from sklearn.preprocessing import FunctionTransformer
from mlforecast.target_transforms import GlobalSklearnTransformer

from lightgbm import LGBMRegressor

from .base import Forecaster, ModelRegistry
from ..features import build_lag_transforms
from ..exceptions import ModelTrainingError, InferenceError

logger = structlog.get_logger()

_log1p_transformer = FunctionTransformer(
    func=np.log1p,
    inverse_func=np.expm1,
    validate=True,
)

@ModelRegistry.register("lightgbm")
class MLEngine(Forecaster):
    """
    LightGBM-based forecasting engine using Nixtla MLForecast.

    Design principles:
    - Safe for small datasets (~60 points)
    - Hyperparameters injected or read from config
    - Log-stabilized target (log1p) for outbreak robustness
    - Fully registry-driven & pipeline-agnostic
    """

    def __init__(self, config, best_params: Optional[dict] = None):
        self.config = config
        self.params = best_params or config.lgbm_params
        self.mlf: Optional[MLForecast] = None

    def fit(self, df: pd.DataFrame) -> None:
        """
        Train the ML forecasting model.

        Expects df to contain:
        - unique_id
        - ds (datetime)
        - y (case_count)
        - dynamic exogenous variables (weather, sin/cos, flags)
        """
        try:
            logger.info(
                "fitting_ml_engine",
                model="lightgbm",
                rows=len(df),
                params=self.params,
            )

            self.mlf = MLForecast(
                models=[LGBMRegressor(**self.params)],
                freq=self.config.freq,
                lags=self.config.lags,
                lag_transforms=build_lag_transforms(
                    self.config.lag_transforms
                ),
                target_transforms=[
                    GlobalSklearnTransformer(_log1p_transformer)
                ],  # critical for outbreak stability
            )

            self.mlf.fit(
                df,
                id_col="unique_id",
                time_col="ds",
                target_col="y",
                static_features=[],  # all features are dynamic
            )

            logger.info("ml_engine_fit_complete")

        except Exception as e:
            logger.error("ml_engine_fit_failed", error=str(e))
            raise ModelTrainingError(
                f"LightGBM model training failed: {e}"
            ) from e

    def predict(
        self,
        horizon: int,
        X_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Generate recursive forecasts.

        X_df (if provided) MUST:
        - have length == horizon
        - contain future exogenous variables
        """
        if self.mlf is None:
            raise InferenceError(
                "Model must be fitted before calling predict()."
            )

        if X_df is not None:
            if len(X_df) != horizon:
                raise ValueError(
                    f"X_df length ({len(X_df)}) "
                    f"does not match horizon ({horizon})."
                )

            if "unique_id" not in X_df.columns:
                X_df = X_df.assign(
                    unique_id=self.config.series_id
                )

        return self.mlf.predict(h=horizon, X_df=X_df)
