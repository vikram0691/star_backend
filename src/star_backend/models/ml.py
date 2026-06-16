# src/star_backend/models/ml.py

import structlog
import numpy as np
import pandas as pd
from typing import Optional

from mlforecast import MLForecast
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from mlforecast.target_transforms import GlobalSklearnTransformer

from lightgbm import LGBMRegressor

from star_backend.models.base import Forecaster, ModelRegistry
from star_backend.features import build_lag_transforms
from star_backend.exceptions import ModelTrainingError, InferenceError

from star_backend.reporting.artifacts import (
    save_dataframe,
)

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

    def _init_mlf(self):
        """Internal helper to ensure MLForecast is initialized."""
        return MLForecast(
            models=[LGBMRegressor(**self.params)],
            freq=self.config.freq,
            lags=self.config.lags,
            lag_transforms=build_lag_transforms(self.config.lag_transforms),
            target_transforms=[GlobalSklearnTransformer(_log1p_transformer)],
        )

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

            self.mlf = self._init_mlf()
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
        
        return self.mlf.predict(h=horizon, X_df=X_df)

    def cross_validate(self, df: pd.DataFrame, horizon: int, n_windows: int) -> dict[str, float]:

        logger.info(
            "cross_validating_ml_engine",
            params=self.params,
        )        
        mlf_cv = self._init_mlf()
        cv_res = mlf_cv.cross_validation(
            df=df, h=horizon, n_windows=n_windows,
            step_size=horizon, id_col="unique_id",
            time_col="ds", target_col="y",
            static_features=[]
        )

        save_dataframe(
            cv_res,
            "lightgbm_cv_predictions.csv",
        )

        logger.info(
            "ml_cv_rows",
            rows=len(cv_res),
        )

        logger.info(
            "ml_cv_head",
            sample=cv_res.head().to_dict(orient="records"),
        )

        y_true = cv_res["y"].astype(float)
        y_pred = cv_res["LGBMRegressor"].astype(float)
        
        return {
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))
        }