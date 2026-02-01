import pandas as pd
import structlog
from typing import Optional

from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, AutoETS, AutoARIMA

from star_backend.models.base import Forecaster, ModelRegistry
from star_backend.exceptions import ModelTrainingError, InferenceError

logger = structlog.get_logger()


@ModelRegistry.register("statistical")
class StatisticalEngine(Forecaster):
    """
    Statistical baseline forecasting engine.

    Purpose:
    - Provide strong classical baselines
    - Act as fallback if ML overfits or fails
    - Anchor champion–challenger selection
    """

    def __init__(self, config):
        self.config = config
        self._train_df: Optional[pd.DataFrame] = None

        self.models = [
            SeasonalNaive(season_length=config.season_length),
            AutoETS(season_length=config.season_length),
            AutoARIMA(season_length=config.season_length),
        ]

        self.sf = StatsForecast(
            models=self.models,
            freq=config.freq,
            n_jobs=config.n_jobs,
        )

    def fit(self, df: pd.DataFrame) -> None:
        """
        Stores historical data.

        StatsForecast fits lazily during forecast(),
        so this step validates and caches input only.
        """
        if df is None or df.empty:
            raise ModelTrainingError(
                "Empty training data provided to StatisticalEngine."
            )

        self._train_df = df

        logger.info(
            "statistical_engine_initialized",
            rows=len(df),
            models=[m.__class__.__name__ for m in self.models],
        )

    def predict(
        self,
        horizon: int,
        X_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generates forecasts using historical data only.

        Notes:
        - X_df is intentionally ignored
        - Statistical models do not use exogenous regressors here
        """
        if self._train_df is None:
            raise InferenceError(
                "StatisticalEngine must be fitted before prediction."
            )

        try:
            logger.info(
                "running_statistical_forecast",
                horizon=horizon,
            )

            return self.sf.forecast(
                df=self._train_df,
                h=horizon,
            )

        except Exception as e:
            logger.error(
                "statistical_forecast_failed",
                error=str(e),
            )
            raise InferenceError(
                f"Statistical forecast failed: {e}"
            ) from e
