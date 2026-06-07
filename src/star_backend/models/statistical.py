import pandas as pd
import structlog
from typing import Optional

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from statsforecast import StatsForecast
from statsforecast.models import (
    SeasonalNaive,
    AutoETS,
    AutoARIMA,
)

from star_backend.models.base import (
    Forecaster,
    ModelRegistry,
)

from star_backend.exceptions import (
    ModelTrainingError,
    InferenceError,
)

logger = structlog.get_logger()


@ModelRegistry.register("statistical")
class StatisticalEngine(Forecaster):
    """
    Statistical forecasting engine.

    Supports:
        - SeasonalNaive
        - AutoETS
        - AutoARIMA
        - ensemble (mean forecast of all statistical models)

    AVAILABLE_MODELS is the single source of truth for
    all supported statistical models.
    """

    AVAILABLE_MODELS = {
        "SeasonalNaive": lambda cfg: SeasonalNaive(
            season_length=cfg.season_length
        ),
        "AutoETS": lambda cfg: AutoETS(
            season_length=cfg.season_length
        ),
        "AutoARIMA": lambda cfg: AutoARIMA(
            season_length=cfg.season_length
        ),
    }

    def __init__(
        self,
        config,
        model_name: str = "ensemble",
    ):
        self.config = config
        self.model_name = model_name
        self._train_df: Optional[pd.DataFrame] = None

        if model_name == "ensemble":
            self.models = [
                factory(config)
                for factory in self.AVAILABLE_MODELS.values()
            ]

        elif model_name in self.AVAILABLE_MODELS:
            self.models = [
                self.AVAILABLE_MODELS[model_name](config)
            ]

        else:
            raise ValueError(
                f"Unknown statistical model: {model_name}. "
                f"Available models: "
                f"{list(self.AVAILABLE_MODELS.keys()) + ['ensemble']}"
            )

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
            model_name=self.model_name,
            models=[
                m.__class__.__name__
                for m in self.models
            ],
        )

    def predict(
        self,
        horizon: int,
        X_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generates forecasts using historical data only.

        Notes
        -----
        X_df is ignored because these statistical models
        currently do not use exogenous regressors.
        """
        if self._train_df is None:
            raise InferenceError(
                "StatisticalEngine must be fitted before prediction."
            )

        try:
            logger.info(
                "running_statistical_forecast",
                model_name=self.model_name,
                horizon=horizon,
            )

            return self.sf.forecast(
                df=self._train_df,
                h=horizon,
                X_df=X_df,
            )

        except Exception as e:
            logger.error(
                "statistical_forecast_failed",
                model_name=self.model_name,
                error=str(e),
            )

            raise InferenceError(
                f"Statistical forecast failed: {e}"
            ) from e

    def cross_validate(
        self,
        df: pd.DataFrame,
        horizon: int,
        n_windows: int,
    ) -> dict[str, float]:

        logger.info(
            "running_statistical_cv",
            model_name=self.model_name,
            horizon=horizon,
            n_windows=n_windows,
        )

        cv_res = self.sf.cross_validation(
            df=df,
            h=horizon,
            n_windows=n_windows,
            step_size=horizon,
        )

        model_cols = [
            c
            for c in cv_res.columns
            if c not in [
                "unique_id",
                "ds",
                "y",
                "cutoff",
            ]
        ]

        y_true = cv_res["y"].astype(float)

        # Works for both:
        # 1) Single model mode
        # 2) Ensemble mode
        y_pred = (
            cv_res[model_cols]
            .mean(axis=1)
            .astype(float)
        )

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