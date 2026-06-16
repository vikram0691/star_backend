import optuna
import structlog
import pandas as pd
import numpy as np
from mlforecast import MLForecast
from sklearn.preprocessing import FunctionTransformer
from mlforecast.target_transforms import GlobalSklearnTransformer

from lightgbm import LGBMRegressor
from sklearn.metrics import root_mean_squared_error

from star_backend.features import build_lag_transforms

# Use structlog for SOTA structured logging
logger = structlog.get_logger()

_log1p_transformer = FunctionTransformer(
    func=np.log1p,
    inverse_func=np.expm1,
    validate=True,
)

class HyperparameterTuner:
    """
    Implements a constrained Bayesian search for LightGBM parameters.
    Optimized for small-sample (60 points) epidemiological data.
    """
    def __init__(self, df: pd.DataFrame, config):
        self.df = df
        self.config = config

    def objective(self, trial: optuna.Trial) -> float:
        # Tightly constrained search space to prevent overfitting
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 10, 25),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.1),
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 15),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.7, 0.9),
            "verbosity": -1,
            "random_state": 42,
        }

        # Reconstruct the model using the same declarative features as MLEngine
        mlf = MLForecast(
            models=[LGBMRegressor(**params)],
            freq=self.config.freq,
            lags=self.config.lags,
            lag_transforms=build_lag_transforms(self.config.lag_transforms),
            target_transforms=[
                GlobalSklearnTransformer(_log1p_transformer)
            ] # Must match production config
        )

        # Perform Rolling-Window Cross-Validation
        cv_results = mlf.cross_validation(
            self.df,
            n_windows=self.config.tuning.cv_folds,
            h=self.config.horizon,
            step_size=self.config.horizon,
            id_col="unique_id",
            time_col="ds",
            target_col="y",
            static_features=[]
        )

        logger.info(
            "optuna_cv_rows",
            rows=len(cv_results),
        )

        logger.info(
            "optuna_cv_head",
            sample=cv_results.head().to_dict(orient="records"),
        )


        # Calculate RMSE on the log-transformed scale
        # SOTA Note: Optimizing on the log scale is more stable for count data
        rmse = root_mean_squared_error(
            cv_results["y"], 
            cv_results["LGBMRegressor"], 
            # squared=False
        )
        return rmse

    def run(self) -> dict:
        """Executes the Optuna study and returns the best parameters."""
        if not self.config.tuning.enabled:
            logger.info("tuning_disabled_using_default_params")
            return self.config.lgbm_params

        logger.info(
            "starting_hyperparameter_tuning", 
            trials=self.config.tuning.n_trials,
            folds=self.config.tuning.cv_folds
        )

        sampler = optuna.samplers.TPESampler(
            seed=42
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )
        study.optimize(self.objective, n_trials=self.config.tuning.n_trials)

        logger.info(
            "tuning_complete", 
            best_rmse=f"{study.best_value:.4f}",
            best_params=study.best_params
        )
        
        #return study.best_params
        return {
            **self.config.lgbm_params,  # Base params from config
            **study.best_params,        # Overwrite with tuned params
        }