# src/star_backend/models/base.py

from typing import Protocol, runtime_checkable, Optional, Dict, Type
import pandas as pd

@runtime_checkable
class Forecaster(Protocol):
    """
    Structural contract for all forecasting engines.

    Any class implementing this protocol can be used by the pipeline,
    regardless of whether it is statistical, ML-based, or an ensemble.
    """

    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit the model using Nixtla-style data:
        columns must include: ['unique_id', 'ds', 'y'].
        """
        ...

    def predict(
        self,
        horizon: int,
        X_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate forecasts for the given horizon.

        Parameters
        ----------
        horizon : int
            Number of future steps to predict.
        X_df : Optional[pd.DataFrame]
            Future exogenous variables aligned with the forecast horizon.

        Returns
        -------
        pd.DataFrame
            Forecasts with at least ['unique_id', 'ds'] and model columns.
        """
        ...
    
    def cross_validate(
            self, 
            df: pd.DataFrame, 
            horizon: int, 
            n_windows: int
        ) -> dict[str, float]:
            """Perform rolling-window CV and return average RMSE."""
            ...
class ModelRegistry:
    """
    Registry for forecasting engines.

    This decouples the pipeline from concrete model implementations.
    """

    _REGISTRY: Dict[str, Type[Forecaster]] = {}

    @classmethod
    def register(cls, name: str):
        """
        Decorator to register a forecasting engine.
        """
        def wrapper(model_cls: Type[Forecaster]):
            cls._REGISTRY[name] = model_cls
            return model_cls
        return wrapper

    @classmethod
    def get_model(cls, name: str) -> Type[Forecaster]:
        """
        Retrieve a registered forecasting engine by name.
        """
        if name not in cls._REGISTRY:
            raise ValueError(
                f"Model '{name}' is not registered. "
                f"Available models: {list(cls._REGISTRY)}"
            )
        return cls._REGISTRY[name]
