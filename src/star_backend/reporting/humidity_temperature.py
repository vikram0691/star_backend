# src/star_backend/reporting/humidity_temperature_surface.py

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.inspection import partial_dependence


RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def load_model_and_features():

    bundle = joblib.load(
        "models/champion_model.joblib"
    )

    engine = bundle["engine"]

    model = next(
        iter(engine.mlf.models_.values())
    )

    df = pd.read_csv(
        "results/gold_dataset.csv"
    )

    df = df.rename(
        columns={
            "time_stamp": "ds",
            "case_count": "y",
        }
    )

    df["ds"] = pd.to_datetime(
        df["ds"]
    )

    df["unique_id"] = "bilaspur_HP"

    processed = engine.mlf.preprocess(
        df,
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        static_features=[],
    )

    X = processed[
        engine.mlf.ts.features_order_
    ].copy()

    return model, X


def generate_surface():

    model, X = load_model_and_features()

    humidity_feature = "maximum_humidity"
    temperature_feature = "atm_max_temp"

    humidity_idx = (
        X.columns.get_loc(
            humidity_feature
        )
    )

    temperature_idx = (
        X.columns.get_loc(
            temperature_feature
        )
    )

    print(
        "Computing 2D partial dependence..."
    )

    pd_result = partial_dependence(
        model,
        X,
        features=[
            (
                humidity_idx,
                temperature_idx,
            )
        ],
        grid_resolution=30,
    )

    Z = pd_result["average"][0]

    humidity_grid = (
        pd_result["grid_values"][0]
    )

    temperature_grid = (
        pd_result["grid_values"][1]
    )

    H, T = np.meshgrid(
        humidity_grid,
        temperature_grid,
    )

    # ----------------------------------
    # Heatmap
    # ----------------------------------

    plt.figure(
        figsize=(8, 6)
    )

    contour = plt.contourf(
        H,
        T,
        Z.T,
        levels=20,
    )

    plt.colorbar(
        contour,
        label="Predicted Cases"
    )

    plt.xlabel(
        "Maximum Humidity (%)"
    )

    plt.ylabel(
        "Maximum Air Temperature (°C)"
    )

    plt.title(
        "Humidity–Temperature Interaction Surface"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "figure_humidity_temperature_surface.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Saved:",
        RESULTS_DIR
        / "figure_humidity_temperature_surface.png"
    )


if __name__ == "__main__":

    generate_surface()