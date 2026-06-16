# src/star_backend/reporting/climate_response_curves.py

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import (
    PartialDependenceDisplay,
)

RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def load_model_and_features():

    print(
        "Loading champion model..."
    )

    bundle = joblib.load(
        "models/champion_model.joblib"
    )

    engine = bundle["engine"]

    model = next(
        iter(engine.mlf.models_.values())
    )

    print(
        "Using model:",
        type(model).__name__,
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

    print(
        "Reconstructing training design matrix..."
    )

    processed = engine.mlf.preprocess(
        df,
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        static_features=[],
    )

    feature_cols = (
        engine.mlf.ts.features_order_
    )

    X = processed[
        feature_cols
    ].copy()

    print(
        f"Design matrix shape: {X.shape}"
    )

    return model, X


def generate_single_curve(
    model,
    X,
    feature_name,
):

    print(
        f"Generating PDP: {feature_name}"
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        [feature_name],
        ax=ax,
    )

    ax.set_title(
        feature_name.replace(
            "_",
            " "
        )
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / f"response_{feature_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def generate_climate_response_curves():

    model, X = load_model_and_features()

    response_features = [

        # climate

        "rain_fall",
        "minimum_humidity",
        "maximum_humidity",
        "atm_max_temp",
        "soil_max_temp",
        "wind_speed_kmph",

        # seasonality

        "sin_month",

        # temporal memory

        "lag1",
        "lag12",

        "rolling_mean_lag12_window_size3",
    ]

    available = [
        f
        for f in response_features
        if f in X.columns
    ]

    print(
        "\nGenerating response curves..."
    )

    for feature in available:

        generate_single_curve(
            model=model,
            X=X,
            feature_name=feature,
        )

    print(
        "\nGenerated:"
    )

    for feature in available:

        print(
            f"results/response_{feature}.png"
        )


if __name__ == "__main__":

    print(
        "Running climate response analysis..."
    )

    generate_climate_response_curves()

    print(
        "\nClimate response analysis complete."
    )