# src/star_backend/reporting/shap_analysis.py

from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def load_model_and_features():

    print("Loading champion model...")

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

    print(
        "Loading gold dataset..."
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
        "Rebuilding MLForecast design matrix..."
    )

    processed = engine.mlf.preprocess(
        df,
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        static_features=[],
    )

    print(processed.columns.tolist())
    print(processed.shape)

    feature_cols = (
        engine.mlf.ts.features_order_
    )

    print(
        f"Training features ({len(feature_cols)}):"
    )

    for f in feature_cols:
        print("  ", f)

    X = processed[
        feature_cols
    ].copy()

    print(
        f"\nFeature matrix shape: {X.shape}"
    )

    return model, X


def generate_shap_summary():

    model, X = load_model_and_features()

    print(
        "\nComputing SHAP values..."
    )

    explainer = shap.TreeExplainer(
        model
    )

    shap_values = explainer.shap_values(
        X
    )

    # --------------------------------------------------
    # Figure 7
    # SHAP beeswarm
    # --------------------------------------------------

    print(
        "Generating SHAP summary plot..."
    )

    plt.figure(
        figsize=(10, 6)
    )

    shap.summary_plot(
        shap_values,
        X,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "figure_7_shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------
    # Figure 8
    # SHAP feature importance
    # --------------------------------------------------

    print(
        "Generating SHAP importance plot..."
    )

    plt.figure(
        figsize=(10, 6)
    )

    shap.summary_plot(
        shap_values,
        X,
        plot_type="bar",
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "figure_8_shap_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------
    # Table
    # --------------------------------------------------

    importance_df = pd.DataFrame(
        {
            "feature": X.columns,
            "mean_abs_shap":
                abs(shap_values).mean(
                    axis=0
                ),
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    importance_df.to_csv(
        RESULTS_DIR
        / "table_shap_importance.csv",
        index=False,
    )

    print(
        "\nTop features:"
    )

    print(
        importance_df.head(10)
    )

    print(
        "\nSaved:"
    )

    print(
        "results/figure_7_shap_summary.png"
    )

    print(
        "results/figure_8_shap_importance.png"
    )

    print(
        "results/table_shap_importance.csv"
    )


if __name__ == "__main__":

    print(
        "Running SHAP analysis..."
    )

    generate_shap_summary()

    print(
        "\nSHAP analysis complete."
    )