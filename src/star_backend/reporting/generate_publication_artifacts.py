from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")


# ==========================================================
# Utilities
# ==========================================================

def load_json(filename: str):

    with open(
        RESULTS_DIR / filename,
        "r",
    ) as f:

        return json.load(f)


# ==========================================================
# Table 1
# ==========================================================

def generate_table_1():

    data = load_json(
        "model_evaluation.json"
    )

    table = (
        pd.DataFrame(
            data["scores"]
        )
        .T
        .reset_index()
        .rename(
            columns={
                "index": "Model",
                "rmse": "RMSE",
                "mae": "MAE",
                "r2": "R2",
            }
        )
        .sort_values("RMSE")
    )

    table.to_csv(
        RESULTS_DIR /
        "table_1_model_comparison.csv",
        index=False,
    )


# ==========================================================
# Table 2
# ==========================================================

def generate_table_2():

    data = load_json(
        "ablation_results.json"
    )

    rows = []

    for name, result in data.items():

        rows.append(
            {
                "Feature_Set": name,
                "Champion":
                    result["champion"],
                "RMSE":
                    result["champion_rmse"],
            }
        )

    table = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    table.to_csv(
        RESULTS_DIR /
        "table_2_feature_ablation.csv",
        index=False,
    )


# ==========================================================
# Table 3
# ==========================================================

def generate_table_3():

    data = load_json(
        "weather_ablation.json"
    )

    rows = []

    for name, result in data.items():

        rows.append(
            {
                "Weather_Group": name,
                "Champion":
                    result["champion"],
                "RMSE":
                    result["champion_rmse"],
            }
        )

    table = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    table.to_csv(
        RESULTS_DIR /
        "table_3_weather_ablation.csv",
        index=False,
    )


# ==========================================================
# Table 4
# ==========================================================

def generate_table_4():

    data = load_json(
        "temporal_experiment.json"
    )

    rows = []

    for name, result in data.items():

        rows.append(
            {
                "Configuration": name,
                "Champion":
                    result["champion"],
                "RMSE":
                    result["champion_rmse"],
            }
        )

    table = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    table.to_csv(
        RESULTS_DIR /
        "table_4_temporal_features.csv",
        index=False,
    )


# ==========================================================
# Figure 1
# ==========================================================

def generate_figure_1():

    df = pd.read_csv(
        RESULTS_DIR /
        "gold_dataset.csv"
    )

    df["time_stamp"] = pd.to_datetime(
        df["time_stamp"]
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        df["time_stamp"],
        df["case_count"],
        marker="o",
    )

    plt.title(
        "Monthly Scrub Typhus Cases"
    )

    plt.xlabel("Time")

    plt.ylabel("Cases")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "figure_1_cases_timeseries.png",
        dpi=300,
    )

    plt.close()


# ==========================================================
# Figure 2
# ==========================================================

def generate_figure_2():

    df = pd.read_csv(
        RESULTS_DIR / "gold_dataset.csv"
    )

    df["time_stamp"] = pd.to_datetime(
        df["time_stamp"]
    )

    df["month"] = (
        df["time_stamp"]
        .dt.month
    )

    seasonal = (
        df.groupby("month", as_index=False)
        ["case_count"]
        .mean()
        .sort_values("month")
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        seasonal["month"],
        seasonal["case_count"],
        marker="o",
    )

    plt.xticks(
        range(1, 13),
        [
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec"
        ]
    )

    plt.xlabel("Month")
    plt.ylabel("Average Cases")

    plt.title(
        "Seasonal Pattern of Scrub Typhus Cases"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "figure_2_seasonality.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ==========================================================
# Figure 3
# ==========================================================

def generate_figure_3():

    data = load_json(
        "model_evaluation.json"
    )

    rows = []

    for model, metrics in (
        data["scores"].items()
    ):

        rows.append(
            {
                "Model": model,
                "RMSE": metrics["rmse"],
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    plt.figure(figsize=(8, 5))

    plt.barh(
        df["Model"],
        df["RMSE"],
    )

    plt.xlabel("RMSE")

    plt.title(
        "Forecasting Model Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "figure_3_model_comparison.png",
        dpi=300,
    )

    plt.close()


# ==========================================================
# Figure 4
# ==========================================================

def generate_figure_4():

    data = load_json(
        "ablation_results.json"
    )

    rows = []

    for name, result in data.items():

        rows.append(
            {
                "Feature_Set": name,
                "RMSE":
                    result["champion_rmse"],
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    plt.figure(figsize=(8, 5))

    plt.barh(
        df["Feature_Set"],
        df["RMSE"],
    )

    plt.xlabel("RMSE")

    plt.title(
        "Feature Ablation Study"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "figure_4_ablation.png",
        dpi=300,
    )

    plt.close()


# ==========================================================
# Figure 5
# ==========================================================

def generate_figure_5():

    data = load_json(
        "weather_ablation.json"
    )

    rows = []

    for name, result in data.items():

        rows.append(
            {
                "Weather_Group": name,
                "RMSE":
                    result["champion_rmse"],
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    plt.figure(figsize=(8, 5))

    plt.barh(
        df["Weather_Group"],
        df["RMSE"],
    )

    plt.xlabel("RMSE")

    plt.title(
        "Weather Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "figure_5_weather_groups.png",
        dpi=300,
    )

    plt.close()


# ==========================================================
# Figure 6
# ==========================================================

def generate_figure_6():

    data = load_json(
        "temporal_experiment.json"
    )

    rows = []

    for name, result in data.items():

        rows.append(
            {
                "Configuration": name,
                "RMSE":
                    result["champion_rmse"],
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values("RMSE")
    )

    plt.figure(figsize=(8, 5))

    plt.barh(
        df["Configuration"],
        df["RMSE"],
    )

    plt.xlabel("RMSE")

    plt.title(
        "Temporal Feature Engineering"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        "figure_6_temporal_ablation.png",
        dpi=300,
    )

    plt.close()


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    generate_table_1()
    generate_table_2()
    generate_table_3()
    generate_table_4()

    generate_figure_1()
    generate_figure_2()
    generate_figure_3()
    generate_figure_4()
    generate_figure_5()
    generate_figure_6()

    print(
        "Publication artifacts generated successfully."
    )