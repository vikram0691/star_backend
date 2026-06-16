import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")


def generate_temporal_figure():

    with open(
        RESULTS_DIR / "temporal_experiment.json"
    ) as f:

        data = json.load(f)

    rows = []

    for experiment, result in data.items():

        rows.append(
            {
                "experiment": experiment,
                "rmse": result["champion_rmse"],
            }
        )

    df = pd.DataFrame(rows)

    # --------------------------------------------------
    # Preferred scientific ordering
    # --------------------------------------------------

    preferred_order = [
        "lag1_only",
        "lag12_only",
        "lag1_lag12",
        "lag1_lag12_rollmean",
    ]

    existing_order = [
        x
        for x in preferred_order
        if x in df["experiment"].values
    ]

    remaining = [
        x
        for x in df["experiment"]
        if x not in existing_order
    ]

    final_order = (
        existing_order
        + remaining
    )

    df["experiment"] = pd.Categorical(
        df["experiment"],
        categories=final_order,
        ordered=True,
    )

    df = df.sort_values(
        "experiment"
    )

    # --------------------------------------------------
    # Improvement calculations
    # --------------------------------------------------

    baseline_rmse = (
        df["rmse"].max()
    )

    best_rmse = (
        df["rmse"].min()
    )

    improvement = (
        baseline_rmse
        - best_rmse
    )

    # --------------------------------------------------
    # Plot
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        df["experiment"],
        df["rmse"],
    )

    # highlight best model

    best_idx = (
        df["rmse"].idxmin()
    )

    bars[
        df.index.get_loc(best_idx)
    ].set_hatch("//")

    # annotate RMSE

    for bar, rmse in zip(
        bars,
        df["rmse"],
    ):

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            rmse + 0.1,
            f"{rmse:.2f}",
            ha="center",
            fontsize=9,
        )

    ax.set_ylabel(
        "RMSE"
    )

    ax.set_xlabel(
        "Temporal Feature Configuration"
    )

    ax.set_title(
        "Impact of Temporal Memory Features on Forecast Accuracy"
    )

    ax.tick_params(
        axis="x",
        rotation=30,
    )

    # improvement annotation

    ax.text(
        0.02,
        0.95,
        (
            f"Best RMSE = {best_rmse:.2f}\n"
            f"Improvement = {improvement:.2f}"
        ),
        transform=ax.transAxes,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round",
            alpha=0.15,
        ),
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR
        / "figure_6_temporal_ablation.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Saved:",
        RESULTS_DIR
        / "figure_6_temporal_ablation.png"
    )


if __name__ == "__main__":

    generate_temporal_figure()