from pathlib import Path
import json
import pandas as pd

RESULTS_DIR = Path("results")


def ensure_results_dir() -> Path:
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    return RESULTS_DIR


def save_json(
    obj: dict,
    filename: str,
) -> None:

    ensure_results_dir()

    with open(
        RESULTS_DIR / filename,
        "w",
    ) as f:

        json.dump(
            obj,
            f,
            indent=2,
            default=str,
        )

def load_json(
    filename: str,
) -> dict:

    with open(
        RESULTS_DIR / filename,
        "r",
    ) as f:

        return json.load(f)

def save_dataframe(
    df: pd.DataFrame,
    filename: str,
) -> None:

    ensure_results_dir()

    df.to_csv(
        RESULTS_DIR / filename,
        index=False,
    )