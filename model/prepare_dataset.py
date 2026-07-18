from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "features.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "model_dataset.csv"

# Predict market probability approximately 30 seconds into the future.
HORIZON_MS = 30_000
MAX_HORIZON_MS = 45_000


def add_market_features(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("timestamp").copy()

    # One-update movement.
    group["probabilityChange1"] = group["probabilityA"].diff()
    group["oddsChange1"] = group["decimalOddsA"].diff()

    # Momentum across multiple quote updates.
    for lag in (2, 3, 5, 10):
        group[f"probabilityMomentum{lag}"] = (
            group["probabilityA"] - group["probabilityA"].shift(lag)
        )

        group[f"oddsMomentum{lag}"] = (
            group["decimalOddsA"] - group["decimalOddsA"].shift(lag)
        )

    # Rolling volatility, mean movement and update frequency.
    for window in (3, 5, 10):
        group[f"probabilityVolatility{window}"] = (
            group["probabilityChange1"]
            .rolling(window=window, min_periods=2)
            .std()
        )

        group[f"meanProbabilityChange{window}"] = (
            group["probabilityChange1"]
            .rolling(window=window, min_periods=2)
            .mean()
        )

        elapsed_seconds = (
            group["timestamp"] - group["timestamp"].shift(window)
        ) / 1000

        group[f"updateRate{window}"] = np.where(
            elapsed_seconds > 0,
            window / elapsed_seconds,
            np.nan,
        )

    group["distanceFromEven"] = (group["probabilityA"] - 0.5).abs()

    group["secondsSinceMarketStart"] = (
        group["timestamp"] - group["timestamp"].iloc[0]
    ) / 1000

    timestamps = group["timestamp"].to_numpy(dtype=np.int64)
    probabilities = group["probabilityA"].to_numpy(dtype=float)

    # Locate the first quote at least 30 seconds after each current quote.
    future_indices = np.searchsorted(
        timestamps,
        timestamps + HORIZON_MS,
        side="left",
    )

    future_probabilities = np.full(len(group), np.nan)
    actual_horizons = np.full(len(group), np.nan)

    valid_positions = np.flatnonzero(future_indices < len(group))

    if len(valid_positions) > 0:
        matched_indices = future_indices[valid_positions]

        matched_horizons = (
            timestamps[matched_indices] - timestamps[valid_positions]
        )

        acceptable = matched_horizons <= MAX_HORIZON_MS

        accepted_positions = valid_positions[acceptable]
        accepted_indices = matched_indices[acceptable]

        future_probabilities[accepted_positions] = probabilities[
            accepted_indices
        ]

        actual_horizons[accepted_positions] = (
            timestamps[accepted_indices] - timestamps[accepted_positions]
        ) / 1000

    group["futureProbabilityA30s"] = future_probabilities
    group["actualHorizonSeconds"] = actual_horizons

    group["targetChange30s"] = (
        group["futureProbabilityA30s"] - group["probabilityA"]
    )

    return group


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"{INPUT_PATH} does not exist. Run `npm run features` first."
        )

    frame = pd.read_csv(INPUT_PATH)

    numeric_columns = [
        "fixtureId",
        "timestamp",
        "line",
        "probabilityA",
        "probabilityB",
        "decimalOddsA",
        "decimalOddsB",
        "secondsSincePreviousUpdate",
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # MVP scope: full-match, two-outcome over/under markets.
    frame = frame[
        (frame["marketType"] == "OVERUNDER_PARTICIPANT_GOALS")
        & (frame["period"] == "full_match")
        & frame["probabilityA"].notna()
        & frame["decimalOddsA"].notna()
        & frame["decimalOddsB"].notna()
    ].copy()

    frame = frame.drop_duplicates(
        subset=[
            "marketKey",
            "timestamp",
            "probabilityA",
            "decimalOddsA",
            "decimalOddsB",
        ]
    )

    frame = frame.sort_values(["marketKey", "timestamp"])

    processed_markets = [
        add_market_features(group)
        for _, group in frame.groupby("marketKey", sort=False)
    ]

    if not processed_markets:
        raise RuntimeError("No eligible market rows were found.")

    dataset = pd.concat(processed_markets, ignore_index=True)

    # Rows near the end of each market have no future quote and cannot be labelled.
    dataset = dataset[dataset["targetChange30s"].notna()].copy()

    # Up/down requires a movement of at least 0.5 percentage points.
    dataset["targetDirection30s"] = np.select(
        [
            dataset["targetChange30s"] >= 0.005,
            dataset["targetChange30s"] <= -0.005,
        ],
        [1, -1],
        default=0,
    )

    dataset = dataset.sort_values("timestamp")
    dataset.to_csv(OUTPUT_PATH, index=False)

    print(f"Eligible input rows: {len(frame):,}")
    print(f"Model-ready rows: {len(dataset):,}")
    print(f"Fixtures: {dataset['fixtureId'].nunique()}")
    print(f"Markets: {dataset['marketKey'].nunique()}")
    print()
    print("Target counts:")
    print(dataset["targetDirection30s"].value_counts().sort_index())
    print()
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
