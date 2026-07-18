from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "timesplit_predictions.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "paper_trades.csv"

CONFIDENCE_THRESHOLD = 0.60
CONFIDENCE_MARGIN = 0.15
HOLDING_PERIOD_MS = 30_000

# Synthetic binary-contract assumptions.
POSITION_SIZE = 100.0
COST_PER_CONTRACT = 0.001


def determine_signal(row: pd.Series) -> int:
    probability_up = float(row["probabilityUp"])
    probability_down = float(row["probabilityDown"])

    if (
        probability_up >= CONFIDENCE_THRESHOLD
        and probability_up - probability_down >= CONFIDENCE_MARGIN
    ):
        return 1

    if (
        probability_down >= CONFIDENCE_THRESHOLD
        and probability_down - probability_up >= CONFIDENCE_MARGIN
    ):
        return -1

    return 0


def main() -> None:
    frame = pd.read_csv(INPUT_PATH).sort_values("timestamp").copy()

    frame["signal"] = frame.apply(determine_signal, axis=1)

    last_trade_timestamp: dict[str, int] = {}
    selected_rows: list[pd.Series] = []

    for _, row in frame.iterrows():
        if row["signal"] == 0:
            continue

        market_key = str(row["marketKey"])
        timestamp = int(row["timestamp"])
        previous_timestamp = last_trade_timestamp.get(market_key)

        # Prevent overlapping 30-second positions in the same market.
        if (
            previous_timestamp is not None
            and timestamp - previous_timestamp < HOLDING_PERIOD_MS
        ):
            continue

        last_trade_timestamp[market_key] = timestamp
        selected_rows.append(row)

    if not selected_rows:
        print("No trades passed the confidence filters.")
        return

    trades = pd.DataFrame(selected_rows).copy()

    trades["side"] = np.where(
        trades["signal"] == 1,
        "LONG_OVER",
        "LONG_UNDER",
    )

    # Over gains when probabilityA rises.
    # Under gains when probabilityA falls.
    trades["grossMove"] = (
        trades["signal"] * trades["targetChange30s"]
    )

    trades["grossPnl"] = trades["grossMove"] * POSITION_SIZE
    trades["cost"] = POSITION_SIZE * COST_PER_CONTRACT
    trades["netPnl"] = trades["grossPnl"] - trades["cost"]
    trades["win"] = trades["netPnl"] > 0
    trades["cumulativePnl"] = trades["netPnl"].cumsum()

    trades.to_csv(OUTPUT_PATH, index=False)

    wins = int(trades["win"].sum())
    losses = len(trades) - wins

    print("Paper-trading results")
    print("---------------------")
    print(f"Rows evaluated:       {len(frame)}")
    print(f"Trades executed:      {len(trades)}")
    print(f"Wins:                 {wins}")
    print(f"Losses:               {losses}")
    print(f"Hit rate:             {trades['win'].mean():.3f}")
    print(f"Gross synthetic P&L:  {trades['grossPnl'].sum():.3f}")
    print(f"Costs:                {trades['cost'].sum():.3f}")
    print(f"Net synthetic P&L:    {trades['netPnl'].sum():.3f}")
    print(f"Average P&L/trade:    {trades['netPnl'].mean():.3f}")
    print(f"Maximum gain:         {trades['netPnl'].max():.3f}")
    print(f"Maximum loss:         {trades['netPnl'].min():.3f}")
    print()
    print("Trades by side:")
    print(trades.groupby("side")["netPnl"].agg(["count", "mean", "sum"]))
    print()
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
