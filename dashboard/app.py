from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRADES_PATH = PROJECT_ROOT / "data" / "paper_trades.csv"
MARKETS_PATH = PROJECT_ROOT / "data" / "latest-markets.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "timesplit_predictions.csv"


st.set_page_config(
    page_title="TxLINE Quant Agent",
    page_icon="📈",
    layout="wide",
)

st.title("TxLINE Quant Agent")
st.caption(
    "Live football market ingestion, XGBoost probability-movement signals, "
    "risk filtering and synthetic paper trading."
)


@st.cache_data(ttl=5)
def load_trades() -> pd.DataFrame:
    if not TRADES_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(TRADES_PATH)


@st.cache_data(ttl=5)
def load_markets() -> pd.DataFrame:
    if not MARKETS_PATH.exists():
        return pd.DataFrame()

    raw = pd.read_json(MARKETS_PATH)

    rows: list[dict[str, object]] = []

    for _, market in raw.iterrows():
        outcomes = market.get("outcomes", [])

        row: dict[str, object] = {
            "fixtureId": market.get("fixtureId"),
            "marketType": market.get("marketType"),
            "line": market.get("marketParameters"),
            "period": market.get("marketPeriod") or "full_match",
            "inRunning": market.get("inRunning"),
            "timestamp": market.get("timestamp"),
        }

        if isinstance(outcomes, list):
            for index, outcome in enumerate(outcomes):
                if isinstance(outcome, dict):
                    row[f"outcome{index + 1}"] = outcome.get("name")
                    row[f"probability{index + 1}"] = outcome.get("probability")
                    row[f"odds{index + 1}"] = outcome.get("decimalOdds")

        rows.append(row)

    return pd.DataFrame(rows)


@st.cache_data(ttl=5)
def load_predictions() -> pd.DataFrame:
    if not PREDICTIONS_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(PREDICTIONS_PATH)


trades = load_trades()
markets = load_markets()
predictions = load_predictions()

tab_live, tab_model, tab_trades = st.tabs(
    ["Live markets", "Model", "Paper trading"]
)

with tab_live:
    st.subheader("Latest normalized markets")

    if markets.empty:
        st.warning("No latest market snapshot found. Run the collector and normalizer.")
    else:
        running_count = int(markets["inRunning"].fillna(False).sum())

        col1, col2, col3 = st.columns(3)
        col1.metric("Fixtures", markets["fixtureId"].nunique())
        col2.metric("Markets", len(markets))
        col3.metric("In-running markets", running_count)

        display_columns = [
            column
            for column in [
                "fixtureId",
                "marketType",
                "line",
                "period",
                "inRunning",
                "outcome1",
                "probability1",
                "odds1",
                "outcome2",
                "probability2",
                "odds2",
            ]
            if column in markets.columns
        ]

        st.dataframe(
            markets[display_columns],
            use_container_width=True,
            hide_index=True,
        )

with tab_model:
    st.subheader("Chronological test predictions")

    if predictions.empty:
        st.warning("No model predictions found.")
    else:
        actual = predictions["targetDirection30s"]
        predicted = predictions["predictedDirection30s"]

        accuracy = float((actual == predicted).mean())

        movement_rows = predictions[
            predictions["targetDirection30s"] != 0
        ]

        directional_accuracy = (
            float(
                (
                    movement_rows["targetDirection30s"]
                    == movement_rows["predictedDirection30s"]
                ).mean()
            )
            if not movement_rows.empty
            else 0.0
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Test observations", len(predictions))
        col2.metric("Overall accuracy", f"{accuracy:.1%}")
        col3.metric(
            "Moving-market accuracy",
            f"{directional_accuracy:.1%}",
        )

        confidence_frame = predictions.copy()
        confidence_frame["modelConfidence"] = confidence_frame[
            ["probabilityDown", "probabilityFlat", "probabilityUp"]
        ].max(axis=1)

        st.dataframe(
            confidence_frame[
                [
                    "fixtureId",
                    "timestamp",
                    "line",
                    "probabilityA",
                    "targetDirection30s",
                    "predictedDirection30s",
                    "modelConfidence",
                ]
            ].sort_values("timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

with tab_trades:
    st.subheader("Confidence-filtered paper trading")

    if trades.empty:
        st.warning("No paper trades found.")
    else:
        total_pnl = float(trades["netPnl"].sum())
        hit_rate = float(trades["win"].mean())
        average_pnl = float(trades["netPnl"].mean())

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Trades", len(trades))
        col2.metric("Hit rate", f"{hit_rate:.1%}")
        col3.metric("Net synthetic P&L", f"{total_pnl:.3f}")
        col4.metric("Average P&L/trade", f"{average_pnl:.3f}")

        chart_data = trades[
            ["timestamp", "cumulativePnl"]
        ].copy()

        chart_data["timestamp"] = pd.to_datetime(
            chart_data["timestamp"],
            unit="ms",
        )

        chart_data = chart_data.set_index("timestamp")

        st.subheader("Cumulative synthetic P&L")
        st.line_chart(chart_data)

        st.subheader("Executed trades")

        st.dataframe(
            trades[
                [
                    "timestamp",
                    "marketKey",
                    "side",
                    "probabilityDown",
                    "probabilityUp",
                    "targetChange30s",
                    "netPnl",
                    "cumulativePnl",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

st.divider()
st.caption(
    "Research prototype only. Results use one chronological match split and "
    "synthetic mark-to-market P&L. They do not establish real-world profitability."
)
