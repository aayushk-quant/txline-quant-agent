# TxLINE Quant Agent

An AI-assisted research prototype that consumes live TxLINE football market data, engineers short-horizon features, generates XGBoost probability-movement signals, and evaluates them through confidence-filtered paper trading.

> This project was developed with extensive generative-AI assistance. It is an experimental hackathon and learning prototype, not production trading software or evidence of a profitable strategy.

## Overview

The system connects to the TxLINE devnet odds and scores feeds, stores incoming updates, normalises markets, builds time-series features, and trains an XGBoost classifier to predict whether the market-implied probability will move up, remain approximately flat, or move down over the next 30 seconds.

High-confidence outputs are passed through simple risk filters and evaluated using synthetic mark-to-market paper trading.

## Architecture

```text
TxLINE odds and scores streams
              ↓
Authenticated SSE collector
              ↓
Raw JSONL storage by FixtureId
              ↓
Market-state normalisation
              ↓
Rolling feature generation
              ↓
30-second movement labels
              ↓
XGBoost classifier
              ↓
Confidence and overlap filters
              ↓
Synthetic paper trades
              ↓
Streamlit dashboard
```

## Features

- Authenticated TxLINE devnet integration
- Live odds and scores SSE connections
- JWT renewal and stream resumption
- Raw JSONL storage grouped by fixture
- Market normalisation by fixture, market type, line and period
- De-margined implied probabilities
- Recovery of missing probabilities from decimal odds
- Rolling momentum, volatility and update-rate features
- Three-class XGBoost movement classifier
- Chronological train/test split with a purge window
- Confidence-filtered paper trading
- Streamlit dashboard

## Prototype Results

The current meaningful experiment uses a chronological split from one actively moving fixture.

### Model evaluation

| Metric | Result |
|---|---:|
| Test observations | 130 |
| Overall accuracy | 44.6% |
| Majority-class baseline | 48.5% |
| Balanced accuracy | 47.3% |
| Macro F1 | 42.7% |

The model did not outperform the majority baseline on overall accuracy. It did, however, produce a smaller subset of higher-confidence signals for the paper-trading demonstration.

### Confidence-filtered paper trading

| Metric | Result |
|---|---:|
| Trades | 21 |
| Wins | 12 |
| Losses | 9 |
| Hit rate | 57.1% |
| Net synthetic P&L | 6.977 |
| Average synthetic P&L per trade | 0.332 |

These results use synthetic mark-to-market assumptions from one match. They do not demonstrate real-world profitability.

## Technology

- TypeScript and Node.js
- TxLINE API and Server-Sent Events
- Solana devnet and Anchor
- Python
- pandas and NumPy
- scikit-learn
- XGBoost
- Streamlit

## Repository Structure

```text
txline-quant-agent/
├── dashboard/
│   └── app.py
├── model/
│   ├── paper_trade.py
│   ├── prepare_dataset.py
│   ├── train_timesplit.py
│   └── train_xgboost.py
├── src/
│   ├── build-features.ts
│   ├── collector.ts
│   ├── normalizer.ts
│   └── txline/
│       ├── common/
│       ├── idl/
│       └── types/
├── package.json
├── requirements.txt
└── tsconfig.json
```

The files under `src/txline/` are adapted from the official TxLINE devnet examples and provide authentication, configuration, IDL and generated program types.

## Setup

### Requirements

- Node.js
- npm
- Python 3.13+
- Solana CLI
- A funded Solana devnet wallet

Install Node dependencies:

```bash
npm install
```

Create the Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the Collector

```bash
TOKEN_MINT_ADDRESS="<TXLINE_TOKEN_MINT>" \
ANCHOR_PROVIDER_URL="https://api.devnet.solana.com" \
ANCHOR_WALLET="$HOME/.config/solana/your-wallet.json" \
npm run collect
```

The collector connects to the TxLINE odds and scores streams and writes raw data to the ignored `data/` directory.

Never commit a wallet JSON file, seed phrase, JWT or API token.

## Process the Data

Build the latest normalised market snapshot:

```bash
npm run normalize
```

Build the historical feature table:

```bash
npm run features
```

Prepare the labelled modelling dataset:

```bash
source .venv/bin/activate
python model/prepare_dataset.py
```

## Train the Models

Fixture-held-out experiment:

```bash
python model/train_xgboost.py
```

Chronological single-fixture experiment:

```bash
python model/train_timesplit.py
```

The chronological experiment uses:

- the first 70% of observations for training
- the final 30% for testing
- a 45-second purge window around the split

## Paper Trading

```bash
python model/paper_trade.py
```

The paper trader:

- uses only high-confidence predictions
- requires a confidence advantage over the opposite direction
- prevents overlapping positions in the same market
- applies a synthetic transaction cost
- writes results to `data/paper_trades.csv`

## Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard displays:

- latest normalised markets
- model predictions
- confidence levels
- executed paper trades
- cumulative synthetic P&L

## Limitations

- The meaningful evaluation is primarily based on one fixture.
- Updates from the same match are not independent observations.
- The model has not been validated across a large set of unseen fixtures.
- P&L is synthetic rather than based on executable orders.
- Liquidity, slippage, rejection risk and settlement are not modelled.
- Score data is collected but is not yet fully incorporated into the model.
- Overall accuracy currently does not beat the majority-class baseline.
- No claim of predictive alpha or profitability should be inferred.

## Next Steps

- Collect data from substantially more fixtures
- Evaluate on completely unseen matches
- Incorporate score, clock, card and match-state features
- Add probability calibration
- Compare against simple momentum and persistence baselines
- Add realistic execution costs
- Run walk-forward evaluation
- Add continuous live paper trading

## Disclaimer

This repository is for research, education and demonstration only. It is not financial or gambling advice.
