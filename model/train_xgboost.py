from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "model_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "xgboost_direction.json"
METADATA_PATH = PROJECT_ROOT / "model" / "xgboost_metadata.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "test_predictions.csv"
PIPELINE_PATH = PROJECT_ROOT / "model" / "xgboost_bundle.joblib"


FEATURES = [
    "line",
    "inRunning",
    "probabilityA",
    "probabilityB",
    "decimalOddsA",
    "decimalOddsB",
    "secondsSincePreviousUpdate",
    "probabilityChange1",
    "oddsChange1",
    "probabilityMomentum2",
    "probabilityMomentum3",
    "probabilityMomentum5",
    "probabilityMomentum10",
    "oddsMomentum2",
    "oddsMomentum3",
    "oddsMomentum5",
    "oddsMomentum10",
    "probabilityVolatility3",
    "probabilityVolatility5",
    "probabilityVolatility10",
    "meanProbabilityChange3",
    "meanProbabilityChange5",
    "meanProbabilityChange10",
    "updateRate3",
    "updateRate5",
    "updateRate10",
    "distanceFromEven",
    "secondsSinceMarketStart",
]

# XGBoost expects classes numbered from zero.
CLASS_TO_INDEX = {-1: 0, 0: 1, 1: 2}
INDEX_TO_CLASS = {0: -1, 1: 0, 2: 1}
CLASS_NAMES = ["down", "flat", "up"]


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{DATASET_PATH} not found. Run prepare_dataset.py first."
        )

    frame = pd.read_csv(DATASET_PATH)
    frame = frame.sort_values("timestamp").copy()

    for feature in FEATURES:
        if feature not in frame.columns:
            raise KeyError(f"Missing feature column: {feature}")

    fixture_order = (
        frame.groupby("fixtureId")["timestamp"]
        .min()
        .sort_values()
        .index
        .tolist()
    )

    if len(fixture_order) < 2:
        raise RuntimeError("At least two fixtures are required.")

    test_fixture = fixture_order[-1]
    train_fixtures = fixture_order[:-1]

    train = frame[frame["fixtureId"].isin(train_fixtures)].copy()
    test = frame[frame["fixtureId"] == test_fixture].copy()

    if train.empty or test.empty:
        raise RuntimeError("Train or test split is empty.")

    X_train = train[FEATURES].replace([np.inf, -np.inf], np.nan)
    X_test = test[FEATURES].replace([np.inf, -np.inf], np.nan)

    y_train = train["targetDirection30s"].map(CLASS_TO_INDEX).astype(int)
    y_test = test["targetDirection30s"].map(CLASS_TO_INDEX).astype(int)

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    probabilities = model.predict_proba(X_test)
    predicted_indices = probabilities.argmax(axis=1)

    predicted_classes = pd.Series(predicted_indices).map(INDEX_TO_CLASS)
    actual_classes = y_test.map(INDEX_TO_CLASS)

    majority_index = int(y_train.value_counts().idxmax())
    majority_predictions = np.full(len(y_test), majority_index)

    print("Fixture split")
    print("-------------")
    print(f"Training fixtures: {train_fixtures}")
    print(f"Test fixture:      {test_fixture}")
    print(f"Training rows:     {len(train):,}")
    print(f"Test rows:         {len(test):,}")
    print()

    print("Baselines")
    print("---------")
    print(
        "Majority accuracy: "
        f"{accuracy_score(y_test, majority_predictions):.3f}"
    )
    print()

    print("XGBoost metrics")
    print("----------------")
    print(f"Accuracy:          {accuracy_score(y_test, predicted_indices):.3f}")
    print(
        "Balanced accuracy: "
        f"{balanced_accuracy_score(y_test, predicted_indices):.3f}"
    )
    print(
        "Macro F1:          "
        f"{f1_score(y_test, predicted_indices, average='macro'):.3f}"
    )
    print()

    print("Classification report")
    print("---------------------")
    print(
        classification_report(
            y_test,
            predicted_indices,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    confusion = confusion_matrix(
        y_test,
        predicted_indices,
        labels=[0, 1, 2],
    )

    print("Confusion matrix")
    print("----------------")
    print(
        pd.DataFrame(
            confusion,
            index=["actual_down", "actual_flat", "actual_up"],
            columns=["pred_down", "pred_flat", "pred_up"],
        )
    )
    print()

    importance = (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .head(10)
    )

    print("Top feature importances")
    print("-----------------------")
    print(importance.to_string(index=False))
    print()

    predictions = test[
        [
            "fixtureId",
            "timestamp",
            "marketKey",
            "line",
            "probabilityA",
            "targetChange30s",
            "targetDirection30s",
        ]
    ].copy()

    predictions["predictedDirection30s"] = predicted_classes.to_numpy()
    predictions["probabilityDown"] = probabilities[:, 0]
    predictions["probabilityFlat"] = probabilities[:, 1]
    predictions["probabilityUp"] = probabilities[:, 2]

    predictions.to_csv(PREDICTIONS_PATH, index=False)

    model.save_model(MODEL_PATH)

    metadata = {
        "features": FEATURES,
        "class_to_index": CLASS_TO_INDEX,
        "index_to_class": INDEX_TO_CLASS,
        "training_fixtures": [int(value) for value in train_fixtures],
        "test_fixture": int(test_fixture),
        "training_rows": len(train),
        "test_rows": len(test),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "class_to_index": CLASS_TO_INDEX,
            "index_to_class": INDEX_TO_CLASS,
        },
        PIPELINE_PATH,
    )

    print(f"Saved model:       {MODEL_PATH}")
    print(f"Saved metadata:    {METADATA_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
