from __future__ import annotations

from pathlib import Path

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

from train_xgboost import FEATURES, CLASS_TO_INDEX, INDEX_TO_CLASS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "model_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "xgboost_timesplit.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "timesplit_predictions.csv"

FIXTURE_ID = 18143850
TRAIN_FRACTION = 0.70
PURGE_MS = 45_000


def main() -> None:
    frame = pd.read_csv(DATASET_PATH)

    frame = (
        frame[frame["fixtureId"] == FIXTURE_ID]
        .sort_values("timestamp")
        .copy()
    )

    split_index = int(len(frame) * TRAIN_FRACTION)
    split_timestamp = int(frame.iloc[split_index]["timestamp"])

    # Remove observations near the boundary so a training row's
    # 30-second target cannot overlap the test period.
    train = frame[
        frame["timestamp"] < split_timestamp - PURGE_MS
    ].copy()

    test = frame[
        frame["timestamp"] > split_timestamp + PURGE_MS
    ].copy()

    X_train = train[FEATURES].replace([np.inf, -np.inf], np.nan)
    X_test = test[FEATURES].replace([np.inf, -np.inf], np.nan)

    y_train = (
        train["targetDirection30s"]
        .map(CLASS_TO_INDEX)
        .astype(int)
    )

    y_test = (
        test["targetDirection30s"]
        .map(CLASS_TO_INDEX)
        .astype(int)
    )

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
    predictions = probabilities.argmax(axis=1)

    majority_class = int(y_train.value_counts().idxmax())
    majority_predictions = np.full(len(y_test), majority_class)

    print("Chronological split")
    print("-------------------")
    print(f"Fixture:         {FIXTURE_ID}")
    print(f"Split timestamp: {split_timestamp}")
    print(f"Training rows:   {len(train)}")
    print(f"Test rows:       {len(test)}")
    print()

    print("Training class counts")
    print("---------------------")
    print(train["targetDirection30s"].value_counts().sort_index())
    print()

    print("Test class counts")
    print("-----------------")
    print(test["targetDirection30s"].value_counts().sort_index())
    print()

    print("Baseline")
    print("--------")
    print(
        f"Majority accuracy: "
        f"{accuracy_score(y_test, majority_predictions):.3f}"
    )
    print()

    print("XGBoost")
    print("-------")
    print(f"Accuracy:          {accuracy_score(y_test, predictions):.3f}")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y_test, predictions):.3f}"
    )
    print(
        f"Macro F1:          "
        f"{f1_score(y_test, predictions, average='macro'):.3f}"
    )
    print()

    print("Classification report")
    print("---------------------")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=["down", "flat", "up"],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2],
    )

    print("Confusion matrix")
    print("----------------")
    print(
        pd.DataFrame(
            matrix,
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

    print("Top features")
    print("------------")
    print(importance.to_string(index=False))
    print()

    output = test[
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

    output["predictedDirection30s"] = [
        INDEX_TO_CLASS[int(value)] for value in predictions
    ]

    output["probabilityDown"] = probabilities[:, 0]
    output["probabilityFlat"] = probabilities[:, 1]
    output["probabilityUp"] = probabilities[:, 2]

    output.to_csv(PREDICTIONS_PATH, index=False)
    model.save_model(MODEL_PATH)

    print(f"Saved model:       {MODEL_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
