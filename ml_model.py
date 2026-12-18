import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

warnings.filterwarnings("ignore")

DATA = "data/daily_sales_inventory.parquet"
TRUTH = "data/dev_truth.csv"

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("submission", exist_ok=True)

FEATURES = [
    "zero7",
    "sales7",
    "zero28",
    "sales28",
    "prior_stock",
    "prior_promo",
    "stock_change",
]


def build_features():
    print("Loading sales and inventory data...")

    d = pd.read_parquet(DATA)
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["store_id", "sku_id", "date"])

    g = d.groupby(["store_id", "sku_id"], sort=False)

    print("Building historical features...")

    for w in [7, 28]:
        d[f"zero{w}"] = g["units_sold"].transform(
            lambda s: s.shift(1).eq(0).rolling(w, min_periods=w).mean()
        ) * 100

        d[f"sales{w}"] = g["units_sold"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=w).mean()
        )

    d["prior_stock"] = g["on_hand_eod"].shift(1)
    d["prior_promo"] = g["on_promo"].shift(1)

    d["stock_change"] = (
        d["prior_stock"] - g["on_hand_eod"].shift(2)
    )

    return d


def main():
    d = build_features()

    print("Loading labels...")
    labels = pd.read_csv(TRUTH)
    labels["date"] = pd.to_datetime(labels["date"])

    data = labels.merge(
        d[["date", "store_id", "sku_id"] + FEATURES],
        on=["date", "store_id", "sku_id"],
        how="inner"
    )

    data = data.dropna(subset=FEATURES)

    train = data[data["date"] < "2026-08-01"].copy()
    valid = data[data["date"] >= "2026-08-01"].copy()

    print("Training rows:", len(train))
    print("Validation rows:", len(valid))

    X_train = train[FEATURES]
    y_train = train["label_type"]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    print("Training ML model...")
    model.fit(X_train, y_train)

    print("\nValidation classification report:")
    predictions = model.predict(valid[FEATURES])

    print(classification_report(
        valid["label_type"],
        predictions,
        zero_division=0
    ))

    joblib.dump(model, f"{MODEL_DIR}/shelf_model.pkl")

    print("Model saved.")

    # Generate validation and test predictions
    for start, end, filename in [
        ("2026-08-01", "2026-09-02", "R1_predictions_validation.csv"),
        ("2026-09-03", "2026-09-30", "R1_predictions.csv")
    ]:

        candidates = d[
            (d["date"] >= start) &
            (d["date"] <= end)
        ].copy()

        # Baseline-style candidate filter:
        # seven consecutive zero-sales days and positive previous stock.
        candidates = candidates[
            (candidates["zero7"] >= 100) &
            (candidates["prior_stock"] > 0)
        ].dropna(subset=FEATURES)

        if candidates.empty:
            print("No candidates for", filename)
            continue

        probabilities = model.predict_proba(candidates[FEATURES])

        classes = list(model.classes_)
        positive_score = np.zeros(len(candidates))

        for label in ["phantom", "misplaced"]:
            if label in classes:
                positive_score += probabilities[:, classes.index(label)]

        candidates["score"] = positive_score
        candidates["predicted_type"] = model.predict(
            candidates[FEATURES]
        )

        candidates = candidates.sort_values(
            ["date", "store_id", "score"],
            ascending=[True, True, False]
        )

        result = candidates.groupby(["date", "store_id"], sort=False).head(20).copy()

        result["rank"] = result.groupby(
            ["date", "store_id"]
        ).cumcount() + 1

        result["confidence"] = result["score"].round(6)

        result["reason"] = result.apply(
            lambda r: f"7-day zero sales: {r['zero7']:.1f}%; 28-day zero sales: {r['zero28']:.1f}%; previous stock: {r['prior_stock']}",
            axis=1
        )

        result = result[
            ["date", "store_id", "sku_id", "rank",
             "confidence", "reason", "predicted_type"]
        ]

        path = f"submission/{filename}"
        result.to_csv(path, index=False)
        print(f"Saved {path} | Rows: {len(result)}")


if __name__ == "__main__":
    main()