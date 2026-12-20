"""Step 3 - Model building with experiment tracking."""
import json
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = "prepared_data"
MODEL_PATH = "models/best_model.joblib"
TARGET = "ProdTaken"


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    model = RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)
    return Pipeline([("pre", pre), ("model", model)])


def main():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [10, 20, None],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }
    grid = GridSearchCV(build_pipeline(X_train), param_grid, scoring="f1",
                        cv=5, n_jobs=-1, refit=True)
    grid.fit(X_train, y_train)

    # Log every tuned parameter combination
    os.makedirs("models", exist_ok=True)
    log = pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    log = pd.concat([pd.json_normalize(log["params"]), log.drop(columns="params")], axis=1)
    log.to_csv("models/tuning_log.csv", index=False)
    print("Tuning log (top 5):\n", log.sort_values("rank_test_score").head(5).to_string(index=False))

    best = grid.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    metrics = {
        "best_params": grid.best_params_,
        "cv_best_f1": round(grid.best_score_, 4),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_precision": round(precision_score(y_test, pred), 4),
        "test_recall": round(recall_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nBest model metrics:\n", json.dumps(metrics, indent=2))

    joblib.dump(best, MODEL_PATH)
    print(f"\nSaved best model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
