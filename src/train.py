import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "heart_disease_sample.csv")
ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
RESULTS_PATH = os.path.join(ARTIFACTS_DIR, "benchmark_results.csv")

NUMERIC_FEATURES = ["age", "resting_bp", "cholesterol", "max_hr", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "chest_pain_type"]
TARGET_COL = "target"


def generate_synthetic_dataset(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(35, 78, size=n_rows)
    sex = rng.choice(["M", "F"], size=n_rows, p=[0.65, 0.35])
    chest_pain_type = rng.choice(
        ["ASY", "NAP", "ATA", "TA"], size=n_rows, p=[0.48, 0.24, 0.18, 0.10]
    )
    resting_bp = np.clip(rng.normal(132, 17, size=n_rows), 92, 200).round(1)
    cholesterol = np.clip(rng.normal(242, 48, size=n_rows), 130, 420).round(1)
    max_hr = np.clip(rng.normal(146, 22, size=n_rows), 75, 202).round(1)
    oldpeak = np.clip(rng.exponential(1.1, size=n_rows), 0.0, 5.5).round(1)

    # Underlying risk signal so models learn realistic non-linear + linear patterns
    logits = (
        0.045 * (age - 55)
        + 0.65 * (sex == "M").astype(float)
        + 1.35 * (chest_pain_type == "ASY").astype(float)
        + 0.015 * (resting_bp - 130)
        + 0.008 * (cholesterol - 230)
        - 0.03 * (max_hr - 145)
        + 0.55 * oldpeak
        + 0.45 * ((chest_pain_type == "ASY") & (oldpeak > 1.5)).astype(float)
        - 0.65
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = rng.binomial(1, probs)

    df = pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "chest_pain_type": chest_pain_type,
            "resting_bp": resting_bp,
            "cholesterol": cholesterol,
            "max_hr": max_hr,
            "oldpeak": oldpeak,
            TARGET_COL: target,
        }
    )

    # Inject missing values to test fit-on-train imputation
    for col, rate in [("resting_bp", 0.04), ("cholesterol", 0.05), ("oldpeak", 0.04)]:
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def get_models(seed: int = 42) -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, random_state=seed
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=seed),
        "ANN (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
    }


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if not os.path.exists(DATA_PATH):
        print(f"Generating synthetic dataset at {DATA_PATH}...")
        df = generate_synthetic_dataset()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(df)} patient records successfully.\n")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor()
    models = get_models()

    results = []
    fitted_pipelines = {}

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["F1-Score", "Recall"], ascending=[False, False]
    )
    results_df.to_csv(RESULTS_PATH, index=False)

    print("=== Model Benchmark Results ===")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    joblib.dump(best_pipeline, MODEL_PATH)

    print(f"\nSaved best model ({best_model_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
