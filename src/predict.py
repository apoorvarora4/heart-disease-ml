import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join("artifacts", "best_model.joblib")


def predict_sample(sample: dict):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python src/train_benchmark.py' first."
        )
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([sample])
    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1])
    return {"prediction": pred, "risk_probability": round(prob, 4)}


if __name__ == "__main__":
    example_patient = {
        "age": 58,
        "sex": "M",
        "chest_pain_type": "ASY",
        "resting_bp": 146,
        "cholesterol": 268,
        "max_hr": 122,
        "oldpeak": 2.1,
    }
    output = predict_sample(example_patient)
    print("Input:", example_patient)
    print("Output:", output)
