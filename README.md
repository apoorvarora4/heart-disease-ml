# Heart Disease Predictive Analysis — Multi-Model ML Benchmark

An end-to-end, leakage-safe tabular machine learning benchmark comparing 5 supervised classifiers (**SVM**, **Decision Tree**, **Random Forest**, **ANN (MLPClassifier)**, and **Logistic Regression**) on accuracy, precision, recall, F1-score, and ROC-AUC.

## Key Features
- **Leakage-Safe Pipeline:** All imputation, scaling, and encoding happen inside scikit-learn `Pipeline` / `ColumnTransformer` objects fit *only* on the training split.
- **Multi-Model Comparison:** Benchmarks 5 classifiers side-by-side and selects the best model prioritizing **Recall & F1-Score** (reducing false negatives in healthcare screening).
- **Saved Artifact & Inference Script:** Exports the best trained pipeline with `joblib` and provides a CLI script for single-record or batch CSV predictions.
- **Synthetic Sample Data Included:** Ships with a deterministic synthetic dataset generator so you can run the benchmark immediately without external downloads.

## Quickstart
```bash
pip install -r requirements.txt
python src/train_benchmark.py
python src/predict.py
```

## Project Structure
```
heart-disease-ml-benchmark/
├── data/
│   └── heart_disease_sample.csv   # Generated if missing
├── src/
│   ├── train_benchmark.py         # End-to-end training & evaluation
│   └── predict.py                 # Inference script using saved model
├── requirements.txt
└── README.md
```
