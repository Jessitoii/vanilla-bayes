"""
Random Forest performance benchmark.
Uses Scikit-Learn's implementation as a baseline for comparison with custom Bayesian models.
Provides attribute importance ranking for the WineQT dataset.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from utils import load_data, train_test_split, f1_per_class

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results, macro_f1 = f1_per_class(y_test, y_pred)
    print("=== Random Forest ===")
    for c, metrics in results.items():
        print(f"  Class {c}: {metrics}")
    print(f"  Macro F1: {macro_f1}")

    # Extract and sort feature importances
    features = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ]
    importances = model.feature_importances_
    for f, imp in sorted(zip(features, importances), key=lambda x: -x[1]):
        print(f"  {f}: {imp:.4f}")
