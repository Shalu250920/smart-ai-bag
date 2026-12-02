"""
train_model.py
---------------
Trains the "AI Bag Intelligence Engine": a multi-label classifier that
predicts which items a person SHOULD have in their bag given
(day_of_week, activity, hour). This is the ML core of the project --
it replaces the fixed if/else checklist described in the original
idea with a model that has learned the pattern from data and can
generalize to new day/activity combinations.

Model: RandomForest wrapped in MultiOutputClassifier (one binary
classifier per item, sharing the same tree ensemble family). Chosen
because the dataset is small/tabular and RandomForest handles mixed
categorical + numeric features well without heavy tuning -- a solid,
explainable choice for a final-year project.
"""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import hamming_loss, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ITEMS = [
    "laptop", "charger", "notebook", "id_card", "pen",
    "project_file", "water_bottle", "calculator", "sports_kit", "umbrella"
]

FEATURES = ["day_of_week", "activity", "hour"]


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["day_of_week", "activity"]),
        ],
        remainder="passthrough",  # keeps 'hour' as a numeric feature
    )
    model = MultiOutputClassifier(
        RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    )
    return Pipeline(steps=[("prep", preprocess), ("clf", model)])


def train(data_path: str = "data/synthetic_schedule_data.csv",
          model_path: str = "models/item_predictor.joblib"):
    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = df[ITEMS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print("Hamming loss :", round(hamming_loss(y_test, preds), 4))
    print("Micro F1     :", round(f1_score(y_test, preds, average="micro"), 4))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"pipeline": pipe, "items": ITEMS}, model_path)
    print(f"Model saved to {model_path}")
    return pipe


if __name__ == "__main__":
    train()
