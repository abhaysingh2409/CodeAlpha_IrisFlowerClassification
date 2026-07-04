"""Train and save the Iris flower classification model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Iris.csv"
MODEL_PATH = BASE_DIR / "iris_model.pkl"
ENCODER_PATH = BASE_DIR / "label_encoder.pkl"

FEATURE_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]
TARGET_COLUMN = "Species"


def load_dataset() -> pd.DataFrame:
    """Load the Iris dataset and validate the required columns."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    dataset = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in dataset.columns]

    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"The dataset is missing required columns: {missing}")

    return dataset


def prepare_data(dataset: pd.DataFrame):
    """Split features and target, then encode the target labels."""
    features = dataset[FEATURE_COLUMNS]
    labels = dataset[TARGET_COLUMN]

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    return features, encoded_labels, label_encoder


def train_model(features: pd.DataFrame, labels):
    """Train a Random Forest model using the requested split settings."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=120,
        random_state=42,
        max_depth=None,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "classification_report": classification_report(y_test, predictions),
        "confusion_matrix": confusion_matrix(y_test, predictions),
    }

    return model, metrics


def save_artifacts(model: RandomForestClassifier, label_encoder: LabelEncoder) -> None:
    """Save the trained model and label encoder with Joblib."""
    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)


def main() -> None:
    """Run the full training pipeline."""
    dataset = load_dataset()
    features, labels, label_encoder = prepare_data(dataset)
    model, metrics = train_model(features, labels)
    save_artifacts(model, label_encoder)

    print("Model training completed successfully.")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved label encoder to: {ENCODER_PATH}")


if __name__ == "__main__":
    main()
