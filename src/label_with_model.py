"""Label raw signaling records with the selected Random Forest model."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "data-labeled.csv"
INPUT_DATA_PATH = PROJECT_ROOT / "data" / "data-original.csv"
OUTPUT_DATA_PATH = PROJECT_ROOT / "data" / "data-ml-labeled.csv"

CATEGORICAL_FEATURES = [
    "network",
    "geometry_type",
    "cell_updated_flag",
    "device_interface_type",
    "server",
    "application_name",
    "message_name",
    "apn_name",
]
NUMERIC_FEATURES = ["rat_id", "outer_radius", "inner_radius"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "is_anomaly"


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select the stateless notebook features and encode missing categories."""
    missing_columns = sorted(set(FEATURES) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Input data is missing required features: {missing_columns}")

    features = data.loc[:, FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("object").fillna("MISSING").astype(str)
    return features


def create_model() -> Pipeline:
    """Build the selected notebook model and its feature preprocessing."""
    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("pre", preprocessor), ("clf", classifier)])


def main() -> None:
    training_data = pd.read_csv(TRAINING_DATA_PATH)
    if TARGET not in training_data.columns:
        raise ValueError(f"Training data must include the target column {TARGET!r}")
    if training_data[TARGET].isna().any():
        raise ValueError(f"Training data contains missing values in {TARGET!r}")

    input_data = pd.read_csv(INPUT_DATA_PATH)
    model = create_model()
    model.fit(prepare_features(training_data), training_data[TARGET])

    labeled_data = input_data.copy()
    labeled_data[TARGET] = model.predict(prepare_features(input_data))
    labeled_data.to_csv(OUTPUT_DATA_PATH, index=False)
    print(
        f"Labeled {len(labeled_data)} rows "
        f"({int(labeled_data[TARGET].sum())} anomalies) "
        f"and saved them to {OUTPUT_DATA_PATH}"
    )


if __name__ == "__main__":
    main()
