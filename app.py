"""Streamlit app for Iris flower species classification."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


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
SPECIES_COLORS = {
    "Iris-setosa": "#3b82f6",
    "Iris-versicolor": "#10b981",
    "Iris-virginica": "#f59e0b",
}


st.set_page_config(
    page_title="Iris Flower Species Classification",
    page_icon="🌸",
    layout="wide",
)


def add_custom_css() -> None:
    """Add a small amount of CSS to make the app feel polished."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .hero {
            background: linear-gradient(135deg, #fdf2f8 0%, #ecfeff 100%);
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.2rem;
        }
        .hero h1 {
            color: #111827;
            font-size: 2rem;
            margin-bottom: 0.35rem;
        }
        .hero p {
            color: #4b5563;
            font-size: 1rem;
            margin-bottom: 0;
        }
        div[data-testid="stMetric"] {
            background: #16324f;
            border: 1px solid #38bdf8;
            border-radius: 8px;
            padding: 0.8rem;
            box-shadow: 0 8px 20px rgba(2, 8, 23, 0.18);
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #f8fafc;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load and cache the Iris dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_artifacts():
    """Load the trained model and label encoder."""
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    return model, label_encoder


def validate_dataset(dataset: pd.DataFrame) -> list[str]:
    """Return a list of validation errors for an uploaded dataset."""
    errors = []
    missing_features = [col for col in FEATURE_COLUMNS if col not in dataset.columns]

    if missing_features:
        errors.append(f"Missing required columns: {', '.join(missing_features)}")

    if dataset.empty:
        errors.append("The uploaded CSV file is empty.")

    return errors


def get_model_performance(dataset: pd.DataFrame, model, label_encoder) -> dict:
    """Calculate model metrics using the requested test split."""
    x = dataset[FEATURE_COLUMNS]
    y = label_encoder.transform(dataset[TARGET_COLUMN])

    _, x_test, _, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    predictions = model.predict(x_test)
    target_names = label_encoder.classes_

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(
            y_test,
            predictions,
            target_names=target_names,
            output_dict=True,
        ),
        "report_text": classification_report(
            y_test,
            predictions,
            target_names=target_names,
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions),
    }


def render_header(title: str, description: str) -> None:
    """Render a reusable page header."""
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    """Render sidebar content and return the selected page."""
    st.sidebar.title("🌸 Iris Classifier")
    st.sidebar.info(
        "A beginner-friendly Machine Learning web app that predicts Iris "
        "flower species from sepal and petal measurements."
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home",
            "📋 Dataset",
            "📊 Visualization",
            "🔮 Prediction",
            "📈 Model Performance",
            "🗂️ Batch Prediction",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Information")
    st.sidebar.write("Algorithm: Random Forest Classifier")
    st.sidebar.write("Train/Test Split: 80% / 20%")
    st.sidebar.write("Random State: 42")
    st.sidebar.write("Target: Species")

    return page


def home_page(dataset: pd.DataFrame, label_encoder) -> None:
    """Display project summary and dataset overview."""
    render_header(
        "🌸 Iris Flower Species Classification",
        "Classify Iris flowers into Setosa, Versicolor, or Virginica using "
        "four simple flower measurements.",
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Rows", dataset.shape[0])
    metric_cols[1].metric("Columns", dataset.shape[1])
    metric_cols[2].metric("Features", len(FEATURE_COLUMNS))
    metric_cols[3].metric("Target Classes", len(label_encoder.classes_))

    st.container().info(
        "This mini project trains a RandomForestClassifier on the classic "
        "Iris dataset and turns the model into an interactive Streamlit app."
    )

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Feature Names")
        st.dataframe(pd.DataFrame({"Input Feature": FEATURE_COLUMNS}), hide_index=True)

    with right_col:
        st.subheader("Target Classes")
        st.dataframe(
            pd.DataFrame({"Species": label_encoder.classes_}),
            hide_index=True,
        )

    st.subheader("Dataset Preview")
    st.dataframe(dataset.head(10), use_container_width=True)


def dataset_page(dataset: pd.DataFrame) -> None:
    """Display dataset details."""
    render_header(
        "📋 Dataset",
        "Explore the raw Iris dataset, column types, missing values, and "
        "summary statistics.",
    )

    shape_cols = st.columns(2)
    shape_cols[0].metric("Rows", dataset.shape[0])
    shape_cols[1].metric("Columns", dataset.shape[1])

    st.subheader("Dataset Table")
    st.dataframe(dataset, use_container_width=True)

    data_type_col, missing_col = st.columns(2)
    with data_type_col:
        st.subheader("Data Types")
        st.dataframe(
            dataset.dtypes.astype(str).reset_index().rename(
                columns={"index": "Column", 0: "Data Type"}
            ),
            hide_index=True,
            use_container_width=True,
        )

    with missing_col:
        st.subheader("Missing Values")
        st.dataframe(
            dataset.isnull().sum().reset_index().rename(
                columns={"index": "Column", 0: "Missing Values"}
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Summary Statistics")
    st.dataframe(dataset.describe(), use_container_width=True)


def plot_scatter(dataset: pd.DataFrame):
    """Create a petal scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for species, group in dataset.groupby(TARGET_COLUMN):
        ax.scatter(
            group["PetalLengthCm"],
            group["PetalWidthCm"],
            label=species,
            color=SPECIES_COLORS.get(species),
            alpha=0.75,
            edgecolor="white",
            linewidth=0.6,
        )
    ax.set_title("Petal Length vs Petal Width")
    ax.set_xlabel("Petal Length (cm)")
    ax.set_ylabel("Petal Width (cm)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_histogram(dataset: pd.DataFrame, feature: str):
    """Create a histogram for the selected feature."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(dataset[feature], bins=15, color="#38bdf8", edgecolor="#0f172a")
    ax.set_title(f"Histogram of {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_box(dataset: pd.DataFrame, feature: str):
    """Create a box plot grouped by species."""
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped_values = [
        dataset.loc[dataset[TARGET_COLUMN] == species, feature]
        for species in dataset[TARGET_COLUMN].unique()
    ]
    ax.boxplot(grouped_values, tick_labels=dataset[TARGET_COLUMN].unique(), patch_artist=True)
    ax.set_title(f"{feature} by Species")
    ax.set_xlabel("Species")
    ax.set_ylabel(feature)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(dataset: pd.DataFrame):
    """Create a correlation heatmap using Matplotlib."""
    corr = dataset[FEATURE_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(corr, cmap="YlGnBu", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(FEATURE_COLUMNS)))
    ax.set_yticks(np.arange(len(FEATURE_COLUMNS)))
    ax.set_xticklabels(FEATURE_COLUMNS, rotation=35, ha="right")
    ax.set_yticklabels(FEATURE_COLUMNS)

    for row in range(len(FEATURE_COLUMNS)):
        for col in range(len(FEATURE_COLUMNS)):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center")

    ax.set_title("Feature Correlation Heatmap")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_feature_distribution(dataset: pd.DataFrame, feature: str):
    """Create species-wise feature distribution curves as histograms."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for species, group in dataset.groupby(TARGET_COLUMN):
        ax.hist(
            group[feature],
            bins=10,
            alpha=0.55,
            label=species,
            color=SPECIES_COLORS.get(species),
        )
    ax.set_title(f"Species Distribution for {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def visualization_page(dataset: pd.DataFrame) -> None:
    """Display Matplotlib visualizations."""
    render_header(
        "📊 Visualization",
        "Understand how Iris measurements vary across species using clear "
        "Matplotlib charts.",
    )

    feature = st.selectbox("Choose a feature", FEATURE_COLUMNS, index=2)

    chart_col_1, chart_col_2 = st.columns(2)
    with chart_col_1:
        st.pyplot(plot_scatter(dataset))
        st.pyplot(plot_histogram(dataset, feature))
        st.pyplot(plot_feature_distribution(dataset, feature))

    with chart_col_2:
        st.pyplot(plot_box(dataset, feature))
        st.pyplot(plot_correlation_heatmap(dataset))


def prediction_page(dataset: pd.DataFrame, model, label_encoder) -> None:
    """Collect user inputs and display a single prediction."""
    render_header(
        "🔮 Prediction",
        "Move the sliders, click the button, and see the predicted Iris "
        "species with model confidence scores.",
    )

    st.info("Enter flower measurements in centimeters.")
    input_values = {}
    slider_cols = st.columns(2)

    for index, feature in enumerate(FEATURE_COLUMNS):
        min_value = float(dataset[feature].min())
        max_value = float(dataset[feature].max())
        mean_value = float(dataset[feature].mean())
        with slider_cols[index % 2]:
            input_values[feature] = st.slider(
                feature.replace("Cm", " (cm)"),
                min_value=min_value,
                max_value=max_value,
                value=round(mean_value, 1),
                step=0.1,
            )

    if st.button("🌸 Predict Species", type="primary"):
        with st.spinner("Predicting species..."):
            input_df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
            encoded_prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
            species = label_encoder.inverse_transform([encoded_prediction])[0]

        st.success(f"🌸 Predicted Species: {species}")

        probability_df = pd.DataFrame(
            {
                "Species": label_encoder.classes_,
                "Probability": probabilities,
            }
        ).sort_values("Probability", ascending=False)
        probability_df["Probability"] = probability_df["Probability"].map(
            lambda value: f"{value:.2%}"
        )

        st.subheader("Prediction Probabilities")
        st.dataframe(probability_df, hide_index=True, use_container_width=True)


def model_performance_page(dataset: pd.DataFrame, model, label_encoder) -> None:
    """Display model evaluation metrics."""
    render_header(
        "📈 Model Performance",
        "Review accuracy, classification metrics, confusion matrix, and "
        "feature importance.",
    )

    metrics = get_model_performance(dataset, model, label_encoder)
    st.metric("Model Accuracy", f"{metrics['accuracy']:.2%}")

    report_col, matrix_col = st.columns(2)
    with report_col:
        st.subheader("Classification Report")
        report_df = pd.DataFrame(metrics["report"]).transpose()
        st.dataframe(report_df, use_container_width=True)

    with matrix_col:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 5))
        matrix = metrics["confusion_matrix"]
        image = ax.imshow(matrix, cmap="Greens")
        ax.set_xticks(np.arange(len(label_encoder.classes_)))
        ax.set_yticks(np.arange(len(label_encoder.classes_)))
        ax.set_xticklabels(label_encoder.classes_, rotation=25, ha="right")
        ax.set_yticklabels(label_encoder.classes_)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                ax.text(col, row, matrix[row, col], ha="center", va="center")

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Feature Importance")
    importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance_df["Feature"], importance_df["Importance"], color="#14b8a6")
    ax.set_xlabel("Importance Score")
    ax.set_title("Random Forest Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)


def batch_prediction_page(model, label_encoder) -> None:
    """Upload a CSV and predict all rows."""
    render_header(
        "🗂️ Batch Prediction",
        "Upload a CSV containing the four feature columns and download a file "
        "with predicted species.",
    )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is None:
        st.warning("Please upload a CSV file to generate batch predictions.")
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Unable to read the uploaded file: {exc}")
        return

    st.subheader("Uploaded Data")
    st.dataframe(batch_df, use_container_width=True)

    validation_errors = validate_dataset(batch_df)
    if validation_errors:
        for error in validation_errors:
            st.error(error)
        return

    if st.button("🔮 Predict Uploaded Rows", type="primary"):
        with st.spinner("Predicting all rows..."):
            prediction_input = batch_df[FEATURE_COLUMNS]
            encoded_predictions = model.predict(prediction_input)
            predicted_species = label_encoder.inverse_transform(encoded_predictions)
            result_df = batch_df.copy()
            result_df["PredictedSpecies"] = predicted_species

        st.success("Batch prediction completed successfully.")
        st.dataframe(result_df, use_container_width=True)

        csv_buffer = StringIO()
        result_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇️ Download Prediction CSV",
            data=csv_buffer.getvalue(),
            file_name="iris_batch_predictions.csv",
            mime="text/csv",
        )


def main() -> None:
    """Run the Streamlit application."""
    add_custom_css()

    try:
        dataset = load_dataset()
        model, label_encoder = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Required file not found: {exc}")
        st.warning("Run `python train_model.py` before starting the app.")
        return
    except Exception as exc:
        st.error(f"Application failed to load: {exc}")
        return

    page = render_sidebar()

    if page == "🏠 Home":
        home_page(dataset, label_encoder)
    elif page == "📋 Dataset":
        dataset_page(dataset)
    elif page == "📊 Visualization":
        visualization_page(dataset)
    elif page == "🔮 Prediction":
        prediction_page(dataset, model, label_encoder)
    elif page == "📈 Model Performance":
        model_performance_page(dataset, model, label_encoder)
    elif page == "🗂️ Batch Prediction":
        batch_prediction_page(model, label_encoder)


if __name__ == "__main__":
    main()
