# CodeAlpha_IrisFlowerClassification

A professional, beginner-friendly Machine Learning web application built with Python and Streamlit. The app predicts whether an Iris flower is `Iris-setosa`, `Iris-versicolor`, or `Iris-virginica` using four measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The model is trained on the classic Iris dataset using a `RandomForestClassifier`.

## Features

- Clean Streamlit interface with sidebar navigation
- Dataset overview with rows, columns, features, and target classes
- Full dataset table, data types, missing values, and summary statistics
- Matplotlib visualizations:
  - Scatter plot
  - Histogram
  - Box plot
  - Correlation heatmap
  - Feature distribution chart
- Single flower prediction using sliders
- Prediction probability table
- Model performance page with:
  - Accuracy
  - Classification report
  - Confusion matrix
  - Feature importance chart
- Batch prediction from uploaded CSV files
- Downloadable batch prediction results

## Project Structure

```text
Iris_Classifier/
├── app.py
├── train_model.py
├── iris_model.pkl
├── label_encoder.pkl
├── Iris.csv
├── requirements.txt
├── README.md
└── assets/
```

## Requirements

- Python 3.12 or newer
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Installation

Create and activate a virtual environment if desired, then install dependencies:

```bash
pip install -r requirements.txt
```

## How to Train the Model

Run the training script from inside the `Iris_Classifier` folder:

```bash
python train_model.py
```

This creates:

- `iris_model.pkl`
- `label_encoder.pkl`

## How to Run

Start the Streamlit app from inside the `Iris_Classifier` folder:

```bash
streamlit run app.py
```

The app will open in your browser.

## Batch Prediction Format

Upload a CSV file containing these columns:

```text
SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm
```

The app will add a `PredictedSpecies` column and let you download the result.


