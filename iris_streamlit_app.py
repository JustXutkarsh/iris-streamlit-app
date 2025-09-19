# iris_streamlit_app.py

import streamlit as st
import pandas as pd
import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ----------------------
# Load Dataset
# ----------------------
@st.cache_data
def load_data():
    try:
        # Try to load from local CSV
        file_path = os.path.join(os.path.dirname(__file__), "Iris.csv")
        df = pd.read_csv(file_path)
        st.info("✅ Loaded dataset from local Iris.csv")
    except FileNotFoundError:
        # Fall back to sklearn dataset
        iris = load_iris(as_frame=True)
        df = iris.frame
        df.rename(
            columns={
                "sepal length (cm)": "SepalLengthCm",
                "sepal width (cm)": "SepalWidthCm",
                "petal length (cm)": "PetalLengthCm",
                "petal width (cm)": "PetalWidthCm",
                "target": "Species",
            },
            inplace=True,
        )
        df["Species"] = df["Species"].map(dict(enumerate(iris.target_names)))
        st.warning("⚠️ Iris.csv not found. Loaded default sklearn Iris dataset instead.")
    return df

df = load_data()

st.title("🌸 Iris Flower Detector")
st.write("A simple ML app to classify Iris flowers using Streamlit + Scikit-Learn.")

# ----------------------
# Data Overview
# ----------------------
if st.checkbox("Show Dataset"):
    st.dataframe(df.head())

# ----------------------
# Prepare Data
# ----------------------
if "Id" in df.columns:
    X = df.drop(["Id", "Species"], axis=1)
else:
    X = df.drop(["Species"], axis=1)

y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ----------------------
# Sidebar Input
# ----------------------
st.sidebar.header("🌿 Enter Flower Features")

sepal_length = st.sidebar.slider("Sepal Length (cm)", float(X["SepalLengthCm"].min()), float(X["SepalLengthCm"].max()))
sepal_width  = st.sidebar.slider("Sepal Width (cm)",  float(X["SepalWidthCm"].min()),  float(X["SepalWidthCm"].max()))
petal_length = st.sidebar.slider("Petal Length (cm)", float(X["PetalLengthCm"].min()), float(X["PetalLengthCm"].max()))
petal_width  = st.sidebar.slider("Petal Width (cm)",  float(X["PetalWidthCm"].min()),  float(X["PetalWidthCm"].max()))

input_data = pd.DataFrame({
    "SepalLengthCm": [sepal_length],
    "SepalWidthCm": [sepal_width],
    "PetalLengthCm": [petal_length],
    "PetalWidthCm": [petal_width]
})

# ----------------------
# Prediction
# ----------------------
st.subheader("🔎 Prediction")
prediction = model.predict(input_data)
st.success(f"Predicted Flower: **{prediction[0]}**")

# ----------------------
# Model Accuracy
# ----------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.subheader("📊 Model Accuracy")
st.write(f"{acc*100:.2f}%")
