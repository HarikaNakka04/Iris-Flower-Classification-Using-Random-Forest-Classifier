
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

st.title("🌸 Iris Flower Classification")

st.write(
    "Predict Iris flower species using Random Forest Classification."
)

# Load Iris dataset
@st.cache_resource
def train_model():

    iris = load_iris()

    X = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    y = pd.Series(iris.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        criterion='gini',
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

    return iris, X, model, accuracy, cm, y_test, y_pred


iris, X, model, accuracy, cm, y_test, y_pred = train_model()

# Dataset overview
st.subheader("Dataset Overview")

data = X.copy()

data['Species'] = [
    iris.target_names[i] for i in iris.target
]

st.write(data.head())

st.write("Dataset Shape:", data.shape)

# Model evaluation
st.subheader("Model Performance")

st.metric(
    "Accuracy Score",
    f"{accuracy * 100:.2f}%"
)

st.subheader("Confusion Matrix")

fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")

st.pyplot(fig)

# Classification report
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names,
    output_dict=True
)

st.dataframe(pd.DataFrame(report).transpose())

# User input
st.subheader("Predict Flower Species")

sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.1,
    value=5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.1,
    value=3.5
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.1,
    value=1.4
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.1,
    value=0.2
)

if st.button("Predict Flower"):

    new_flower = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=iris.feature_names
    )

    prediction = model.predict(new_flower)

    probabilities = model.predict_proba(new_flower)

    species = iris.target_names[prediction[0]]

    st.success(f"Predicted Species: {species.title()}")

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({
        "Species": [
            name.title() for name in iris.target_names
        ],
        "Probability": probabilities[0]
    })

    st.bar_chart(
        probability_df.set_index("Species")
    )

# Feature importance
st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": iris.feature_names,
    "Importance": model.feature_importances_
})

fig, ax = plt.subplots(figsize=(8, 4))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature",
    ax=ax
)

ax.set_title("Random Forest Feature Importance")

st.pyplot(fig)

st.info(
    "This application uses a Random Forest Classifier "
    "trained on the Iris dataset."
)
