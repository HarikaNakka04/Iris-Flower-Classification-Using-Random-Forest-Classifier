# Iris Flower Classification Using Random Forest Classifier

## Project Overview
This project implements a Random Forest Classifier using Python and Scikit-learn to classify Iris flowers into three different species based on their physical measurements.
The model predicts whether a flower belongs to Setosa, Versicolor, or Virginica.

## Problem Statement
An organization wants to classify different species of flowers based on their physical measurements.
The objective is to develop a Machine Learning model that accurately predicts flower species using sepal and petal measurements.

## Dataset
Dataset: Iris Dataset
Source: Scikit-learn built-in dataset.
The dataset contains:
- 150 records
- 4 input features
- 3 target classes

### Input Features
1. Sepal Length (cm)
2. Sepal Width (cm)
3. Petal Length (cm)
4. Petal Width (cm)

### Target Classes
- Setosa
- Versicolor
- Virginica

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Machine Learning Algorithm
Random Forest Classifier
Random Forest is an ensemble learning algorithm that combines multiple decision trees to make predictions.
For classification, the trees vote for their predicted classes, and the majority class becomes the final prediction.

## Project Workflow
1. Import required libraries.
2. Load the Iris dataset.
3. Convert the dataset into a Pandas DataFrame.
4. Perform data exploration.
5. Check missing values and duplicates.
6. Visualize feature distributions.
7. Analyze relationships between features.
8. Select input features and target variable.
9. Split the dataset into training and testing sets.
10. Build the Random Forest Classifier.
11. Train the model.
12. Predict flower species.
13. Evaluate using accuracy, confusion matrix and classification report.
14. Experiment with different hyperparameters.
15. Visualize feature importance.

## Model Evaluation
The model is evaluated using:
- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score

## Hyperparameter Tuning
The following parameters are experimented with:
- n_estimators
- max_depth
- criterion
- random_state

## Streamlit Application
The project includes an interactive Streamlit application.
Users can:
- Enter sepal length.
- Enter sepal width.
- Enter petal length.
- Enter petal width.
- Predict the flower species.
- View prediction probabilities.
- View model accuracy.
- Explore the confusion matrix.
- View feature importance.

## Project Structure
Iris-Flower-Classification/
│
├── Iris.csv
├── Random_Forest_Classifier.ipynb
├── app.py
├── requirements.txt
└── README.md

## Installation
Install the required libraries:
pip install -r requirements.txt

## Run the Application
streamlit run app.py

## Conclusion
This project demonstrates how Random Forest Classification can classify Iris flower species using four physical measurements.
The algorithm combines multiple decision trees to improve classification performance.
The model is evaluated using accuracy, precision, recall, F1-score and confusion matrix.

## Author
Machine Learning Project
