import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

print("STEP 1: Loading Dataset")

iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

print("\nFirst 5 records:")
print(X.head())

print("\nDataset shape:")
print(X.shape)

print("\nTarget classes:")
print(iris.target_names)

os.makedirs("outputs", exist_ok=True)


# --------------------------------------------------
# STEP 2: SPLIT DATA INTO TRAINING AND TESTING
# --------------------------------------------------

print("\nSTEP 2: Splitting Dataset")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# STEP 3: CREATE CLASSIFICATION MODEL
# --------------------------------------------------

print("\nSTEP 3: Creating Logistic Regression Model")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# --------------------------------------------------
# STEP 4: TRAIN THE MODEL
# --------------------------------------------------

print("\nSTEP 4: Training Model")

model.fit(X_train, y_train)

print("Model training completed!")


# --------------------------------------------------
# STEP 5: PREDICT TEST DATA
# --------------------------------------------------

print("\nSTEP 5: Making Predictions")

y_pred = model.predict(X_test)

print("\nActual values:")
print(y_test)

print("\nPredicted values:")
print(y_pred)


# --------------------------------------------------
# STEP 6: EVALUATE MODEL
# --------------------------------------------------

print("\nSTEP 6: Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro"
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro"
)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
)

print(report)


# --------------------------------------------------
# STEP 7: CONFUSION MATRIX
# --------------------------------------------------

print("\nSTEP 7: Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.title("Iris Classification Confusion Matrix")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.show()


# --------------------------------------------------
# STEP 8: SAVE PREDICTION RESULTS
# --------------------------------------------------

results = pd.DataFrame({
    "Actual Species": iris.target_names[y_test],
    "Predicted Species": iris.target_names[y_pred]
})

results.to_csv(
    "outputs/prediction_results.csv",
    index=False
)

print("\nPrediction results saved!")


# --------------------------------------------------
# STEP 9: SAVE EVALUATION REPORT
# --------------------------------------------------

with open("outputs/classification_report.txt", "w") as file:

    file.write("CODEORBIT TECH - MACHINE LEARNING INTERNSHIP\n")
    file.write("TASK 2: SIMPLE CLASSIFICATION MODEL\n\n")

    file.write("Project: Iris Flower Classification\n")
    file.write("Algorithm: Logistic Regression\n\n")

    file.write("Total records: " + str(len(X)) + "\n")
    file.write("Training records: " + str(len(X_train)) + "\n")
    file.write("Testing records: " + str(len(X_test)) + "\n\n")

    file.write("Accuracy: " + str(round(accuracy * 100, 2)) + "%\n")
    file.write("Precision: " + str(round(precision, 4)) + "\n")
    file.write("Recall: " + str(round(recall, 4)) + "\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

print("\nEvaluation report generated!")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
print("Check the outputs folder for results.")
