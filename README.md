# CodeOrbit Internship - Task 2
## Simple Classification Model Using Machine Learning

### Project Overview
This project implements a simple machine learning classification model using the Iris dataset. Logistic Regression is used to classify Iris flowers into their respective species based on their physical measurements.

The project demonstrates the basic machine learning workflow, including dataset preparation, model training, prediction, and performance evaluation.

### Objectives
- Load and explore the Iris dataset.
- Prepare the dataset for machine learning.
- Split the dataset into training and testing sets.
- Train a Logistic Regression classification model.
- Predict flower species using the trained model.
- Evaluate model performance using classification metrics.
- Visualize the model's predictions using a confusion matrix.

### Dataset
**Dataset Name:** Iris Dataset

The dataset contains measurements of three Iris flower species:
- Iris Setosa
- Iris Versicolor
- Iris Virginica

Features used for classification:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Target Variable:
- Flower Species

The dataset is obtained using the Scikit-learn library.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

### Machine Learning Algorithm
**Logistic Regression**

Logistic Regression is a supervised machine learning algorithm used for classification problems. In this project, it predicts the species of an Iris flower based on its measurements.

### Project Structure
```text
Task 2 - Classification/
│
├── iris_classification.py
├── README.md
│
└── outputs/
    ├── confusion_matrix.png
    ├── predictions.csv
    └── Classification_Report.txt
```

### Model Development
The following steps are performed:

1. Load the Iris dataset.
2. Separate input features and target labels.
3. Split the dataset into training and testing sets using an 80:20 ratio.
4. Apply feature scaling using StandardScaler.
5. Train the Logistic Regression model.
6. Predict the flower species using test data.
7. Evaluate the model using performance metrics.

### Model Evaluation
The model is evaluated using the following metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted positive classifications are correct.
- **Recall:** Measures how many actual positive classifications are correctly identified.
- **Classification Report:** Provides precision, recall, and F1-score for each class.
- **Confusion Matrix:** Visualizes correct and incorrect classifications.


### Results
The Logistic Regression model is trained using the Iris dataset and evaluated on unseen test data. The generated evaluation metrics and confusion matrix help assess the classification performance.

### Conclusion
This project demonstrates the implementation of a supervised machine learning classification model using Python. It covers dataset preparation, model training, prediction, and evaluation using standard classification metrics.

### Internship
**Organization:** CodeOrbit Tech  
**Internship Domain:** Machine Learning  
**Task:** Simple Classification Model
