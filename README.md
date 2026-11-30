# Early Disease Detection Using Machine Learning

## Overview
Early Disease Detection is a machine learning project designed to predict the likelihood of cardiovascular disease using patient health and lifestyle-related information.

The project explores how machine learning classification algorithms can analyze medical attributes and identify patterns associated with disease risk. The objective is to demonstrate the application of data preprocessing, feature analysis, model training, and evaluation in a healthcare-related prediction problem.

## Objectives
- Analyze patient health and lifestyle-related data.
- Perform data preprocessing and exploratory data analysis.
- Train machine learning classification models.
- Evaluate model performance using appropriate classification metrics.
- Explore the potential of machine learning in early disease risk identification.

## Dataset Features
The dataset contains patient-related attributes, including:

- Age
- Gender
- Height and Weight
- Blood Pressure
- Cholesterol Level
- Glucose Level
- Smoking Habits
- Alcohol Consumption
- Physical Activity
- Country
- Occupation

**Target Variable:** Disease (presence or absence of disease).

## Machine Learning Models
The project explores the following algorithms:

- Decision Tree Classifier
- Support Vector Machine (SVM)
- Logistic Regression

### Model Configuration
**Decision Tree**
- Criterion: Gini
- Maximum Depth: 5
- Minimum Samples Split: 2

**Support Vector Machine**
- Hyperparameter tuning using GridSearchCV
- C values: 0.1, 1, 10
- Kernels: Linear and RBF
- Scoring metric: F1-score

**Logistic Regression**
- Used as a classification approach for disease prediction.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Workflow
1. Dataset loading and exploration.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis.
4. Feature preparation.
5. Model training and hyperparameter tuning.
6. Model evaluation and comparison.

## Evaluation Metrics
The models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Decision Tree Results
- Accuracy: 73.08%
- F1-score: 72.71%

*These results correspond to the implemented Decision Tree configuration.*

## Repository Structure
```text
Early-Disease-Detection/
│
├── notebooks/
├── dataset/
├── README.md
└── requirements.txt
```

*The structure above is illustrative; adjust it to match the actual repository.*

## Future Improvements
- Experiment with additional classification algorithms.
- Improve model performance through feature engineering.
- Apply cross-validation for more reliable evaluation.
- Explore ensemble learning techniques.
- Develop an interface for demonstrating predictions.

## Disclaimer
This project is developed for educational and machine learning experimentation purposes. It is not intended to replace professional medical diagnosis.

## Author
**Manasvee Jain**

[GitHub Profile](https://github.com/Manasveejain)

[Project Repository](https://github.com/Manasveejain/Early-Disease-Detection)
