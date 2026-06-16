# Early Disease Detection Using Machine Learning

## Project Overview

Cardiovascular diseases (CVDs) are among the leading causes of death worldwide. Early identification of individuals at risk can help healthcare professionals take preventive measures and improve patient outcomes.

This project develops and evaluates multiple machine learning classification models to predict the presence of heart disease based on demographic, lifestyle, and health-related attributes. Various preprocessing techniques, feature engineering methods, and hyperparameter tuning strategies were applied to identify the best-performing model.

---

## Problem Statement

The objective of this project is to build a machine learning model that predicts whether an individual is likely to have heart disease.

Target Variable:

* **Disease**

  * 1 → Heart Disease Present
  * 0 → No Heart Disease

The project includes:

* Exploratory Data Analysis (EDA)
* Data Preprocessing
* Feature Engineering
* Model Training
* Hyperparameter Tuning
* Model Evaluation
* Feature Importance Analysis

---

## Dataset

The dataset contains health and demographic information of individuals, including:

* Age
* Gender
* Blood Pressure
* Cholesterol Level
* BMI
* Smoking Status
* Alcohol Consumption
* Physical Activity
* Family History
* Other health-related indicators

Target Variable:

* Disease

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

## Data Preprocessing

The following preprocessing steps were performed:

* Handling missing values
* Removing irrelevant features
* Encoding categorical variables
* Feature scaling where required
* Train-test split
* Feature selection and experimentation

---

## Exploratory Data Analysis

EDA was conducted to understand:

* Dataset structure
* Data types
* Missing values
* Feature distributions
* Correlations among variables
* Class distribution of the target variable

Visualizations included:

* Histograms
* Count plots
* Correlation heatmaps
* Box plots

---

## Machine Learning Models

The following classification models were trained and evaluated:

### Logistic Regression

A linear classification model used as a baseline for comparison.

### K-Nearest Neighbors (KNN)

A distance-based classification algorithm.

### Support Vector Machine (SVM)

Used to identify an optimal separating hyperplane between classes.

### Decision Tree Classifier

A tree-based model capable of capturing non-linear relationships.

---

## Hyperparameter Tuning

GridSearchCV was used to optimize model performance.

### Best Decision Tree Parameters

```python
criterion='gini'
max_depth=5
min_samples_split=2
```

---

## Model Evaluation Metrics

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score

---

## Results

| Model                 | Accuracy |
| --------------------- | -------: |
| Logistic Regression   |     ~72% |
| KNN                   |     ~63% |
| SVM                   |     ~72% |
| Decision Tree (Tuned) |     ~73% |

### Final Model

**Decision Tree Classifier**

Performance:

* Accuracy: ~73%
* F1 Score: ~72.7%

The tuned Decision Tree model achieved the best overall balance between predictive performance and interpretability.

---

## Key Insights

* Certain health indicators showed stronger influence on heart disease prediction.
* Feature selection improved model efficiency without sacrificing performance.
* Hyperparameter tuning significantly improved Decision Tree performance.
* The final Decision Tree model provided the best balance between accuracy and explainability.

---

## Project Structure

```text
Early-Disease-Detection/
│
├── Early Disease Detection Model.ipynb
├── Data_file.csv
├── Data Information.pdf
├── README.md
└── requirements.txt
```

---

## Future Improvements

* Random Forest Classifier
* Gradient Boosting Models
* XGBoost
* Advanced Feature Engineering
* Model Deployment using Flask or Streamlit

---

## Conclusion

This project demonstrates how machine learning can be used for early heart disease prediction using patient health data. Multiple classification algorithms were compared, and a tuned Decision Tree model was selected as the final model due to its strong performance and interpretability.
