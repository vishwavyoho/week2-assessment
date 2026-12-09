
# Week 2 - Machine Learning Assessment

## Banking Loan Prediction and Customer Segmentation

### Project Overview

The objective of this project is to implement a complete
machine learning workflow for a banking system.

The project focuses on three major problems:

- Classification: Predict whether a customer will default.
- Regression: Predict the requested loan amount.
- Clustering: Segment customers based on similar characteristics.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib
- VS Code
- Git

## Dataset Description

A synthetic banking dataset was generated using Python
because a trainer-provided dataset was unavailable.

- Total records: 2000
- Total columns: 13
- Random state: 42
- Classification target: default
- Regression target: loan_amount

| Class | Customers | Percentage |
|---|---:|---:|
| No Default (0) | 1367 | 68.35% |
| Default (1) | 633 | 31.65% |

### Dataset Features

- Customer ID
- Age
- Income
- Loan amount
- Credit score
- Employment years
- Existing loans
- Gender
- Employment type
- Education
- Loan purpose
- Application date
- Default status

Missing values were intentionally introduced to
demonstrate data preprocessing techniques.

---

# Task 1 - Concepts, Splits and Leakage

## 1. Train, Validation and Test Split

The dataset was divided using a stratified split with
random_state=42.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 60% | 1200 |
| Validation | 20% | 400 |
| Testing | 20% | 400 |

Training data is used to train the model.
Validation data is used to compare and tune models.
Test data is reserved for final evaluation.

Stratification maintains approximately the same class
distribution across all three datasets.

## 2. Overfitting and Underfitting

Underfitting occurs when a model is too simple to learn
important patterns from the training data.

Overfitting occurs when a model learns the training data
too closely and performs poorly on unseen data.

A Decision Tree was trained using the following depths:

- max_depth = 1
- max_depth = 3
- max_depth = 5
- max_depth = 10
- max_depth = None

Increasing tree depth increases model complexity.
A large gap between training and validation accuracy
can indicate overfitting.

The actual accuracy values are available in:

[Decision Tree Results](task1_results.csv)

### Overfitting Plot

![Overfitting Analysis](overfitting.png)

## 3. Cross-Validation

Five-fold cross-validation was performed using
Logistic Regression.

The training dataset is divided into five parts.
Four parts are used for training and one part for
validation in each iteration.

The process is repeated five times.

The mean accuracy represents average model performance.
The standard deviation represents the variation in
performance across the five folds.

The actual mean and standard deviation are printed
when task1.py is executed.

## 4. Data Leakage

Data leakage occurs when information unavailable during
training or prediction is used to build a model.

### Four-line explanation

1. Scaling before splitting allows information from
   validation data to influence preprocessing.
2. This can produce an unreliable performance estimate.
3. The correct method fits the scaler only on training data.
4. Validation and test data are transformed using the
   already fitted scaler.

A Pipeline helps prevent preprocessing leakage during
cross-validation.

The leakage demonstration used training and validation
data without exposing the reserved test set.

## 5. Supervised vs Unsupervised Learning

Supervised learning uses labelled training data.

Unsupervised learning discovers patterns without
requiring labelled target values.

| Problem | Learning Type | Category |
|---|---|---|
| Spam Detection | Supervised | Classification |
| Customer Segmentation | Unsupervised | Clustering |
| House Price Prediction | Supervised | Regression |
| Anomaly Detection | Unsupervised | Anomaly Detection |

Anomaly detection is commonly unsupervised when labelled
anomalies are unavailable. Supervised approaches are
also possible when labels exist.

## 6. Machine Learning Workflow - Seven Steps

1. Define the problem.
2. Collect and understand the dataset.
3. Clean and preprocess the data.
4. Perform feature engineering and split the data.
5. Select and train machine learning models.
6. Evaluate and tune the models.
7. Perform final testing and prepare for deployment.

Any preprocessing that learns statistics from data must
be fitted only after splitting, using training data.

---

# Task 2 - Preprocessing, Features and Pipeline

## 1. Missing Value Handling

Imputation is the process of replacing missing values.

### Median Imputation

Median imputation replaces missing numerical values
with the median of the training column.

It is less sensitive to extreme values than mean
imputation.

### Most Frequent Imputation

Most frequent imputation replaces missing categorical
values with the most commonly occurring category.

### KNN Imputation

KNNImputer fills missing numerical values using similar
records based on their available features.

KNN imputation was demonstrated separately, while
median imputation was selected for the final pipeline.

## 2. Encoding

Encoding converts categorical values into numerical
representations.

### OneHotEncoder

One-hot encoding creates separate binary columns
for each category.

It was applied to:

- Gender
- Employment type
- Loan purpose

### OrdinalEncoder

Ordinal encoding converts ordered categories into
numerical values.

Education was encoded as follows:

| Education | Encoded Value |
|---|---:|
| School | 0 |
| UG | 1 |
| PG | 2 |
| PhD | 3 |

## 3. Feature Scaling

StandardScaler transforms numerical features using
the training mean and standard deviation.

This prevents features with large numerical ranges
from dominating scale-sensitive algorithms.

## 4. Feature Engineering

Feature engineering creates useful new features
from existing columns.

The following features were created:

| Feature | Description |
|---|---|
| application_year | Year extracted from application date |
| application_month | Month extracted from application date |
| application_day | Day extracted from application date |
| income_loan_ratio | Income divided by loan amount |
| log_loan_amount | Log transformation of loan amount |

Log transformation helps reduce the skewness of
large numerical values.

## 5. ColumnTransformer

ColumnTransformer applies different preprocessing
operations to different groups of columns.

Numerical columns:

- Median imputation
- Standard scaling

Categorical columns:

- Most frequent imputation
- One-hot encoding

Ordered categorical columns:

- Most frequent imputation
- Ordinal encoding

## 6. Pipeline

A Pipeline combines preprocessing and model training
into a single workflow.

Raw Data
    -> Feature Engineering
    -> ColumnTransformer
    -> Logistic Regression
    -> Prediction

The pipeline ensures that preprocessing is fitted
separately within each cross-validation training fold.

This helps prevent data leakage and ensures consistent
preprocessing for new customers.

## 7. Joblib

Joblib is used to save and reload trained models
and preprocessing pipelines.

The fitted pipeline was saved as:

loan_pipeline.pkl

The saved pipeline was loaded and used to predict
loan default for three new raw customer records.

The actual predictions and CV accuracy are printed
when task2.py is executed.

The current pipeline is reloaded within the same script.
For independent deployment, the custom feature engineering
function should be moved into an importable Python module.

---

# Task 3 - Supervised and Unsupervised Models

## 1. Logistic Regression

Logistic Regression is a classification algorithm
that estimates the probability of a class.

In this project, it predicts whether a customer
will default on a loan.

predict() returns the predicted class.

predict_proba() returns the probability of each class.

For example:

Probability: [0.30, 0.70]
Prediction: 1

This means the estimated default probability is 70%.

## 2. Decision Tree

A Decision Tree makes predictions using a sequence
of decision rules.

It divides the dataset based on feature values.

Decision Trees are easy to understand but can overfit
when they become too deep.

Maximum depth was limited to control model complexity.

## 3. Random Forest

Random Forest is an ensemble learning algorithm
that combines multiple Decision Trees.

Each tree is trained using a bootstrap sample
and considers random subsets of features.

Combining multiple trees can reduce variance
and improve generalisation.

### Out-of-Bag Score

Out-of-Bag records are training samples that were
not selected in a particular tree's bootstrap sample.

These records are used to estimate model performance
without using the reserved test dataset.

The actual OOB score is printed by task3.py.

## 4. XGBoost

XGBoost is a gradient boosting algorithm that
builds Decision Trees sequentially.

Each new tree helps improve the predictions
of the existing ensemble.

### Early Stopping

Early stopping prevents unnecessary training when
validation performance stops improving.

In this project, early_stopping_rounds=20 was used.

Training stops when validation loss does not improve
for 20 consecutive boosting rounds.

## 5. Random Forest vs XGBoost

| Random Forest | XGBoost |
|---|---|
| Bagging | Boosting |
| Trees trained independently | Trees trained sequentially |
| Reduces variance | Sequentially reduces prediction errors |
| Supports OOB evaluation | Supports early stopping |

## 6. Feature Importance

Feature importance measures the contribution of
input features to a tree-based model's predictions.

The five most important features were extracted
from Random Forest and XGBoost.

Their actual names and importance values are printed
when task3.py is executed.

Feature importance does not prove causation.

## 7. Linear Regression

Linear Regression predicts continuous numerical values
by learning a linear relationship between input
features and the target.

In this project, the target is loan_amount.

The target and features derived from it were excluded
from the regression inputs to prevent target leakage.

## 8. Ridge Regression

Ridge Regression uses L2 regularisation.

It penalises large coefficients and can reduce
overfitting by shrinking coefficient values.

## 9. Lasso Regression

Lasso Regression uses L1 regularisation.

It can shrink some coefficients to exactly zero,
which helps perform feature selection.

| Model | Regularisation |
|---|---|
| Linear Regression | None |
| Ridge | L2 |
| Lasso | L1 |

The coefficients of all three models were compared.

The number of zero coefficients produced by Lasso
is printed by task3.py.

[Regression Coefficients](regression_coefficients.csv)

## 10. K-Means Clustering

K-Means is an unsupervised learning algorithm that
groups similar records into clusters.

The following features were used:

- Age
- Income
- Credit score

Missing values were imputed and numerical features
were scaled before clustering.

The algorithm was tested using K values from 2 to 8.

## 11. Elbow Method

The elbow method plots the number of clusters
against inertia.

Inertia measures the sum of squared distances
between records and their assigned cluster centres.

The elbow point indicates where increasing the
number of clusters provides diminishing improvement.

![Elbow Curve](elbow_curve.png)

## 12. Silhouette Score

Silhouette score measures how well records fit
within their assigned clusters compared with
neighbouring clusters.

Its range is -1 to 1.

- Near 1: Well-separated clusters.
- Near 0: Overlapping clusters.
- Near -1: Potentially incorrect cluster assignments.

The K value with the highest silhouette score
was selected for customer segmentation.

![Silhouette Scores](silhouette_scores.png)

## 13. Customer Segmentation

Customers were grouped based on similarities
in age, income and credit score.

Each segment was summarised using:

- Average age
- Average income
- Average credit score
- Number of customers

These averages can be used to identify relatively
younger or older customers, higher or lower income
groups, and different credit score profiles.

Actual segment descriptions must be based on the
generated customer segment averages.

[Customer Segment Summary](customer_segments.csv)

## 14. Model Comparison

Classification models were evaluated using accuracy.

Regression models were evaluated using R-squared.

The complete validation scores are available in:

[Task 3 Model Results](task3_results.csv)

Classification accuracy and regression R-squared
are different metrics and should not be directly compared.

---

# Task 4 - Evaluation and Hyperparameter Tuning

## 1. Confusion Matrix

A confusion matrix compares actual and predicted classes.

- True Positive (TP): Correctly identified defaulter.
- True Negative (TN): Correctly identified non-defaulter.
- False Positive (FP): Non-defaulter predicted as defaulter.
- False Negative (FN): Defaulter predicted as non-defaulter.

## 2. Accuracy

Accuracy measures the proportion of correct predictions.

Formula:

Accuracy = (TP + TN) / (TP + TN + FP + FN)

## 3. Precision

Precision measures how many predicted defaulters
are actual defaulters.

Formula:

Precision = TP / (TP + FP)

## 4. Recall

Recall measures how many actual defaulters
were correctly identified.

Formula:

Recall = TP / (TP + FN)

## 5. F1-Score

F1-score is the harmonic mean of precision and recall.

Formula:

F1 = 2 * Precision * Recall / (Precision + Recall)

F1-score was used for model selection because it
balances precision and recall.

## 6. Why Accuracy Can Be Misleading

An imbalanced dataset contains unequal numbers
of records in different classes.

For example, if 95 customers are non-defaulters
and 5 are defaulters, a model predicting everyone
as a non-defaulter achieves 95% accuracy.

However, its recall for defaulters is 0%.

Therefore, accuracy alone is insufficient.
Precision, recall and F1-score should also be considered.

## 7. ROC Curve and AUC

ROC stands for Receiver Operating Characteristic.

The ROC curve compares the True Positive Rate
and False Positive Rate across different thresholds.

AUC stands for Area Under the Curve.

A higher AUC generally indicates a better ability
to distinguish between the two classes.

ROC curves were plotted for:

- Logistic Regression
- Random Forest
- XGBoost

![ROC Curves](roc_curves.png)

## 8. Decision Threshold

A decision threshold converts predicted probabilities
into classification labels.

The default threshold is generally 0.5.

Reducing the threshold generally increases recall
but may reduce precision.

The objective was to achieve at least 75% recall
on the validation dataset.

Among eligible thresholds, the threshold with
the highest validation precision was selected.

Selected threshold: approximately 0.2845

The exact validation precision and recall are printed
in the threshold optimisation section of task4.py.

The selected threshold was then applied to the
unseen test dataset without further adjustment.

## 9. Hyperparameter Tuning

Hyperparameters are settings selected before
training a machine learning model.

Hyperparameter tuning searches for settings that
improve model performance.

### GridSearchCV

GridSearchCV evaluates every combination of
specified hyperparameters.

It was applied to Random Forest using:

- n_estimators: 100, 200
- max_depth: 5, 10, None
- min_samples_leaf: 1, 2, 4

Total combinations: 18

Cross-validation folds: 5

Total cross-validation fits: 90

Scoring metric: F1-score

[Grid Search Results](grid_search_results.csv)

### RandomizedSearchCV

RandomizedSearchCV evaluates a fixed number of
randomly selected hyperparameter combinations.

It was applied to XGBoost using:

- n_estimators
- max_depth
- learning_rate
- subsample
- colsample_bytree

Number of iterations: 15

Cross-validation folds: 5

Total cross-validation fits: 75

Scoring metric: F1-score

[Randomized Search Results](random_search_results.csv)

Both searches print the best hyperparameters,
best cross-validation score and execution time.

Early stopping was demonstrated separately in Task 3.
It was disabled during the standard XGBoost CV search.

## 10. GridSearchCV vs RandomizedSearchCV

| GridSearchCV | RandomizedSearchCV |
|---|---|
| Tests every specified combination | Tests selected combinations |
| Suitable for smaller search spaces | Suitable for larger search spaces |
| Exhaustive within the given grid | Limited number of trials |
| Used for Random Forest | Used for XGBoost |

## 11. Regression Metrics

### Mean Absolute Error (MAE)

MAE measures the average absolute difference
between actual and predicted values.

A lower MAE indicates smaller prediction errors.

### Root Mean Squared Error (RMSE)

RMSE is the square root of the average squared error.

It penalises large prediction errors more strongly
than MAE.

A lower RMSE indicates better performance.

### R-Squared (R2)

R-squared measures model performance relative to
predicting the mean of the evaluation target.

An R-squared value of 0.6 means the model explains
60% of the target variation in the evaluation data.

Negative R-squared means the model performs worse
than the evaluation mean benchmark.

## 12. Mean Baseline

A baseline model provides a simple reference
for evaluating machine learning models.

DummyRegressor with strategy="mean" predicts the
mean training loan amount for every customer.

Linear Regression, Ridge and Lasso were compared
against this baseline using MAE, RMSE and R-squared.

[Regression Evaluation Results](task4_regression_results.csv)

The synthetic loan amounts were generated independently
of the other original customer features. Therefore,
regression models may struggle to outperform the baseline.

## 13. Classification Model Comparison

All classifiers were evaluated using validation
accuracy, precision, recall, F1-score and ROC-AUC.

The model with the highest validation F1-score
was selected for final testing.

[Classification Results](task4_classification_results.csv)

## 14. Final Test Evaluation

The selected model was evaluated on 400 unseen
test records using the previously selected threshold.

### Best Model: Logistic Regression

| Metric | Final Test Result |
|---|---:|
| Decision Threshold | 0.2845 |
| Accuracy | 70.00% |
| Precision | 52.05% |
| Recall | 70.08% |
| F1-score | 59.73% |
| ROC-AUC | 0.7794 |

### Final Confusion Matrix

| Actual / Predicted | No Default | Default |
|---|---:|---:|
| No Default | 191 | 82 |
| Default | 38 | 89 |

### Observations

- Total test customers: 400
- Correct predictions: 280
- Incorrect predictions: 120
- True negatives: 191
- False positives: 82
- False negatives: 38
- True positives: 89

The model correctly classified 70% of test customers.

It identified 89 out of 127 actual defaulters.

The ROC-AUC of 0.7794 indicates that the model has
a useful ability to distinguish between defaulters
and non-defaulters on this synthetic dataset.

The test recall was 70.08%, which is below the
75% validation recall target.

Validation and test performance can differ because
the datasets contain different unseen records.

The threshold was not adjusted using the test set
because that would compromise the final evaluation.

[Final Test Results](final_test_results.csv)

---


# Project Structure

    week2-assessment/
    |
    |-- create_dataset.py
    |-- dataset.csv
    |-- task1.py
    |-- task2.py
    |-- task3.py
    |-- task4.py
    |
    |-- task1_results.csv
    |-- task3_results.csv
    |-- regression_coefficients.csv
    |-- customer_segments.csv
    |-- grid_search_results.csv
    |-- random_search_results.csv
    |-- task4_classification_results.csv
    |-- task4_regression_results.csv
    |-- final_test_results.csv
    |
    |-- overfitting.png
    |-- elbow_curve.png
    |-- silhouette_scores.png
    |-- roc_curves.png
    |
    |-- loan_pipeline.pkl
    |-- requirements.txt
    |-- .gitignore
    |-- README.md

---

# How to Run the Project

## Step 1 - Create Virtual Environment

    py -3.12 -m venv venv312

## Step 2 - Activate Virtual Environment

    .\venv312\Scripts\Activate.ps1

## Step 3 - Install Dependencies

    python -m pip install -r requirements.txt

## Step 4 - Generate Dataset

    python create_dataset.py

## Step 5 - Execute All Tasks

    python task1.py
    python task2.py
    python task3.py
    python task4.py

Close the graph windows when they appear to allow
the remaining program statements to execute.

---

# Key Learnings

- Understanding supervised and unsupervised learning.
- Splitting datasets without data leakage.
- Identifying overfitting and underfitting.
- Handling missing values and categorical features.
- Performing feature engineering and scaling.
- Building reusable machine learning pipelines.
- Training classification and regression models.
- Performing customer segmentation using K-Means.
- Evaluating models using appropriate metrics.
- Performing hyperparameter tuning.
- Selecting classification decision thresholds.
- Evaluating the final model on unseen test data.

---

# Limitations

The dataset is synthetic and does not represent
actual banking customers.

The regression target was generated independently
of the original predictor variables, limiting the
patterns that regression models can learn.

The final test recall did not reach 75%.

Real-world deployment would require representative
banking data, fairness evaluation, probability
calibration and further independent validation.

---

# Conclusion

This project demonstrates a complete machine learning
workflow for loan default classification, loan amount
regression and customer segmentation.

Multiple supervised and unsupervised algorithms were
implemented and evaluated using appropriate metrics.

Data preprocessing, feature engineering, pipelines,
cross-validation and hyperparameter tuning were used
to build a structured machine learning solution.

Logistic Regression was selected as the best classifier
based on validation F1-score.

The final model achieved the following results:

| Metric | Result |
|---|---:|
| Best Model | Logistic Regression |
| Decision Threshold | 0.2845 |
| Accuracy | 70.00% |
| Precision | 52.05% |
| Recall | 70.08% |
| F1-score | 59.73% |
| ROC-AUC | 0.7794 |

The assessment demonstrates the practical application
of machine learning concepts and the importance of
evaluating models on unseen data.
