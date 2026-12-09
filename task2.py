import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# 1. Load dataset

df = pd.read_csv("dataset.csv")

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# 2. Features and target

X = df.drop(columns=["customer_id", "default"])
y = df["default"]


# 3. Split dataset (60/20/20)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)


# 4. Identify column types

numeric_cols = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "existing_loans"
]

categorical_cols = [
    "gender",
    "employment_type",
    "loan_purpose"
]

ordinal_cols = ["education"]


# 5. Median Imputation

median_imputer = SimpleImputer(strategy="median")

median_data = median_imputer.fit_transform(
    X_train[numeric_cols]
)

print("\nMedian Imputation:")
print(median_data[:5])


# 6. Most Frequent Imputation

mode_imputer = SimpleImputer(
    strategy="most_frequent"
)

mode_data = mode_imputer.fit_transform(
    X_train[categorical_cols]
)

print("\nMost Frequent Imputation:")
print(mode_data[:5])


# 7. KNN Imputation

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("imputer", KNNImputer(n_neighbors=5))
])

knn_data = knn_pipeline.fit_transform(
    X_train[numeric_cols]
)

print("\nKNN Imputation:")
print(knn_data[:5])


# 8. Feature Engineering

def create_features(data):

    data = data.copy()

    date = pd.to_datetime(
        data["application_date"],
        errors="coerce"
    )

    # Date decomposition

    data["application_year"] = date.dt.year
    data["application_month"] = date.dt.month
    data["application_day"] = date.dt.day

    # Income to loan ratio

    data["income_loan_ratio"] = (
        data["income"] /
        data["loan_amount"].replace(0, np.nan)
    )

    # Log transformation

    data["log_loan_amount"] = np.log1p(
        data["loan_amount"]
    )

    return data.drop(columns=["application_date"])


engineered_data = create_features(X_train)

print("\nEngineered Features:")

print(engineered_data[[
    "application_year",
    "application_month",
    "application_day",
    "income_loan_ratio",
    "log_loan_amount"
]].head())


# 9. Updated numeric columns

numeric_features = numeric_cols + [
    "application_year",
    "application_month",
    "application_day",
    "income_loan_ratio",
    "log_loan_amount"
]


# 10. Numeric Pipeline

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 11. Categorical Pipeline

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])


# 12. Ordinal Pipeline

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OrdinalEncoder(
        categories=[["School", "UG", "PG", "PhD"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])


# 13. ColumnTransformer

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_cols),
    ("ordinal", ordinal_pipeline, ordinal_cols)
])


# 14. Complete Pipeline

pipeline = Pipeline([
    ("features", FunctionTransformer(
        create_features,
        validate=False
    )),
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])


# 15. Cross-validation

cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nCross Validation Scores:", cv_scores)

print("Pipeline CV Accuracy:",
      round(cv_scores.mean(), 4))


# 16. Train model

pipeline.fit(X_train, y_train)

val_predictions = pipeline.predict(X_val)

print("\nValidation Accuracy:",
      accuracy_score(y_val, val_predictions))


# 17. Save pipeline

joblib.dump(pipeline, "loan_pipeline.pkl")

print("\nPipeline saved successfully!")


# 18. Load pipeline

loaded_pipeline = joblib.load("loan_pipeline.pkl")

print("Pipeline loaded successfully!")


# 19. Three new customers

new_customers = pd.DataFrame({
    "age": [25, 45, 32],
    "income": [35000, 100000, 25000],
    "loan_amount": [300000, 100000, 500000],
    "credit_score": [720, 800, 350],
    "employment_years": [3, 15, 1],
    "existing_loans": [1, 0, 4],

    "gender": ["Male", "Female", "Male"],

    "employment_type": [
        "Salaried",
        "Self-employed",
        "Unemployed"
    ],

    "education": ["UG", "PG", "School"],

    "loan_purpose": [
        "Personal",
        "Home",
        "Business"
    ],

    "application_date": [
        "2026-01-10",
        "2026-02-15",
        "2026-03-20"
    ]
})


# 20. Predictions

predictions = loaded_pipeline.predict(new_customers)

print("\nPredictions for 3 new rows:")
print(predictions)

probabilities = loaded_pipeline.predict_proba(
    new_customers
)

for i, prediction in enumerate(predictions):

    status = "Default" if prediction == 1 else "No Default"

    print(
        f"Customer {i + 1}: {status} | "
        f"Probability: {probabilities[i][1]:.2%}"
    )

print("\nTask 2 Completed Successfully!")

