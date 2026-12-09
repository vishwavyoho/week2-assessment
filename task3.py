import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    r2_score,
    silhouette_score
)
from sklearn.base import clone


# 1. Load dataset

df = pd.read_csv("dataset.csv")

X = df.drop(columns=["customer_id", "default"])
y = df["default"]


# 2. Train, Validation and Test Split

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


# 3. Feature Engineering

def create_features(data):

    data = data.copy()

    date = pd.to_datetime(
        data["application_date"],
        errors="coerce"
    )

    data["application_year"] = date.dt.year
    data["application_month"] = date.dt.month
    data["application_day"] = date.dt.day

    # Loan-related features only for classification

    if "loan_amount" in data.columns:

        data["income_loan_ratio"] = (
            data["income"] /
            data["loan_amount"].replace(0, np.nan)
        )

        data["log_loan_amount"] = np.log1p(
            data["loan_amount"]
        )

    return data.drop(columns=["application_date"])


# 4. Define column types

numeric_cols = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "existing_loans",
    "application_year",
    "application_month",
    "application_day",
    "income_loan_ratio",
    "log_loan_amount"
]

categorical_cols = [
    "gender",
    "employment_type",
    "loan_purpose"
]

ordinal_cols = ["education"]


# 5. Preprocessing

def build_preprocessor(numeric_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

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

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_cols),
        ("ordinal", ordinal_pipeline, ordinal_cols)
    ])


preprocessor = build_preprocessor(numeric_cols)


# 6. Classification models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
}

trained_models = {}
results = []

print("\nCLASSIFICATION RESULTS")

for name, model in models.items():

    pipeline = Pipeline([
        ("features", FunctionTransformer(
            create_features,
            validate=False
        )),
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    score = accuracy_score(y_val, predictions)

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Metric": "Accuracy",
        "Validation Score": score
    })

    print(f"{name}: {score:.4f}")


# 7. Random Forest OOB Score

forest = trained_models["Random Forest"]

print("\nRandom Forest OOB Score:")
print(forest.named_steps["model"].oob_score_)


# 8. XGBoost with Early Stopping

xgb_preprocessing = Pipeline([
    ("features", FunctionTransformer(
        create_features,
        validate=False
    )),
    ("preprocessor", clone(preprocessor))
])

X_train_xgb = xgb_preprocessing.fit_transform(X_train)

X_val_xgb = xgb_preprocessing.transform(X_val)

xgb_model = XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42
)

xgb_model.fit(
    X_train_xgb,
    y_train,
    eval_set=[(X_val_xgb, y_val)],
    verbose=False
)

# Combine fitted preprocessing and model

xgb_pipeline = Pipeline([
    ("preprocessing", xgb_preprocessing),
    ("model", xgb_model)
])

trained_models["XGBoost"] = xgb_pipeline

xgb_predictions = xgb_pipeline.predict(X_val)

xgb_accuracy = accuracy_score(
    y_val,
    xgb_predictions
)

results.append({
    "Model": "XGBoost",
    "Metric": "Accuracy",
    "Validation Score": xgb_accuracy
})

print("\nXGBoost Accuracy:", xgb_accuracy)

print("Best Iteration:", xgb_model.best_iteration)


# 9. Logistic Regression Probability

logistic = trained_models["Logistic Regression"]

sample = X_val.head(5)

probabilities = logistic.predict_proba(sample)

predictions = logistic.predict(sample)

probability_table = pd.DataFrame({
    "No Default Probability": probabilities[:, 0],
    "Default Probability": probabilities[:, 1],
    "Prediction": predictions
})

print("\nLogistic Regression Probabilities:")
print(probability_table.round(4))


# 10. Random Forest Feature Importance

forest_features = (
    forest.named_steps["preprocessor"]
    .get_feature_names_out()
)

forest_importance = pd.Series(
    forest.named_steps["model"].feature_importances_,
    index=forest_features
).sort_values(ascending=False)

print("\nRandom Forest Top 5 Features:")
print(forest_importance.head(5))


# 11. XGBoost Feature Importance

xgb_features = (
    xgb_preprocessing.named_steps["preprocessor"]
    .get_feature_names_out()
)

xgb_importance = pd.Series(
    xgb_model.feature_importances_,
    index=xgb_features
).sort_values(ascending=False)

print("\nXGBoost Top 5 Features:")
print(xgb_importance.head(5))


# 12. Regression

# Remove loan_amount from input features
# because it is now the target

X_reg_train = X_train.drop(columns=["loan_amount"])
X_reg_val = X_val.drop(columns=["loan_amount"])

y_reg_train = X_train["loan_amount"]
y_reg_val = X_val["loan_amount"]

reg_numeric_cols = [
    col for col in numeric_cols
    if col not in [
        "loan_amount",
        "income_loan_ratio",
        "log_loan_amount"
    ]
]

reg_preprocessor = build_preprocessor(
    reg_numeric_cols
)

regression_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1000, max_iter=10000)
}

coefficients = {}

print("\nREGRESSION RESULTS")

for name, model in regression_models.items():

    reg_pipeline = Pipeline([
        ("features", FunctionTransformer(
            create_features,
            validate=False
        )),
        ("preprocessor", clone(reg_preprocessor)),
        ("model", model)
    ])

    reg_pipeline.fit(X_reg_train, y_reg_train)

    reg_predictions = reg_pipeline.predict(X_reg_val)

    score = r2_score(y_reg_val, reg_predictions)

    results.append({
        "Model": name,
        "Metric": "R2",
        "Validation Score": score
    })

    print(f"{name} R2 Score: {score:.4f}")

    feature_names = (
        reg_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients[name] = pd.Series(
        reg_pipeline.named_steps["model"].coef_,
        index=feature_names
    )


# 13. Compare Regression Coefficients

coefficient_table = pd.DataFrame(coefficients)

print("\nRegression Coefficients:")
print(coefficient_table.round(2))

coefficient_table.to_csv(
    "regression_coefficients.csv"
)

zero_count = np.sum(
    coefficients["Lasso"] == 0
)

print("\nLasso Zero Coefficients:", zero_count)


# 14. K-Means Customer Segmentation

cluster_cols = [
    "age",
    "income",
    "credit_score"
]

cluster_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cluster_data = cluster_preprocessor.fit_transform(
    X_train[cluster_cols]
)

inertias = []
silhouette_scores = []

k_values = range(2, 9)

print("\nK-MEANS RESULTS")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(cluster_data)

    inertias.append(kmeans.inertia_)

    score = silhouette_score(
        cluster_data,
        labels
    )

    silhouette_scores.append(score)

    print(
        f"K = {k} | "
        f"Inertia = {kmeans.inertia_:.2f} | "
        f"Silhouette = {score:.4f}"
    )


# 15. Select Best K

best_k = list(k_values)[
    np.argmax(silhouette_scores)
]

print("\nBest K:", best_k)


# 16. Elbow and Silhouette Plots

plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertias,
    marker="o"
)

plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Curve")
plt.grid(True)
plt.tight_layout()

plt.savefig("elbow_curve.png")
plt.show()


plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("K-Means Silhouette Scores")
plt.grid(True)
plt.tight_layout()

plt.savefig("silhouette_scores.png")
plt.show()


# 17. Customer Segments

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

cluster_labels = final_kmeans.fit_predict(
    cluster_data
)

segment_df = X_train[cluster_cols].copy()

segment_df["cluster"] = cluster_labels

segment_summary = segment_df.groupby(
    "cluster"
).agg({
    "age": "mean",
    "income": "mean",
    "credit_score": "mean"
})

segment_summary["customers"] = (
    segment_df["cluster"].value_counts()
)

print("\nCustomer Segment Summary:")
print(segment_summary.round(2))

segment_summary.to_csv(
    "customer_segments.csv"
)


# 18. Final Results Table

results_df = pd.DataFrame(results)

print("\nFINAL MODEL RESULTS:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "task3_results.csv",
    index=False
)

print("\nTask 3 Completed Successfully!")


