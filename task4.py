import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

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
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 1. Load dataset

df = pd.read_csv("dataset.csv")

X = df.drop(columns=["customer_id", "default"])
y = df["default"]


# 2. Split dataset (60/20/20)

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

    if "loan_amount" in data.columns:

        data["income_loan_ratio"] = (
            data["income"] /
            data["loan_amount"].replace(0, np.nan)
        )

        data["log_loan_amount"] = np.log1p(
            data["loan_amount"]
        )

    return data.drop(columns=["application_date"])


# 4. Column types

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


# 5. Build preprocessing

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


# 6. Build complete pipeline

def build_pipeline(model, numeric_features):

    return Pipeline([
        ("features", FunctionTransformer(
            create_features,
            validate=False
        )),
        ("preprocessor", build_preprocessor(
            numeric_features
        )),
        ("model", model)
    ])


# 7. Classification models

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
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )
}

trained_models = {}
classification_results = []


# 8. Evaluation function

def evaluate_classifier(name, model, X_data, y_data):

    predictions = model.predict(X_data)

    probabilities = model.predict_proba(X_data)[:, 1]

    accuracy = accuracy_score(y_data, predictions)

    precision = precision_score(
        y_data, predictions, zero_division=0
    )

    recall = recall_score(
        y_data, predictions, zero_division=0
    )

    f1 = f1_score(
        y_data, predictions, zero_division=0
    )

    auc = roc_auc_score(y_data, probabilities)

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_data, predictions))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": auc
    }


# 9. Train and evaluate all classifiers

print("\nCLASSIFICATION EVALUATION")

for name, model in models.items():

    pipeline = build_pipeline(model, numeric_cols)

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    result = evaluate_classifier(
        name, pipeline, X_val, y_val
    )

    classification_results.append(result)


# 10. ROC Curves for three models

plt.figure(figsize=(8, 6))

roc_models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

for name in roc_models:

    model = trained_models[name]

    probabilities = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_val, probabilities
    )

    auc = roc_auc_score(y_val, probabilities)

    plt.plot(
        fpr, tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("roc_curves.png")
plt.show()


# 11. GridSearchCV - Random Forest

print("\nRANDOM FOREST GRID SEARCH")

rf_pipeline = build_pipeline(
    RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ),
    numeric_cols
)

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

start = time.time()

grid_search.fit(X_train, y_train)

grid_time = time.time() - start

print("Best Parameters:")
print(grid_search.best_params_)

print("Best CV F1 Score:",
      grid_search.best_score_)

print("Time Taken:", round(grid_time, 2), "seconds")

pd.DataFrame(grid_search.cv_results_).to_csv(
    "grid_search_results.csv",
    index=False
)

best_rf = grid_search.best_estimator_

trained_models["Tuned Random Forest"] = best_rf

classification_results.append(
    evaluate_classifier(
        "Tuned Random Forest",
        best_rf,
        X_val,
        y_val
    )
)


# 12. RandomizedSearchCV - XGBoost

print("\nXGBOOST RANDOMIZED SEARCH")

xgb_pipeline = build_pipeline(
    XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ),
    numeric_cols
)

param_distributions = {
    "model__n_estimators": [50, 100, 200, 300],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
    "model__subsample": [0.7, 0.8, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 1.0]
}

random_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=param_distributions,
    n_iter=15,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1
)

start = time.time()

random_search.fit(X_train, y_train)

random_time = time.time() - start

print("Best Parameters:")
print(random_search.best_params_)

print("Best CV F1 Score:",
      random_search.best_score_)

print("Time Taken:", round(random_time, 2), "seconds")

pd.DataFrame(random_search.cv_results_).to_csv(
    "random_search_results.csv",
    index=False
)

best_xgb = random_search.best_estimator_

trained_models["Tuned XGBoost"] = best_xgb

classification_results.append(
    evaluate_classifier(
        "Tuned XGBoost",
        best_xgb,
        X_val,
        y_val
    )
)


# 13. Classification Results Table

results_df = pd.DataFrame(classification_results)

results_df = results_df.sort_values(
    by="F1",
    ascending=False
)

print("\nFINAL CLASSIFICATION RESULTS")

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "task4_classification_results.csv",
    index=False
)


# 14. Select best classifier using validation F1

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# 15. Decision Threshold
# Target recall >= 75%

val_probabilities = best_model.predict_proba(
    X_val
)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

valid_indices = np.where(
    recalls[:-1] >= 0.75
)[0]

# Choose highest precision among valid thresholds

best_index = valid_indices[
    np.argmax(precisions[:-1][valid_indices])
]

best_threshold = thresholds[best_index]

threshold_predictions = (
    val_probabilities >= best_threshold
).astype(int)

print("\nTHRESHOLD OPTIMIZATION")

print("Selected Threshold:",
      round(best_threshold, 4))

print("Recall:",
      recall_score(y_val, threshold_predictions))

print("Precision:",
      precision_score(
          y_val,
          threshold_predictions,
          zero_division=0
      ))

print("F1 Score:",
      f1_score(y_val, threshold_predictions))


# 16. Regression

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

regression_models = {
    "Mean Baseline": DummyRegressor(
        strategy="mean"
    ),

    "Linear Regression": LinearRegression(),

    "Ridge": Ridge(alpha=1.0),

    "Lasso": Lasso(
        alpha=1000,
        max_iter=10000
    )
}

regression_results = []

print("\nREGRESSION EVALUATION")

for name, model in regression_models.items():

    pipeline = build_pipeline(
        model,
        reg_numeric_cols
    )

    pipeline.fit(X_reg_train, y_reg_train)

    predictions = pipeline.predict(X_reg_val)

    mae = mean_absolute_error(
        y_reg_val, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_reg_val, predictions
        )
    )

    r2 = r2_score(y_reg_val, predictions)

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 4))


# 17. Regression Results Table

regression_df = pd.DataFrame(regression_results)

print("\nFINAL REGRESSION RESULTS")

print(
    regression_df.round(4).to_string(index=False)
)

regression_df.to_csv(
    "task4_regression_results.csv",
    index=False
)


# 18. FINAL TEST EVALUATION
# Test set is used only here

test_probabilities = best_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_results = {
    "Model": best_model_name,
    "Threshold": best_threshold,

    "Accuracy": accuracy_score(
        y_test, test_predictions
    ),

    "Precision": precision_score(
        y_test, test_predictions,
        zero_division=0
    ),

    "Recall": recall_score(
        y_test, test_predictions
    ),

    "F1": f1_score(
        y_test, test_predictions
    ),

    "ROC-AUC": roc_auc_score(
        y_test, test_probabilities
    )
}

print("\nFINAL TEST RESULTS")

for key, value in test_results.items():

    print(key, ":", value)

print("\nTest Confusion Matrix:")

print(confusion_matrix(
    y_test, test_predictions
))

pd.DataFrame([test_results]).to_csv(
    "final_test_results.csv",
    index=False
)

print("\nTask 4 Completed Successfully!")

