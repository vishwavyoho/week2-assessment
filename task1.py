import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# 1. Load dataset

df = pd.read_csv("dataset.csv")

print("Dataset Shape:", df.shape)

print("\nClass Balance:")
print(df["default"].value_counts())


# 2. Select features and target

features = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "existing_loans"
]

X = df[features]
y = df["default"]


# 3. Train, Validation and Test Split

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

print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)


# 4. Handle missing values

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)
X_val_imp = imputer.transform(X_val)


# 5. Overfitting Experiment

depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train_imp, y_train)

    train_pred = model.predict(X_train_imp)
    val_pred = model.predict(X_val_imp)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    print(
        f"Depth {depth}: "
        f"Train = {train_acc:.4f}, "
        f"Validation = {val_acc:.4f}"
    )


# 6. Results Table

results = pd.DataFrame({
    "Depth": [str(d) for d in depths],
    "Train Accuracy": train_scores,
    "Validation Accuracy": val_scores
})

print("\nOverfitting Results:")
print(results)

results.to_csv("task1_results.csv", index=False)


# 7. Plot Overfitting

labels = [str(d) for d in depths]

plt.figure(figsize=(8, 5))

plt.plot(
    labels, train_scores,
    marker="o", label="Training Accuracy"
)

plt.plot(
    labels, val_scores,
    marker="s", label="Validation Accuracy"
)

plt.xlabel("Maximum Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Overfitting")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("overfitting.png")
plt.show()


# 8. Cross-Validation

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nCross-Validation Scores:", cv_scores)

print(
    f"CV: {cv_scores.mean():.4f} "
    f"+/- {cv_scores.std():.4f}"
)


# 9. Data Leakage - Wrong Method
# Use only development data to protect the final test set

X_dev = pd.concat([X_train, X_val])

wrong_imputer = SimpleImputer(strategy="median")
wrong_scaler = StandardScaler()

# Incorrect: fit preprocessing before splitting

X_wrong = wrong_imputer.fit_transform(X_dev)
X_wrong = wrong_scaler.fit_transform(X_wrong)

X_train_wrong = X_wrong[:len(X_train)]
X_val_wrong = X_wrong[len(X_train):]

wrong_model = LogisticRegression(max_iter=1000)

wrong_model.fit(X_train_wrong, y_train)

wrong_pred = wrong_model.predict(X_val_wrong)

print("\nWrong Method Accuracy:",
      accuracy_score(y_val, wrong_pred))


# 10. Data Leakage - Correct Method

correct_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

correct_pipeline.fit(X_train, y_train)

correct_pred = correct_pipeline.predict(X_val)

print("Correct Method Accuracy:",
      accuracy_score(y_val, correct_pred))


print("\nTask 1 Completed Successfully!")
