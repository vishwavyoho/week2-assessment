import pandas as pd
import numpy as np

np.random.seed(42)

n = 2000

# Create customer data
df = pd.DataFrame({
    "customer_id": np.arange(1, n + 1),
    "age": np.random.randint(21, 65, n),
    "income": np.random.randint(20000, 150000, n),

    "loan_amount": np.random.lognormal(
        mean=12, sigma=0.7, size=n
    ).astype(int),

    "credit_score": np.random.randint(300, 851, n),
    "employment_years": np.random.randint(0, 25, n),
    "existing_loans": np.random.randint(0, 5, n),

    "gender": np.random.choice(
        ["Male", "Female"], n
    ),

    "employment_type": np.random.choice(
        ["Salaried", "Self-employed", "Unemployed"], n
    ),

    "education": np.random.choice(
        ["School", "UG", "PG", "PhD"], n
    ),

    "loan_purpose": np.random.choice(
        ["Home", "Education", "Personal", "Business"], n
    ),

    "application_date": pd.to_datetime("2024-01-01")
    + pd.to_timedelta(
        np.random.randint(0, 730, n), unit="D"
    )
})

# Create loan default risk
risk = (
    -2
    + (650 - df["credit_score"]) / 150
    + df["loan_amount"] / (df["income"] * 12)
    + df["existing_loans"] * 0.3
    - df["employment_years"] * 0.05
    + (df["employment_type"] == "Unemployed") * 0.8
)

# Convert risk into probability
probability = 1 / (1 + np.exp(-risk))

# Create classification target
df["default"] = np.random.binomial(1, probability)

# Introduce missing values
for col in [
    "income",
    "credit_score",
    "employment_years",
    "employment_type",
    "education"
]:
    indices = np.random.choice(
        df.index, size=100, replace=False
    )

    df.loc[indices, col] = np.nan

# Save dataset
df.to_csv("dataset.csv", index=False)

print("Dataset created successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Balance:")
print(df["default"].value_counts())

print("\nClass Percentage:")
print(df["default"].value_counts(normalize=True) * 100)
