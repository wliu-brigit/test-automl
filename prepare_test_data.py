"""Prepare Titanic dataset for AutoML testing.

Classic binary classification: predict survival.
Mixed feature types, missing values, categorical features.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Fetch Titanic from OpenML
print("Fetching Titanic dataset from OpenML...")
data = fetch_openml("titanic", version=1, as_frame=True, parser="auto")

df = data.frame
print(f"Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# Keep richer feature set including Name and Cabin
keep_cols = ["pclass", "name", "sex", "age", "sibsp", "parch", "fare", "cabin", "embarked", "survived"]
df = df[keep_cols].copy()

# survived is the target (already 0/1)
df["survived"] = df["survived"].astype(int)

print(f"After feature selection: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Target distribution:\n{df['survived'].value_counts()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDtypes:\n{df.dtypes}")

# Train/test split with fixed seed for reproducibility
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["survived"])

print(f"\nTrain: {len(train_df)} rows")
print(f"Test: {len(test_df)} rows")

# Save as parquet
out_dir = Path("user_data")
out_dir.mkdir(exist_ok=True)

train_df.to_parquet(out_dir / "train.parquet", index=False)
test_df.to_parquet(out_dir / "test.parquet", index=False)

print(f"\nSaved to {out_dir}/train.parquet and {out_dir}/test.parquet")
