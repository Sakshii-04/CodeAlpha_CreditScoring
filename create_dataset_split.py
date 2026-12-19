
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "data" / "sample_credit_data.csv"
OUTPUT_DIR = BASE_DIR / "data" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("CREDIT SCORING DATASET SPLITTING")
print("=" * 55)

# Load original dataset
df = pd.read_csv(INPUT_FILE)

# Validate target column
if "DEFAULT" not in df.columns:
    raise ValueError("DEFAULT target column not found.")

if df["DEFAULT"].isnull().any():
    raise ValueError("Target column contains missing values.")

if df["DEFAULT"].nunique() != 2:
    raise ValueError("Expected two target classes.")

print("\nOriginal Dataset:", df.shape)

# Stratified 80:20 split
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["DEFAULT"]
)

# Save datasets
train_path = OUTPUT_DIR / "train_data.csv"
test_path = OUTPUT_DIR / "test_data.csv"

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)

# Display results
print("\nTRAINING DATASET")
print("Records:", len(train_df))
print(train_df["DEFAULT"].value_counts())
print("Default Rate:", round(train_df["DEFAULT"].mean() * 100, 2), "%")

print("\nTESTING DATASET")
print("Records:", len(test_df))
print(test_df["DEFAULT"].value_counts())
print("Default Rate:", round(test_df["DEFAULT"].mean() * 100, 2), "%")

# Verify split
assert len(train_df) + len(test_df) == len(df)
assert list(train_df.columns) == list(test_df.columns)

print("\nDataset splitting successful!")
print("Training file:", train_path)
print("Testing file:", test_path)
print("\nTotal records preserved:", len(df))
print("=" * 55)
