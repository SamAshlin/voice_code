
import pandas as pd

DATA_PATH = "intent_ml/data/intents.csv"

df = pd.read_csv(DATA_PATH)

print("TOTAL EXAMPLES:", len(df))

# 1. Check columns
required_columns = [
    "example_id",
    "text",
    "label",
    "group_id"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# 2. Check missing values
print("\nMissing values:")
print(df[required_columns].isnull().sum())

# 3. Check duplicate IDs
print("\nDuplicate example IDs:")
print(df["example_id"].duplicated().sum())

# 4. Check duplicate texts
print("\nDuplicate texts:")
print(df["text"].str.strip().str.lower().duplicated().sum())

# 5. Check label distribution
print("\nLabel distribution:")
print(df["label"].value_counts())

# 6. Check number of groups
print("\nTotal groups:", df["group_id"].nunique())

# 7. Check examples per group
print("\nGroup sizes:")
print(df.groupby("group_id").size().describe())

# 8. Check allowed labels
allowed_labels = {
    "IMPLEMENTATION",
    "PROBLEM_LEVEL",
    "EXPLANATION",
    "AMBIGUOUS"
}

invalid_labels = set(df["label"].unique()) - allowed_labels

if invalid_labels:
    raise ValueError(f"Invalid labels: {invalid_labels}")

# 9. Check empty text and group IDs
if (df["text"].astype(str).str.strip() == "").any():
    raise ValueError("Empty text found")

if (df["group_id"].astype(str).str.strip() == "").any():
    raise ValueError("Empty group_id found")

print("\nDataset validation completed.")
