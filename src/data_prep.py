"""Step 2 - Data preparation: clean, split and save train/test sets."""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/tourism.csv"
OUT_DIR = "prepared_data"
TARGET = "ProdTaken"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Unnecessary columns: row index artifact and identifier
    df = df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns])
    df = df.drop_duplicates()

    # Strip whitespace in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Fix inconsistent labels
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
    return df


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {df.shape} from {DATA_PATH}")
    df = clean(df)
    print(f"After cleaning: {df.shape}")

    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(f"{OUT_DIR}/train.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(f"{OUT_DIR}/test.csv", index=False)
    print(f"Saved train ({len(X_train)}) and test ({len(X_test)}) to {OUT_DIR}/")


if __name__ == "__main__":
    main()
