"""Step 1 - Data registration: validate the raw dataset and print a summary."""
import sys
import pandas as pd

DATA_PATH = "data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main():
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        print(f"VALIDATION FAILED - missing columns: {missing}")
        sys.exit(1)
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    print("VALIDATION PASSED - all expected columns are present.")
    if extra:
        print(f"Extra columns (handled in data prep): {extra}")
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nData types:\n", df.dtypes.to_string())
    print("\nMissing values per column:\n", df.isna().sum().to_string())
    print("\nTarget distribution (ProdTaken):\n",
          df["ProdTaken"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
