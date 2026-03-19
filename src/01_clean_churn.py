from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = BASE / "data" / "processed" / "churn_clean.csv"

DROP_COLUMNS = ["customerID"]
NUMERIC_TO_COERCE = ["TotalCharges"]


def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", " "])
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    cols_to_drop = [col for col in DROP_COLUMNS if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    for col in NUMERIC_TO_COERCE:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(RAW)
    df_clean = clean_data(df)

    print("Missing values after cleaning:")
    missing = df_clean.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing if not missing.empty else "No missing values found.")

    df_clean.to_csv(OUT, index=False)

    print(f"\nSaved cleaned file to: {OUT}")
    print(f"Clean shape: {df_clean.shape}")


if __name__ == "__main__":
    main()