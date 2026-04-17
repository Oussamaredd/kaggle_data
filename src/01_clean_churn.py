from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = BASE / "data" / "processed" / "churn_clean.csv"

DROP_COLUMNS = ["customerID"]
NUMERIC_TO_COERCE = ["TotalCharges"]


# Charger le CSV brut et nettoyer les espaces parasites dans les valeurs texte.
def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", " "])
    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    return df


# Appliquer ici le nettoyage minimal retenu pour le projet churn.
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Retirer l'identifiant client car il ne sert pas à prédire le churn.
    cols_to_drop = [col for col in DROP_COLUMNS if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Convertir TotalCharges en numérique pour pouvoir l'analyser et l'utiliser dans les modèles.
    for col in NUMERIC_TO_COERCE:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    # 1) Charger les données brutes, puis appliquer le nettoyage.
    df = load_raw_data(RAW)
    df_clean = clean_data(df)

    # 2) Vérifier les valeurs manquantes restantes après nettoyage.
    print("Missing values after cleaning:")
    missing = df_clean.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing if not missing.empty else "No missing values found.")

    # 3) Sauvegarder la version propre utilisée par l'EDA et les modèles.
    df_clean.to_csv(OUT, index=False)

    print(f"\nSaved cleaned file to: {OUT}")
    print(f"Clean shape: {df_clean.shape}")


if __name__ == "__main__":
    main()
