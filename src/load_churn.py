from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET_COLUMN = "Churn"


# Charger le fichier brut pour comprendre sa structure avant tout prétraitement.
def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", " "])
    df.columns = df.columns.str.strip()
    return df


def main() -> None:
    # 1) Charger le dataset churn tel qu'il a été fourni.
    df = load_raw_data(RAW)

    print("Project root:", BASE)
    print("Raw file:", RAW)
    print("\nShape:", df.shape)

    # 2) Vérifier le nombre de lignes/colonnes et les noms de variables.
    print("\nColumns:")
    print(df.columns.tolist())

    # 3) Identifier les types de données pour savoir ce qui devra être converti plus tard.
    print("\nData types:")
    print(df.dtypes)

    # 4) Détecter les valeurs manquantes avant le nettoyage.
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing values:")
    print(missing if not missing.empty else "No missing values found.")

    # 5) Afficher quelques lignes pour comprendre concrètement le contenu du dataset.
    print("\nFirst 5 rows:")
    print(df.head())

    if TARGET_COLUMN in df.columns:
        # 6) Observer la distribution de la cible churn avant l'entraînement.
        print(f"\nTarget distribution ({TARGET_COLUMN}):")
        print(df[TARGET_COLUMN].value_counts(dropna=False))

        print(f"\nTarget proportions ({TARGET_COLUMN}):")
        print(df[TARGET_COLUMN].value_counts(normalize=True, dropna=False).round(4))


if __name__ == "__main__":
    main()
