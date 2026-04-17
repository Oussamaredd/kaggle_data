from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
CLEAN = BASE / "data" / "processed" / "churn_clean.csv"

FIG_DIR = BASE / "reports" / "figures"
TARGET_COLUMN = "Churn"


# Charger le dataset nettoyé qui servira à l'exploration et aux modèles.
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


# Résumer le dataset pour comprendre sa structure et les premiers signaux liés au churn.
def print_basic_info(df: pd.DataFrame) -> None:
    print("Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(missing if not missing.empty else "No missing values found.")

    print("\nSummary stats (numeric):")
    print(df.describe(include="number").T)

    if TARGET_COLUMN in df.columns:
        churn_rate = (df[TARGET_COLUMN] == "Yes").mean() * 100
        print(f"\nChurn rate: {churn_rate:.2f}%")
        print("\nTarget counts:")
        print(df[TARGET_COLUMN].value_counts())

    if {"Contract", TARGET_COLUMN}.issubset(df.columns):
        print("\nContract vs Churn (row-normalized):")
        print(pd.crosstab(df["Contract"], df[TARGET_COLUMN], normalize="index").round(3))

    if {"tenure", TARGET_COLUMN}.issubset(df.columns):
        print("\nTenure grouped by Churn:")
        print(df.groupby(TARGET_COLUMN)["tenure"].describe().round(2))

    if {"MonthlyCharges", TARGET_COLUMN}.issubset(df.columns):
        print("\nMonthlyCharges grouped by Churn:")
        print(df.groupby(TARGET_COLUMN)["MonthlyCharges"].describe().round(2))


# Construire un tableau de bord simple pour visualiser les relations clés avec le churn.
def build_eda_dashboard(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Churn EDA Dashboard", fontsize=18, y=0.98)

    # 1) Répartition globale des clients qui churnent et de ceux qui restent.
    if TARGET_COLUMN in df.columns:
        churn_counts = df[TARGET_COLUMN].value_counts().reindex(["No", "Yes"]).fillna(0)

        ax = axes[0, 0]
        churn_counts.plot(kind="bar", ax=ax)
        ax.set_title("Churn Distribution", fontsize=13, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=0)

        for i, value in enumerate(churn_counts.values):
            ax.text(i, value + max(churn_counts.values) * 0.01, f"{int(value)}",
                    ha="center", va="bottom", fontsize=10)

    else:
        axes[0, 0].axis("off")

    # 2) Lien entre le type de contrat et le churn.
    if {"Contract", TARGET_COLUMN}.issubset(df.columns):
        contract_vs_churn = pd.crosstab(
            df["Contract"],
            df[TARGET_COLUMN],
            normalize="index"
        ).reindex(columns=["No", "Yes"], fill_value=0)

        ax = axes[0, 1]
        contract_vs_churn.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Contract vs Churn", fontsize=13, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("Proportion")
        ax.tick_params(axis="x", rotation=15)
        ax.legend(title="Churn", frameon=True)

    else:
        axes[0, 1].axis("off")

    # 3) Comparaison de l'ancienneté des clients selon le churn.
    if {"tenure", TARGET_COLUMN}.issubset(df.columns):
        ax = axes[1, 0]
        no_vals = df.loc[df[TARGET_COLUMN] == "No", "tenure"].dropna()
        yes_vals = df.loc[df[TARGET_COLUMN] == "Yes", "tenure"].dropna()

        ax.boxplot([no_vals, yes_vals], labels=["No", "Yes"], patch_artist=False)
        ax.set_title("Tenure by Churn", fontsize=13, pad=10)
        ax.set_xlabel("Churn")
        ax.set_ylabel("Tenure (months)")
        ax.grid(axis="y", alpha=0.3)

    else:
        axes[1, 0].axis("off")

    # 4) Comparaison des charges mensuelles selon le churn.
    if {"MonthlyCharges", TARGET_COLUMN}.issubset(df.columns):
        ax = axes[1, 1]
        no_vals = df.loc[df[TARGET_COLUMN] == "No", "MonthlyCharges"].dropna()
        yes_vals = df.loc[df[TARGET_COLUMN] == "Yes", "MonthlyCharges"].dropna()

        ax.boxplot([no_vals, yes_vals], labels=["No", "Yes"], patch_artist=False)
        ax.set_title("Monthly Charges by Churn", fontsize=13, pad=10)
        ax.set_xlabel("Churn")
        ax.set_ylabel("Monthly Charges")
        ax.grid(axis="y", alpha=0.3)

    else:
        axes[1, 1].axis("off")

    plt.subplots_adjust(top=0.88, hspace=0.35, wspace=0.20)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Charger les données préparées pour l'analyse exploratoire.
    df = load_data(CLEAN)

    # 2) Afficher les informations utiles pour comprendre le dataset.
    print_basic_info(df)

    # 3) Sauvegarder les visuels qui serviront à l'interprétation et à la présentation.
    build_eda_dashboard(df, FIG_DIR / "eda_dashboard.png")


if __name__ == "__main__":
    main()
