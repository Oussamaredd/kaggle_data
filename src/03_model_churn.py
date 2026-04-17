from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE = Path(__file__).resolve().parents[1]
CLEAN = BASE / "data" / "processed" / "churn_clean.csv"

REPORT_DIR = BASE / "reports"
FIG_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

TARGET_COLUMN = "Churn"
TARGET_MAP = {"No": 0, "Yes": 1}
CLASS_NAMES = ["No Churn", "Churn"]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
VISUALIZATION_DEPTH = 3


# Charger le dataset nettoyé utilisé pour entraîner le modèle arbre de décision.
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


# Préparer séparément les variables numériques et catégorielles avant l'entraînement.
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols)
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


# Construire le pipeline complet qui prétraite les données puis entraîne l'arbre.
def build_tuned_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ))
    ])


# Construire une version plus simple de l'arbre uniquement pour une visualisation lisible.
def build_display_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            criterion="gini",
            max_depth=3,
            min_samples_split=100,
            min_samples_leaf=50,
            max_leaf_nodes=8
        ))
    ])


# Définir les hyperparamètres testés pour améliorer le modèle.
def get_param_grid() -> dict:
    return {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 5, 7, 10, None],
        "classifier__min_samples_split": [2, 10, 20, 50],
        "classifier__min_samples_leaf": [1, 5, 10, 20],
        "classifier__ccp_alpha": [0.0, 0.0005, 0.001, 0.005, 0.01]
    }


# Raccourcir les noms de variables pour rendre la figure finale plus lisible.
def shorten_feature_names(names) -> list[str]:
    short_names = []
    for name in names:
        name = name.replace("InternetService_", "Internet_")
        name = name.replace("PaymentMethod_", "Pay_")
        name = name.replace("OnlineSecurity_", "OnlineSec_")
        name = name.replace("OnlineBackup_", "OnlineBack_")
        name = name.replace("DeviceProtection_", "DeviceProt_")
        name = name.replace("TechSupport_", "TechSup_")
        name = name.replace("StreamingTV_", "StreamTV_")
        name = name.replace("StreamingMovies_", "StreamMov_")
        short_names.append(name)
    return short_names


# Sauvegarder l'arbre sous forme d'image pour expliquer les règles de décision.
def save_tree_plot(model: Pipeline, output_path: Path, max_depth: int = 3) -> None:
    clf = model.named_steps["classifier"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    feature_names = shorten_feature_names(feature_names)

    plt.figure(figsize=(24, 12), dpi=140)
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
        filled=True,
        rounded=True,
        fontsize=10,
        max_depth=max_depth,
        impurity=False,
        proportion=True,
        precision=1
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.show()
    plt.close()


# Sauvegarder l'importance des variables pour identifier les facteurs les plus liés au churn.
def save_feature_importance(model: Pipeline, output_path: Path) -> pd.Series:
    clf = model.named_steps["classifier"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    importance = pd.Series(
        clf.feature_importances_,
        index=feature_names,
        name="importance"
    ).sort_values(ascending=False)

    importance.to_csv(output_path, header=True)
    return importance


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Charger les données churn déjà nettoyées.
    df = load_data(CLEAN)

    # 2) Séparer les variables explicatives (X) et la cible churn (y).
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].map(TARGET_MAP)

    # 3) Découper les données en apprentissage et test pour évaluer le modèle sur des données non vues.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 4) Construire le pipeline de prétraitement + modèle.
    preprocessor_tuned = build_preprocessor(X_train)
    tuned_pipeline = build_tuned_pipeline(preprocessor_tuned)

    # 5) Utiliser une validation croisée stratifiée pour comparer plusieurs réglages de l'arbre.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    grid = GridSearchCV(
        estimator=tuned_pipeline,
        param_grid=get_param_grid(),
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    # 6) Entraîner les différentes versions du modèle sur le jeu d'apprentissage.
    grid.fit(X_train, y_train)

    # 7) Faire les prédictions sur le jeu de test pour mesurer la performance réelle.
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # 8) Calculer les métriques principales utilisées dans le projet.
    metrics = {
        "best_params": grid.best_params_,
        "best_cv_f1": float(grid.best_score_),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred)),
        "test_recall": float(recall_score(y_test, y_pred)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "test_roc_auc": float(roc_auc_score(y_test, y_prob))
    }

    print("=== Tuned Decision Tree Classifier ===\n")
    print("Best parameters:")
    print(grid.best_params_)

    print("\nTest metrics:")
    for key, value in metrics.items():
        if key != "best_params":
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # 9) Sauvegarder les résultats pour les comparer avec les autres modèles.
    with open(REPORT_DIR / "churn_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    importance = save_feature_importance(
        model=best_model,
        output_path=TABLE_DIR / "feature_importance.csv"
    )

    print("\nTop 15 Feature Importances:")
    print(importance.head(15))

    # 10) Générer un arbre plus compact pour l'expliquer facilement dans la présentation.
    preprocessor_display = build_preprocessor(X_train)
    display_pipeline = build_display_pipeline(preprocessor_display)
    display_pipeline.fit(X_train, y_train)

    save_tree_plot(
        model=display_pipeline,
        output_path=FIG_DIR / "decision_tree_clean.png",
        max_depth=VISUALIZATION_DEPTH
    )


if __name__ == "__main__":
    main()
