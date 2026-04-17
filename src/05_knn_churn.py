from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[1]
CLEAN_DATA_PATH = BASE / "data" / "processed" / "churn_clean.csv"
REPORT_DIR = BASE / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"
METRICS_PATH = REPORT_DIR / "knn_metrics.json"
PREDICTIONS_PATH = TABLE_DIR / "knn_predictions.csv"
F1_PLOT_PATH = FIGURE_DIR / "knn_f1_vs_k.png"

TARGET_COLUMN = "Churn"
TARGET_MAP = {"No": 0, "Yes": 1}
CLASS_NAMES = ["No Churn", "Churn"]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


# Charger le dataset nettoyé utilisé pour le modèle KNN.
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


# Séparer les variables d'entrée X et la cible churn y.
def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].map(TARGET_MAP)
    return X, y


def make_onehot_encoder() -> OneHotEncoder:
    # Garder la compatibilité avec plusieurs versions de scikit-learn.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# Préparer les variables dans un format que KNN peut utiliser correctement.
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_onehot_encoder()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# Construire le pipeline complet : prétraitement puis modèle KNN.
def build_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier()),
    ])


# Définir les réglages testés pour choisir le meilleur nombre de voisins.
def build_grid_search(pipeline: Pipeline) -> GridSearchCV:
    param_grid = {
        "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
        "classifier__weights": ["uniform", "distance"],
        "classifier__metric": ["minkowski"],
        "classifier__p": [1, 2],
    }
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )


# Sauvegarder l'évolution du score F1 selon le nombre de voisins k.
def save_f1_vs_k_plot(cv_results: pd.DataFrame, output_path: Path) -> None:
    plot_df = (
        cv_results.groupby("param_classifier__n_neighbors", as_index=False)["mean_test_score"]
        .max()
        .sort_values("param_classifier__n_neighbors")
    )

    plt.figure(figsize=(7, 5), dpi=140)
    plt.plot(plot_df["param_classifier__n_neighbors"], plot_df["mean_test_score"], marker="o")
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Cross-Validated F1 Score")
    plt.title("KNN: Best CV F1 Score by k")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close()


# Faire les prédictions sur le jeu de test et calculer les métriques finales.
def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict, pd.DataFrame]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    predictions = pd.DataFrame({
        "actual": y_test.reset_index(drop=True),
        "predicted_class": y_pred,
        "predicted_probability": y_prob,
    })

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0))

    return metrics, predictions


# Sauvegarder les résultats du modèle et la figure utilisée dans la présentation.
def save_outputs(metrics: dict, predictions: pd.DataFrame, cv_results: pd.DataFrame) -> None:
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    predictions.to_csv(PREDICTIONS_PATH, index=False)
    save_f1_vs_k_plot(cv_results=cv_results, output_path=F1_PLOT_PATH)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Charger les données churn nettoyées.
    df = load_dataset(CLEAN_DATA_PATH)

    # 2) Séparer les entrées X et la cible y.
    X, y = split_features_and_target(df)

    # 3) Réserver une partie des données pour tester le modèle sur des cas non vus.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 4) Construire le pipeline complet puis lancer la recherche du meilleur réglage.
    preprocessor = build_preprocessor(X_train)
    pipeline = build_pipeline(preprocessor)
    grid_search = build_grid_search(pipeline)
    grid_search.fit(X_train, y_train)

    # 5) Évaluer le meilleur modèle obtenu sur le jeu de test.
    metrics, predictions = evaluate_model(
        model=grid_search.best_estimator_,
        X_test=X_test,
        y_test=y_test,
    )
    metrics = {
        "best_params": grid_search.best_params_,
        "best_cv_f1": float(grid_search.best_score_),
        **metrics,
    }

    # 6) Sauvegarder les métriques, les prédictions et la courbe F1 selon k.
    save_outputs(
        metrics=metrics,
        predictions=predictions,
        cv_results=pd.DataFrame(grid_search.cv_results_),
    )

    print("=== KNN Classifier ===\n")
    print("Best parameters:")
    print(grid_search.best_params_)
    print("\nMetrics:")
    for key, value in metrics.items():
        if key != "best_params":
            print(f"{key}: {value:.4f}")
    print(f"\nSaved metrics to: {METRICS_PATH}")
    print(f"Saved predictions to: {PREDICTIONS_PATH}")
    print(f"Saved F1 plot to: {F1_PLOT_PATH}")


if __name__ == "__main__":
    main()
