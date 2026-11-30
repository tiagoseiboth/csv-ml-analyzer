"""Machine learning preprocessing, model comparison, evaluation, and prediction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TaskType = Literal["regression", "classification"]


@dataclass(frozen=True)
class ModelComparisonEntry:
    """Cross-validation performance summary for a candidate estimator."""

    model_name: str
    cv_metric: str
    cv_mean: float
    cv_std: float


@dataclass
class TrainingResult:
    """Trained pipeline, evaluation metrics, and diagnostic arrays."""

    task_type: TaskType
    target: str
    feature_columns: list[str]
    best_model_name: str
    cv_comparisons: list[ModelComparisonEntry]
    test_metrics: dict[str, float]
    pipeline: Pipeline
    y_test: np.ndarray
    y_pred: np.ndarray

    def summary_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "target": self.target,
            "feature_columns": self.feature_columns,
            "best_model_name": self.best_model_name,
            "cv_comparisons": [asdict(item) for item in self.cv_comparisons],
            "test_metrics": self.test_metrics,
        }


def infer_task_type(target_series: pd.Series) -> TaskType:
    """Infer whether target represents regression or classification."""
    if not pd.api.types.is_numeric_dtype(target_series) or pd.api.types.is_bool_dtype(target_series):
        return "classification"
    n_unique = int(target_series.nunique(dropna=True))
    if n_unique <= 10 and np.allclose(target_series.dropna().to_numpy() % 1, 0):
        return "classification"
    return "regression"


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        numeric_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipe, numeric_features))

    if categorical_features:
        categorical_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipe, categorical_features))

    if not transformers:
        raise ValueError("Nenhuma coluna de feature valida encontrada para treinamento.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_and_evaluate(
    df: pd.DataFrame,
    target: str,
    task_type: TaskType | Literal["auto"] = "auto",
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = 42,
    model_output_path: str | Path | None = None,
) -> TrainingResult:
    """Split data, compare candidate pipelines via CV, fit the best model, and evaluate."""
    if target not in df.columns:
        raise KeyError(f"Coluna alvo '{target}' nao encontrada no DataFrame.")

    clean_df = df.dropna(subset=[target]).copy()
    if len(clean_df) < 15:
        raise ValueError(f"Dados insuficientes apos remover NaNs no alvo: {len(clean_df)} linhas.")

    X = clean_df.drop(columns=[target])
    y = clean_df[target]

    resolved_task: TaskType = infer_task_type(y) if task_type == "auto" else task_type
    stratify_y = y if resolved_task == "classification" and y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=stratify_y,
        random_state=random_state,
    )

    if resolved_task == "regression":
        candidates = {
            "Ridge": Ridge(alpha=1.0),
            "RandomForestRegressor": RandomForestRegressor(n_estimators=120, random_state=random_state, n_jobs=-1),
            "GradientBoostingRegressor": GradientBoostingRegressor(random_state=random_state),
        }
        cv_metric = "neg_root_mean_squared_error"
        n_splits = min(cv_folds, len(X_train))
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    else:
        candidates = {
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
            "RandomForestClassifier": RandomForestClassifier(n_estimators=120, random_state=random_state, n_jobs=-1),
            "GradientBoostingClassifier": GradientBoostingClassifier(random_state=random_state),
        }
        cv_metric = "f1_macro"
        min_class = int(y_train.value_counts().min())
        n_splits = max(2, min(cv_folds, min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    comparisons: list[ModelComparisonEntry] = []
    best_name = ""
    best_score = -np.inf
    best_pipeline: Pipeline | None = None

    for name, estimator in candidates.items():
        pipe = Pipeline(
            [
                ("preprocessor", _build_preprocessor(X_train)),
                ("model", estimator),
            ]
        )
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cv_metric)
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        comparisons.append(
            ModelComparisonEntry(
                model_name=name,
                cv_metric=cv_metric,
                cv_mean=mean_score,
                cv_std=std_score,
            )
        )
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)

    if resolved_task == "regression":
        y_test_arr = y_test.to_numpy(dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        test_metrics = {
            "rmse": float(root_mean_squared_error(y_test_arr, y_pred_arr)),
            "mae": float(mean_absolute_error(y_test_arr, y_pred_arr)),
            "r2": float(r2_score(y_test_arr, y_pred_arr)),
        }
    else:
        y_test_arr = y_test.to_numpy()
        y_pred_arr = np.asarray(y_pred)
        test_metrics = {
            "accuracy": float(accuracy_score(y_test_arr, y_pred_arr)),
            "f1_macro": float(f1_score(y_test_arr, y_pred_arr, average="macro")),
        }

    if model_output_path is not None:
        out_path = Path(model_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": best_pipeline,
                "target": target,
                "task_type": resolved_task,
                "feature_columns": list(X.columns),
            },
            out_path,
        )

    comparisons.sort(key=lambda item: item.cv_mean, reverse=True)
    return TrainingResult(
        task_type=resolved_task,
        target=target,
        feature_columns=list(X.columns),
        best_model_name=best_name,
        cv_comparisons=comparisons,
        test_metrics=test_metrics,
        pipeline=best_pipeline,
        y_test=y_test_arr,
        y_pred=y_pred_arr,
    )


def predict_dataframe(pipeline: Pipeline, df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Run predictions on new records using the trained pipeline."""
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Colunas de feature ausentes nos dados de previsao: {missing}")

    result = df.copy()
    result["prediction"] = pipeline.predict(df[feature_columns])
    return result
