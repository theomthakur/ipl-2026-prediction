from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def evaluate_probs(y_true: pd.Series, y_prob: np.ndarray) -> Dict[str, float]:
    clipped = np.clip(y_prob, 1e-6, 1 - 1e-6)
    y_pred = (clipped >= 0.5).astype(int)

    has_both = int(pd.Series(y_true).nunique()) == 2
    auc = float(roc_auc_score(y_true, clipped)) if has_both else float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": auc,
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
    }


def clean_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    cleaned = df.copy()
    subset = cleaned[feature_cols].replace([np.inf, -np.inf], np.nan)
    medians = subset.median(numeric_only=True)
    cleaned.loc[:, feature_cols] = subset.fillna(medians)
    return cleaned


def make_walk_forward_folds(train_df: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
    data = train_df.reset_index(drop=True)
    seasons = sorted(data["season"].unique().tolist())
    folds: List[Tuple[np.ndarray, np.ndarray]] = []

    if len(seasons) >= 5:
        for i in range(3, len(seasons)):
            train_seasons = seasons[:i]
            val_season = seasons[i]
            tr_idx = data.index[data["season"].isin(train_seasons)].to_numpy()
            va_idx = data.index[data["season"] == val_season].to_numpy()

            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue

            y_tr = data.loc[tr_idx, "team_a_win"]
            y_va = data.loc[va_idx, "team_a_win"]
            if y_tr.nunique() < 2 or y_va.nunique() < 2:
                continue
            folds.append((tr_idx, va_idx))

    return folds


def make_model(method: str, params: Dict) -> object:
    if method == "random_forest":
        return RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            **params,
        )

    if method == "extra_trees":
        return ExtraTreesClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            **params,
        )

    if method == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=42, **params)

    if method == "gradient_boosting":
        return GradientBoostingClassifier(random_state=42, **params)

    if method == "logistic_regression":
        return Pipeline(
            steps=[
                (
                    "clip",
                    FunctionTransformer(
                        func=lambda x: np.clip(x, -20.0, 20.0),
                        validate=False,
                    ),
                ),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="liblinear",
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=42,
                        **params,
                    ),
                ),
            ]
        )

    if method == "gaussian_nb":
        return Pipeline(
            steps=[
                (
                    "clip",
                    FunctionTransformer(
                        func=lambda x: np.clip(x, -20.0, 20.0),
                        validate=False,
                    ),
                ),
                ("scaler", StandardScaler()),
                ("clf", GaussianNB(**params)),
            ]
        )

    raise ValueError(f"Unknown method: {method}")


def method_search_space() -> Dict[str, List[Dict]]:
    return {
        "random_forest": [
            {"n_estimators": 500, "max_depth": 10, "min_samples_leaf": 2, "min_samples_split": 5},
            {"n_estimators": 800, "max_depth": 12, "min_samples_leaf": 2, "min_samples_split": 4},
            {"n_estimators": 900, "max_depth": 14, "min_samples_leaf": 1, "min_samples_split": 4},
        ],
        "extra_trees": [
            {"n_estimators": 700, "max_depth": 10, "min_samples_leaf": 2, "min_samples_split": 5},
            {"n_estimators": 1000, "max_depth": 12, "min_samples_leaf": 2, "min_samples_split": 4},
            {"n_estimators": 1200, "max_depth": 14, "min_samples_leaf": 1, "min_samples_split": 4},
        ],
        "hist_gradient_boosting": [
            {"learning_rate": 0.03, "max_depth": 5, "max_iter": 400, "min_samples_leaf": 15, "l2_regularization": 0.05},
            {"learning_rate": 0.05, "max_depth": 6, "max_iter": 500, "min_samples_leaf": 20, "l2_regularization": 0.1},
            {"learning_rate": 0.07, "max_depth": 6, "max_iter": 600, "min_samples_leaf": 25, "l2_regularization": 0.1},
        ],
        "gradient_boosting": [
            {"n_estimators": 250, "learning_rate": 0.03, "max_depth": 3, "subsample": 0.9},
            {"n_estimators": 300, "learning_rate": 0.04, "max_depth": 3, "subsample": 0.9},
            {"n_estimators": 350, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.85},
        ],
        "logistic_regression": [
            {"C": 0.1},
            {"C": 0.2},
            {"C": 0.4},
        ],
        "gaussian_nb": [
            {"var_smoothing": 1e-9},
            {"var_smoothing": 1e-8},
            {"var_smoothing": 1e-7},
        ],
    }


def tune_method(
    method: str,
    param_grid: List[Dict],
    train_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict, float]:
    data = train_df.reset_index(drop=True)
    X = data[feature_cols]
    y = data["team_a_win"]

    folds = make_walk_forward_folds(data)
    if len(folds) == 0:
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        folds = [(tr_idx, va_idx) for tr_idx, va_idx in skf.split(X, y)]

    best_params = param_grid[0]
    best_loss = float("inf")

    for params in param_grid:
        fold_losses: List[float] = []
        for tr_idx, va_idx in folds:
            X_tr = X.iloc[tr_idx]
            y_tr = y.iloc[tr_idx]
            X_va = X.iloc[va_idx]
            y_va = y.iloc[va_idx]

            model = make_model(method, params)
            model.fit(X_tr, y_tr)
            probs = model.predict_proba(X_va)[:, 1]
            loss = float(log_loss(y_va, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
            fold_losses.append(loss)

        avg_loss = float(np.mean(fold_losses))
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_params = params

    return best_params, best_loss


def weight_search(proba_list: List[np.ndarray], y_true: pd.Series) -> Tuple[List[float], np.ndarray, float]:
    if len(proba_list) == 1:
        probs = proba_list[0]
        loss = float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
        return [1.0], probs, loss

    grid = np.arange(0.0, 1.01, 0.05)
    best_loss = float("inf")
    best_weights: List[float] = []
    best_probs = proba_list[0]

    if len(proba_list) == 2:
        for w0 in grid:
            w1 = 1.0 - w0
            probs = w0 * proba_list[0] + w1 * proba_list[1]
            loss = float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
            if loss < best_loss:
                best_loss = loss
                best_weights = [float(w0), float(w1)]
                best_probs = probs
        return best_weights, best_probs, best_loss

    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1
            if w2 < 0:
                continue
            probs = w0 * proba_list[0] + w1 * proba_list[1] + w2 * proba_list[2]
            loss = float(log_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
            if loss < best_loss:
                best_loss = loss
                best_weights = [float(w0), float(w1), float(w2)]
                best_probs = probs

    return best_weights, best_probs, best_loss


def split_by_latest_seasons(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    seasons = sorted(df["season"].unique().tolist())
    if len(seasons) >= 3:
        test_season = seasons[-1]
        val_season = seasons[-2]
        train_df = df[df["season"] < val_season].copy()
        val_df = df[df["season"] == val_season].copy()
        test_df = df[df["season"] == test_season].copy()

        if len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0:
            return train_df, val_df, test_df, "season_holdout"

    # Fallback to deterministic splits if seasons are insufficient.
    ordered = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    n = len(ordered)
    train_end = int(0.60 * n)
    val_end = int(0.80 * n)
    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df, "ordered_60_20_20"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "ipl_matches_real_features_2008_2025.csv"
    model_path = root / "models" / "match_outcome_model.joblib"
    metrics_path = root / "outputs" / "model_metrics.json"
    comparison_path = root / "outputs" / "model_method_comparison.json"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing dataset at {data_path}. Run src/data/prepare_real_ipl_data.py first."
        )

    df = pd.read_csv(data_path)
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)

    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    df = clean_features(df, feature_cols)

    train_df, val_df, test_df, split_strategy = split_by_latest_seasons(df)

    X_train = train_df[feature_cols]
    y_train = train_df["team_a_win"]
    X_val = val_df[feature_cols]
    y_val = val_df["team_a_win"]
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    X_test = test_df[feature_cols]
    y_test = test_df["team_a_win"]

    search_space = method_search_space()
    tuned_params: Dict[str, Dict] = {}
    cv_losses: Dict[str, float] = {}

    for method, grid in search_space.items():
        best_params, best_cv_loss = tune_method(method, grid, train_df, feature_cols)
        tuned_params[method] = best_params
        cv_losses[method] = best_cv_loss

    val_models: Dict[str, object] = {}
    method_results: Dict[str, Dict[str, float]] = {}

    for method, params in tuned_params.items():
        model = make_model(method, params)
        model.fit(X_train, y_train)
        val_models[method] = model

        val_probs = model.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_probs(y_val, val_probs)
        method_results[method] = {
            "cv_log_loss": float(cv_losses[method]),
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_log_loss": val_metrics["log_loss"],
        }

    ranked = sorted(method_results.items(), key=lambda x: x[1]["val_log_loss"])
    top_model_names = [name for name, _ in ranked[:3]]

    val_prob_list = [val_models[name].predict_proba(X_val)[:, 1] for name in top_model_names]
    ensemble_weights, ensemble_val_probs, ensemble_val_loss = weight_search(val_prob_list, y_val)
    ensemble_val_metrics = evaluate_probs(y_val, ensemble_val_probs)

    final_models: Dict[str, object] = {}
    for method, params in tuned_params.items():
        fitted = make_model(method, params)
        fitted.fit(X_train_val, y_train_val)
        final_models[method] = fitted

        test_probs = fitted.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_probs(y_test, test_probs)
        method_results[method].update(
            {
                "test_accuracy": test_metrics["accuracy"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_log_loss": test_metrics["log_loss"],
            }
        )

    ensemble_test_probs = np.zeros(len(X_test), dtype=float)
    for w, method in zip(ensemble_weights, top_model_names):
        ensemble_test_probs += float(w) * final_models[method].predict_proba(X_test)[:, 1]
    ensemble_test_metrics = evaluate_probs(y_test, ensemble_test_probs)

    method_results["weighted_ensemble"] = {
        "cv_log_loss": float(np.mean([cv_losses[m] for m in top_model_names])),
        "val_accuracy": ensemble_val_metrics["accuracy"],
        "val_roc_auc": ensemble_val_metrics["roc_auc"],
        "val_log_loss": ensemble_val_loss,
        "test_accuracy": ensemble_test_metrics["accuracy"],
        "test_roc_auc": ensemble_test_metrics["roc_auc"],
        "test_log_loss": ensemble_test_metrics["log_loss"],
    }

    best_single_model = min(
        (m for m in method_results if m != "weighted_ensemble"),
        key=lambda m: method_results[m]["val_log_loss"],
    )

    payload = {
        "model_type": "weighted_ensemble",
        "models": {name: final_models[name] for name in top_model_names},
        "ensemble_order": top_model_names,
        "ensemble_weights": ensemble_weights,
        "best_single_model": best_single_model,
        "feature_cols": feature_cols,
    }

    metrics = {
        "accuracy": float(ensemble_test_metrics["accuracy"]),
        "roc_auc": float(ensemble_test_metrics["roc_auc"]),
        "log_loss": float(ensemble_test_metrics["log_loss"]),
        "n_samples": int(len(df)),
        "n_features": int(len(feature_cols)),
        "class_balance_team_a_win": float(np.mean(df["team_a_win"])),
        "split": {
            "strategy": split_strategy,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_seasons": sorted([int(x) for x in train_df["season"].unique().tolist()]),
            "val_seasons": sorted([int(x) for x in val_df["season"].unique().tolist()]),
            "test_seasons": sorted([int(x) for x in test_df["season"].unique().tolist()]),
        },
        "selected_methods": top_model_names,
        "selected_weights": ensemble_weights,
        "best_single_model": best_single_model,
        "tuned_params": tuned_params,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(payload, model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(method_results, f, indent=2)

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved method comparison to: {comparison_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
