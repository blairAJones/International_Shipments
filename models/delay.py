"""
Delay prediction models.

Predicts shipping delay (days) using Random Forest and XGBoost.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split, cross_val_score, KFold, RandomizedSearchCV
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import time
from typing import Optional, Dict, List, Tuple, Any
import joblib


def prepare_delay_data(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    target_col: str = "delay_days",
    min_date: Optional[str] = None,
    delay_bounds: Tuple[int, int] = (-30, 30),
    test_size: float = 0.2,
    random_state: int = 1216
) -> Dict:
    """
    Prepare data for delay prediction.
    
    Args:
        df: Input DataFrame
        feature_cols: Feature columns to use (auto-selected if None)
        target_col: Target column name
        min_date: Minimum date to include (e.g., "2022-07-01")
        delay_bounds: (min, max) delay days to include
        test_size: Test set proportion
        random_state: Random seed
        
    Returns:
        Dict with X_train, X_test, y_train, y_test, feature_names
    """
    df = df.copy()
    
    # Filter by date if specified
    if min_date is not None:
        df["Arrival Date"] = pd.to_datetime(df["Arrival Date"], errors="coerce")
        min_dt = pd.to_datetime(min_date)
        df = df[df["Arrival Date"] >= min_dt]
        print(f"Filtered to date >= {min_date}: {len(df):,} rows")
    
    # Filter delay outliers
    if delay_bounds:
        min_delay, max_delay = delay_bounds
        df = df[(df[target_col] >= min_delay) & (df[target_col] <= max_delay)]
        print(f"After delay bounds {delay_bounds}: {len(df):,} rows")
    
    # Default feature columns
    if feature_cols is None:
        feature_cols = [
            "shipping_distance", "TEU", "Weight", "arrival_month", 
            "arrival_weekday", "dept_port_volume", "arr_port_volume",
            "route_freq", "Company China Concentration", 
            "Company Scac Codes Diversity"
        ]
    
    # Filter to available columns
    available_cols = [c for c in feature_cols if c in df.columns]
    
    # Encode categoricals if present
    df_features = df[available_cols].copy()
    for col in df_features.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df_features[col] = le.fit_transform(df_features[col].astype(str))
    
    X = df_features
    y = df[target_col].values
    
    # Remove NaN
    valid_idx = ~pd.isna(y) & ~X.isna().any(axis=1)
    X = X.loc[valid_idx]
    y = y[valid_idx]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")
    
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(X.columns)
    }


def rmse_scorer():
    """Create RMSE scorer for cross-validation."""
    def _rmse(y_true, y_pred):
        return -np.sqrt(mean_squared_error(y_true, y_pred))
    return make_scorer(_rmse)


def train_baseline_rf(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 100,
    cv_folds: int = 5,
    random_state: int = 1216,
    verbose: bool = True
) -> Tuple[RandomForestRegressor, Dict]:
    """
    Train baseline Random Forest with cross-validation.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_estimators: Number of trees
        cv_folds: Number of CV folds
        random_state: Random seed
        verbose: Print results
        
    Returns:
        Tuple of (fitted model, CV results dict)
    """
    kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    
    # Cross-validate
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=kfold, scoring=rmse_scorer(), n_jobs=-1
    )
    cv_rmse = -cv_scores
    
    if verbose:
        print(f"Baseline RF - {cv_folds}-Fold CV RMSE: {cv_rmse.mean():.3f} (±{cv_rmse.std():.3f})")
    
    # Fit on full training set
    model.fit(X_train, y_train)
    
    return model, {"cv_rmse_mean": cv_rmse.mean(), "cv_rmse_std": cv_rmse.std()}


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_iter: int = 20,
    cv_folds: int = 5,
    random_state: int = 1216,
    verbose: bool = True
) -> Tuple[RandomForestRegressor, Dict]:
    """
    Tune Random Forest with RandomizedSearchCV.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_iter: Number of random parameter combinations
        cv_folds: Number of CV folds
        random_state: Random seed
        verbose: Print results
        
    Returns:
        Tuple of (best model, search results)
    """
    kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    param_dist = {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", 0.5, 0.7]
    }
    
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=random_state, n_jobs=-1),
        param_dist,
        n_iter=n_iter,
        cv=kfold,
        scoring=rmse_scorer(),
        random_state=random_state,
        n_jobs=-1,
        verbose=1 if verbose else 0
    )
    
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start
    
    if verbose:
        print(f"Time: {elapsed:.1f}s")
        print(f"Best params: {search.best_params_}")
        print(f"Best CV RMSE: {-search.best_score_:.3f}")
    
    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_rmse": -search.best_score_,
        "time": elapsed
    }


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_iter: int = 20,
    cv_folds: int = 5,
    random_state: int = 1216,
    verbose: bool = True
) -> Tuple[xgb.XGBRegressor, Dict]:
    """
    Tune XGBoost with RandomizedSearchCV.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_iter: Number of random parameter combinations
        cv_folds: Number of CV folds
        random_state: Random seed
        verbose: Print results
        
    Returns:
        Tuple of (best model, search results)
    """
    kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    param_dist = {
        "n_estimators": [300, 500],
        "learning_rate": [0.01, 0.03, 0.05],
        "max_depth": [3, 5, 7],
        "min_child_weight": [1, 3, 5],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9]
    }
    
    search = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=random_state, n_jobs=-1),
        param_dist,
        n_iter=n_iter,
        cv=kfold,
        scoring=rmse_scorer(),
        random_state=random_state,
        n_jobs=-1,
        verbose=1 if verbose else 0
    )
    
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start
    
    if verbose:
        print(f"Time: {elapsed:.1f}s")
        print(f"Best params: {search.best_params_}")
        print(f"Best CV RMSE: {-search.best_score_:.3f}")
    
    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_rmse": -search.best_score_,
        "time": elapsed
    }


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str = "Model"
) -> Dict:
    """
    Evaluate model on test set.
    
    Args:
        model: Fitted model
        X_test: Test features
        y_test: Test target
        model_name: Name for reporting
        
    Returns:
        Dict with metrics
    """
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # MAPE (handle zeros)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print(f"{model_name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R²={r2:.3f}")
    
    return {
        "model_name": model_name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "predictions": y_pred
    }


def compare_models(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Compare multiple models on test set.
    
    Args:
        models: Dict of model_name -> fitted model
        X_test: Test features
        y_test: Test target
        
    Returns:
        DataFrame with comparison results
    """
    results = []
    
    for name, model in models.items():
        result = evaluate_model(model, X_test, y_test, name)
        results.append({
            "Model": name,
            "MAE": result["mae"],
            "RMSE": result["rmse"],
            "R²": result["r2"]
        })
    
    df_results = pd.DataFrame(results).sort_values("RMSE")
    print("\n" + "=" * 60)
    print(df_results.to_string(index=False))
    print("=" * 60)
    
    winner = df_results.iloc[0]
    print(f"\n🏆 Best: {winner['Model']} (RMSE={winner['RMSE']:.3f})")
    
    return df_results


def get_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: int = 20
) -> pd.DataFrame:
    """
    Get feature importance from tree-based model.
    
    Args:
        model: Fitted RF or XGBoost model
        feature_names: Feature names
        top_n: Number of top features to return
        
    Returns:
        DataFrame with feature importance
    """
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    
    return importance.head(top_n)


def save_model(model: Any, path: str):
    """Save model to disk."""
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path: str) -> Any:
    """Load model from disk."""
    return joblib.load(path)


def run_delay_prediction_pipeline(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    min_date: str = "2022-07-01",
    tune_models: bool = True,
    save_path: Optional[str] = None,
    verbose: bool = True
) -> Dict:
    """
    Run full delay prediction pipeline.
    
    Args:
        df: Input DataFrame
        feature_cols: Feature columns to use
        min_date: Minimum date filter (e.g., "2022-07-01")
        tune_models: Whether to tune hyperparameters
        save_path: Path to save best model
        verbose: Print progress
        
    Returns:
        Dict with models, results, and feature importance
    """
    # Prepare data
    data = prepare_delay_data(
        df, feature_cols=feature_cols, min_date=min_date
    )
    
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    
    models = {}
    
    # Baseline RF
    if verbose:
        print("\n" + "=" * 60)
        print("Training Baseline Random Forest")
        print("=" * 60)
    
    baseline_rf, _ = train_baseline_rf(X_train, y_train, verbose=verbose)
    models["Baseline RF"] = baseline_rf
    
    if tune_models:
        # Tuned RF
        if verbose:
            print("\n" + "=" * 60)
            print("Tuning Random Forest")
            print("=" * 60)
        
        tuned_rf, _ = tune_random_forest(X_train, y_train, verbose=verbose)
        models["Tuned RF"] = tuned_rf
        
        # Tuned XGBoost
        if verbose:
            print("\n" + "=" * 60)
            print("Tuning XGBoost")
            print("=" * 60)
        
        tuned_xgb, _ = tune_xgboost(X_train, y_train, verbose=verbose)
        models["Tuned XGB"] = tuned_xgb
    
    # Compare
    results = compare_models(models, X_test, y_test)
    
    # Feature importance for best model
    best_model_name = results.iloc[0]["Model"]
    best_model = models[best_model_name]
    importance = get_feature_importance(best_model, data["feature_names"])
    
    if verbose:
        print("\nTop Feature Importance:")
        print(importance.head(10).to_string(index=False))
    
    # Save best model
    if save_path:
        save_model(best_model, save_path)
    
    return {
        "models": models,
        "results": results,
        "feature_importance": importance,
        "data": data
    }
