"""
Cost (CIF) prediction models.

Predicts shipping cost per kg using Random Forest and XGBoost.
"""

import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from typing import Optional, Dict, List, Tuple, Any
import joblib


def prepare_cost_data(
    df: pd.DataFrame,
    target_col: str = "cost_per_kg",
    min_cif: float = 100,
    cost_per_kg_bounds: Tuple[float, float] = (15, None),
    percentile_upper: float = 0.995,
    test_size: float = 0.2,
    random_state: int = 1216
) -> Tuple[pd.DataFrame, Dict]:
    """
    Prepare data for cost prediction.
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        min_cif: Minimum CIF value to include
        cost_per_kg_bounds: (min, max) bounds, None for percentile
        percentile_upper: Upper percentile cutoff if max is None
        test_size: Test set proportion
        random_state: Random seed
        
    Returns:
        Tuple of (filtered DataFrame, stats dict)
    """
    df = df.copy()
    original_len = len(df)
    
    # Filter by minimum CIF
    if "Value in USD (CIF)" in df.columns and min_cif:
        df = df[df["Value in USD (CIF)"] > min_cif]
    
    # Compute cost_per_kg if not present
    if target_col not in df.columns:
        df[target_col] = df["Value in USD (CIF)"] / df["Weight"]
    
    # Apply bounds
    if cost_per_kg_bounds:
        min_cost, max_cost = cost_per_kg_bounds
        if min_cost:
            df = df[df[target_col] > min_cost]
        if max_cost:
            df = df[df[target_col] <= max_cost]
        elif percentile_upper:
            upper = df[target_col].quantile(percentile_upper)
            df = df[df[target_col] <= upper]
    
    # Remove problematic descriptions
    remove_words = ["worn", "unsorted", "mixed", "blanket", "weigh", "packs", "yarn", "bulldozer"]
    pattern = "|".join(remove_words)
    df = df[~df["Product Description"].str.contains(pattern, case=False, na=False)]
    
    stats = {
        "original_rows": original_len,
        "filtered_rows": len(df),
        "mean": df[target_col].mean(),
        "std": df[target_col].std(),
        "median": df[target_col].median()
    }
    
    print(f"Filtered: {original_len:,} → {len(df):,} rows")
    print(f"Target stats: mean={stats['mean']:.2f}, std={stats['std']:.2f}")
    
    return df, stats


def build_cost_features(
    df: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
    bool_cols: Optional[List[str]] = None,
    scale: bool = False
) -> Tuple[pd.DataFrame, Optional[StandardScaler]]:
    """
    Build feature matrix for cost prediction.
    
    Args:
        df: Input DataFrame
        numerical_cols: Numerical feature columns
        categorical_cols: Categorical columns to one-hot encode
        bool_cols: Boolean columns
        scale: Whether to scale numerical features
        
    Returns:
        Tuple of (feature DataFrame, scaler)
    """
    bool_cols = bool_cols or []
    
    # Filter to available columns
    num_cols = [c for c in numerical_cols if c in df.columns]
    cat_cols = [c for c in categorical_cols if c in df.columns]
    b_cols = [c for c in bool_cols if c in df.columns]
    
    X_num = df[num_cols].copy()
    X_bool = df[b_cols].astype(int) if b_cols else pd.DataFrame(index=df.index)
    X_cat = pd.get_dummies(df[cat_cols], drop_first=True) if cat_cols else pd.DataFrame(index=df.index)
    
    X = pd.concat([X_num, X_bool, X_cat], axis=1)
    
    # Handle any remaining NaN
    X = X.fillna(0)
    
    scaler = None
    if scale:
        scaler = StandardScaler()
        X[num_cols] = scaler.fit_transform(X[num_cols])
    
    return X, scaler


def train_rf_cost_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = 20,
    random_state: int = 1216
) -> RandomForestRegressor:
    """
    Train Random Forest for cost prediction.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_estimators: Number of trees
        max_depth: Maximum tree depth
        random_state: Random seed
        
    Returns:
        Fitted model
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def tune_rf_cost_model(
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
        n_iter: Number of parameter combinations
        cv_folds: CV folds
        random_state: Random seed
        verbose: Print progress
        
    Returns:
        Tuple of (best model, best params)
    """
    param_dist = {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5, 0.7]
    }
    
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=random_state, n_jobs=-1),
        param_dist,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv_folds,
        verbose=1 if verbose else 0,
        n_jobs=-1,
        random_state=random_state
    )
    
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start
    
    if verbose:
        print(f"Time: {elapsed:.1f}s")
        print(f"Best params: {search.best_params_}")
        print(f"Best CV RMSE: {-search.best_score_:.4f}")
    
    return search.best_estimator_, search.best_params_


def train_xgb_cost_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    params: Optional[Dict] = None,
    random_state: int = 1216
) -> xgb.XGBRegressor:
    """
    Train XGBoost for cost prediction.
    
    Args:
        X_train: Training features
        y_train: Training target
        params: XGBoost parameters (uses defaults if None)
        random_state: Random seed
        
    Returns:
        Fitted model
    """
    default_params = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 9,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1,
        "reg_alpha": 0,
        "random_state": random_state,
        "n_jobs": -1
    }
    
    if params:
        default_params.update(params)
    
    model = xgb.XGBRegressor(**default_params)
    model.fit(X_train, y_train)
    return model


def tune_xgb_cost_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_iter: int = 50,
    cv_folds: int = 5,
    random_state: int = 1216,
    verbose: bool = True
) -> Tuple[xgb.XGBRegressor, Dict]:
    """
    Tune XGBoost with RandomizedSearchCV.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_iter: Number of parameter combinations
        cv_folds: CV folds
        random_state: Random seed
        verbose: Print progress
        
    Returns:
        Tuple of (best model, best params)
    """
    param_dist = {
        "n_estimators": [500],
        "learning_rate": [0.01, 0.03, 0.05],
        "max_depth": [5, 7, 9],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_lambda": [1, 5],
        "reg_alpha": [0, 0.1]
    }
    
    search = RandomizedSearchCV(
        xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            tree_method="hist",
            n_jobs=-1
        ),
        param_dist,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv_folds,
        verbose=1 if verbose else 0,
        n_jobs=-1,
        random_state=random_state
    )
    
    start = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - start
    
    if verbose:
        print(f"Time: {elapsed:.1f}s")
        print(f"Best params: {search.best_params_}")
        print(f"Best CV RMSE: {-search.best_score_:.4f}")
    
    return search.best_estimator_, search.best_params_


def evaluate_cost_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str = "Model"
) -> Dict:
    """
    Evaluate cost prediction model.
    
    Args:
        model: Fitted model
        X_test: Test features
        y_test: Test target
        model_name: Name for reporting
        
    Returns:
        Dict with metrics
    """
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Adjusted R²
    n = len(y_test)
    p = X_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    # MAPE
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print(f"\n{model_name} Results:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    print(f"  Adjusted R²: {adj_r2:.4f}")
    print(f"  MAPE: {mape:.2f}%")
    
    return {
        "model_name": model_name,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "adj_r2": adj_r2,
        "mape": mape,
        "predictions": y_pred
    }


def analyze_errors_by_bucket(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    bins: List = [0, 25, 50, 100, 500]
) -> pd.DataFrame:
    """
    Analyze prediction errors by price bucket.
    
    Args:
        y_true: True values
        predictions: Dict of model_name -> predictions
        bins: Price bucket boundaries
        
    Returns:
        DataFrame with error analysis
    """
    errors = pd.DataFrame({"actual": y_true})
    
    for name, preds in predictions.items():
        errors[f"pct_err_{name}"] = np.abs(y_true - preds) / y_true * 100
    
    errors["price_bucket"] = pd.cut(errors["actual"], bins=bins)
    
    error_cols = [c for c in errors.columns if c.startswith("pct_err")]
    result = errors.groupby("price_bucket")[error_cols].mean()
    
    print("\nError by Price Bucket:")
    print(result)
    
    return result


def get_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: int = 20
) -> pd.DataFrame:
    """
    Get feature importance from model.
    
    Args:
        model: Fitted model with feature_importances_
        feature_names: Feature names
        top_n: Number of top features
        
    Returns:
        DataFrame with importance
    """
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    
    print(f"\nTop {top_n} Features:")
    print(importance.head(top_n).to_string(index=False))
    
    return importance


def save_model(model: Any, path: str):
    """Save model to disk."""
    joblib.dump(model, path)
    print(f"Saved to {path}")


def load_model(path: str) -> Any:
    """Load model from disk."""
    return joblib.load(path)


def run_cost_prediction_pipeline(
    df: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
    bool_cols: Optional[List[str]] = None,
    target_col: str = "cost_per_kg",
    tune: bool = True,
    save_path: Optional[str] = None,
    verbose: bool = True
) -> Dict:
    """
    Run full cost prediction pipeline.
    
    Args:
        df: Input DataFrame (with features already engineered)
        numerical_cols: Numerical feature columns
        categorical_cols: Categorical columns
        bool_cols: Boolean columns
        target_col: Target column
        tune: Whether to tune XGBoost
        save_path: Path to save best model
        verbose: Print progress
        
    Returns:
        Dict with models, results, importance
    """
    # Prepare data
    df_clean, stats = prepare_cost_data(df, target_col=target_col)
    
    # Build features
    X, scaler = build_cost_features(
        df_clean, numerical_cols, categorical_cols, bool_cols
    )
    y = df_clean[target_col].values
    
    # Split with stratification
    bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1216, stratify=bins
    )
    
    print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")
    
    models = {}
    results = {}
    
    # Random Forest
    if verbose:
        print("\n" + "=" * 60)
        print("RANDOM FOREST")
        print("=" * 60)
    
    if tune:
        if verbose:
            print("Tuning hyperparameters...")
        rf_model, rf_params = tune_rf_cost_model(X_train, y_train, verbose=verbose)
    else:
        rf_model = train_rf_cost_model(X_train, y_train)
    
    models["RF"] = rf_model
    results["RF"] = evaluate_cost_model(rf_model, X_test, y_test, "Random Forest")
    
    # RF Feature importance
    if verbose:
        print("\nRandom Forest Feature Importance:")
    rf_importance = get_feature_importance(rf_model, list(X.columns))
    
    # XGBoost
    if verbose:
        print("\n" + "=" * 60)
        print("XGBOOST")
        print("=" * 60)
    
    if tune:
        if verbose:
            print("Tuning hyperparameters...")
        xgb_model, xgb_params = tune_xgb_cost_model(X_train, y_train, verbose=verbose)
    else:
        xgb_model = train_xgb_cost_model(X_train, y_train)
    
    models["XGB"] = xgb_model
    results["XGB"] = evaluate_cost_model(xgb_model, X_test, y_test, "XGBoost")
    
    # XGB Feature importance
    if verbose:
        print("\nXGBoost Feature Importance:")
    xgb_importance = get_feature_importance(xgb_model, list(X.columns))
    
    # Error analysis
    if verbose:
        print("\n" + "=" * 60)
        print("ERROR ANALYSIS BY PRICE BUCKET")
        print("=" * 60)
    analyze_errors_by_bucket(
        y_test,
        {"RF": results["RF"]["predictions"], "XGB": results["XGB"]["predictions"]}
    )
    
    # Summary
    if verbose:
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        print(f"{'Model':<15} {'RMSE':<10} {'MAE':<10} {'R²':<10} {'MAPE':<10}")
        print("-" * 55)
        for name, res in results.items():
            print(f"{name:<15} {res['rmse']:<10.4f} {res['mae']:<10.4f} {res['r2']:<10.4f} {res['mape']:<10.2f}%")
        
        best_name = min(results.items(), key=lambda x: x[1]["rmse"])[0]
        print(f"\n🏆 Best model: {best_name} (RMSE={results[best_name]['rmse']:.4f})")
    
    # Save best model
    if save_path:
        best_name = min(results.items(), key=lambda x: x[1]["rmse"])[0]
        save_model(models[best_name], save_path)
    
    return {
        "models": models,
        "results": results,
        "feature_importance": {
            "RF": rf_importance,
            "XGB": xgb_importance
        },
        "scaler": scaler,
        "feature_names": list(X.columns)
    }
