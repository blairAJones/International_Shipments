"""
Feature engineering for shipping cost and delay prediction.

Includes:
- Target encoding (K-fold to prevent leakage)
- Port clustering
- Route features
- Temporal features
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Optional, List, Tuple, Dict


def safe_target_encode(
    df: pd.DataFrame,
    target_col: str,
    group_col: str,
    n_splits: int = 5,
    random_state: int = 42
) -> pd.Series:
    """
    K-Fold target encoding to prevent data leakage.
    
    For each fold, computes the mean target value from the OTHER folds
    and assigns it to the current fold.
    
    Args:
        df: DataFrame containing the data
        target_col: Name of target column
        group_col: Name of column to group by (e.g., company name)
        n_splits: Number of K-fold splits
        random_state: Random seed
        
    Returns:
        Series with encoded values
    """
    encoded = np.zeros(len(df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    for train_idx, val_idx in kf.split(df):
        # Compute means from training fold only
        fold_means = df.iloc[train_idx].groupby(group_col)[target_col].mean()
        # Apply to validation fold
        encoded[val_idx] = df[group_col].iloc[val_idx].map(fold_means)
    
    # Fill NaN with global mean
    global_mean = df[target_col].mean()
    return pd.Series(encoded, index=df.index).fillna(global_mean)


def add_target_encoding(
    df: pd.DataFrame,
    target_col: str,
    group_cols: List[str],
    n_splits: int = 5
) -> pd.DataFrame:
    """
    Add target-encoded features for multiple grouping columns.
    
    Args:
        df: Input DataFrame
        target_col: Target variable name
        group_cols: List of columns to encode
        n_splits: K-fold splits for encoding
        
    Returns:
        DataFrame with new encoded columns
    """
    df = df.copy()
    
    for col in group_cols:
        new_col = f"{col}_target_enc"
        df[new_col] = safe_target_encode(df, target_col, col, n_splits)
    
    return df


def add_frequency_encoding(
    df: pd.DataFrame,
    cols: List[str]
) -> pd.DataFrame:
    """
    Add frequency encoding for categorical columns.
    
    Args:
        df: Input DataFrame
        cols: Columns to frequency encode
        
    Returns:
        DataFrame with new frequency columns
    """
    df = df.copy()
    
    for col in cols:
        counts = df[col].value_counts()
        df[f"{col}_freq"] = df[col].map(counts)
    
    return df


def cluster_ports(
    df: pd.DataFrame,
    n_clusters: int = 15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, Dict[str, KMeans]]:
    """
    Cluster departure and arrival ports by coordinates.
    
    Args:
        df: DataFrame with port lat/long columns
        n_clusters: Number of clusters
        random_state: Random seed
        
    Returns:
        Tuple of (DataFrame with cluster IDs, dict of fitted KMeans models)
    """
    df = df.copy()
    models = {}
    
    # Departure ports
    dep_coords = df[["dep_port_clean_LAT", "dep_port_clean_LONG"]].values
    dep_kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["dep_port_cluster"] = dep_kmeans.fit_predict(dep_coords)
    models["departure"] = dep_kmeans
    
    # Arrival ports
    arr_coords = df[["arr_port_clean_LAT", "arr_port_clean_LONG"]].values
    arr_kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["arr_port_cluster"] = arr_kmeans.fit_predict(arr_coords)
    models["arrival"] = arr_kmeans
    
    # Create route ID
    df["route_id"] = (
        df["dep_port_cluster"].astype(str) + "_to_" + 
        df["arr_port_cluster"].astype(str)
    )
    
    return df, models


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add temporal/cyclical features.
    
    Args:
        df: DataFrame with arrival_year and arrival_month columns
        
    Returns:
        DataFrame with new temporal features
    """
    df = df.copy()
    
    # Months since start (for trend)
    start_year = df["arrival_year"].min()
    df["months_since_start"] = (
        (df["arrival_year"] - start_year) * 12 + df["arrival_month"]
    )
    
    # Cyclical encoding for month
    df["month_sin"] = np.sin(2 * np.pi * df["arrival_month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["arrival_month"] / 12)
    
    # Cyclical encoding for day of week
    if "arrival_weekday" in df.columns:
        df["weekday_sin"] = np.sin(2 * np.pi * df["arrival_weekday"] / 7)
        df["weekday_cos"] = np.cos(2 * np.pi * df["arrival_weekday"] / 7)
    
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add volume and ratio features.
    
    Args:
        df: DataFrame with shipping columns
        
    Returns:
        DataFrame with new volume features
    """
    df = df.copy()
    
    # Quantity per TEU
    df["quantity_per_teu"] = df["Quantity"] / (df["TEU"] + 0.01)
    
    # TEU per container
    df["teu_per_container"] = df["TEU"] / (df["Containers Count"] + 0.01)
    
    # Volume-route interaction
    if "route_freq" in df.columns:
        df["volume_freq_interaction"] = df["TEU"] * df["route_freq"]
    
    # Port volume ratio
    if "dept_port_volume" in df.columns and "arr_port_volume" in df.columns:
        df["port_volume_ratio"] = (
            df["dept_port_volume"] / (df["arr_port_volume"] + 0.01)
        )
    
    return df


def add_company_features(
    df: pd.DataFrame,
    top_n: int = 50
) -> pd.DataFrame:
    """
    Add company/supplier indicator features.
    
    Args:
        df: DataFrame with company columns
        top_n: Number of top companies/suppliers to flag
        
    Returns:
        DataFrame with new company features
    """
    df = df.copy()
    
    # Top companies by shipment count
    if "company_name_clean" in df.columns:
        top_companies = df["company_name_clean"].value_counts().head(top_n).index
        df["top_company"] = df["company_name_clean"].isin(top_companies).astype(int)
    
    # Top suppliers
    if "supplier_name_clean" in df.columns:
        top_suppliers = df["supplier_name_clean"].value_counts().head(top_n).index
        df["top_supplier"] = df["supplier_name_clean"].isin(top_suppliers).astype(int)
    
    # Interaction
    if "top_company" in df.columns and "top_supplier" in df.columns:
        df["top_company_supplier"] = df["top_company"] * df["top_supplier"]
    
    return df


def add_product_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add product description-based features.
    
    Args:
        df: DataFrame with Product Description column
        
    Returns:
        DataFrame with new product features
    """
    df = df.copy()
    
    # Garment indicator (mixed shipments)
    garment_words = ["garment", "suit", "purse", "handbag", "bag"]
    pattern = "|".join(garment_words)
    df["garment"] = df["Product Description"].str.contains(
        pattern, case=False, na=False
    ).astype(int)
    
    return df


def encode_categoricals(
    df: pd.DataFrame,
    categorical_cols: List[str],
    drop_first: bool = True
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    One-hot encode categorical columns.
    
    Args:
        df: Input DataFrame
        categorical_cols: Columns to encode
        drop_first: Whether to drop first category (avoid multicollinearity)
        
    Returns:
        Tuple of (encoded DataFrame, dict of label encoders)
    """
    df = df.copy()
    encoders = {}
    
    # One-hot encode
    df_encoded = pd.get_dummies(df[categorical_cols], drop_first=drop_first)
    
    # Drop original columns and concat encoded
    df = df.drop(columns=categorical_cols)
    df = pd.concat([df, df_encoded], axis=1)
    
    return df, encoders


def prepare_features_for_model(
    df: pd.DataFrame,
    target_col: str,
    numerical_cols: List[str],
    categorical_cols: List[str],
    bool_cols: Optional[List[str]] = None,
    scale: bool = True,
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict:
    """
    Prepare features for model training.
    
    Args:
        df: Input DataFrame
        target_col: Target variable name
        numerical_cols: Numerical feature columns
        categorical_cols: Categorical columns to one-hot encode
        bool_cols: Boolean/binary columns
        scale: Whether to standardize numerical features
        test_size: Test set proportion
        random_state: Random seed
        
    Returns:
        Dict with X_train, X_test, y_train, y_test, scaler, feature_names
    """
    from sklearn.model_selection import train_test_split
    
    df = df.copy()
    bool_cols = bool_cols or []
    
    # Build feature matrix
    X_num = df[numerical_cols]
    X_bool = df[bool_cols].astype(int) if bool_cols else pd.DataFrame()
    X_cat = pd.get_dummies(df[categorical_cols], drop_first=True)
    
    X = pd.concat([X_num, X_bool, X_cat], axis=1)
    y = df[target_col]
    
    # Stratified split if possible
    try:
        bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=bins
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    
    # Scale numerical features
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": list(X.columns)
    }


def run_feature_engineering(
    df: pd.DataFrame,
    target_col: str = "cost_per_kg",
    n_port_clusters: int = 15,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Run full feature engineering pipeline.
    
    Args:
        df: Cleaned DataFrame
        target_col: Target variable for target encoding
        n_port_clusters: Number of port clusters
        verbose: Print progress
        
    Returns:
        DataFrame with all engineered features
    """
    if verbose:
        print("Adding temporal features...")
    df = add_temporal_features(df)
    
    if verbose:
        print("Clustering ports...")
    df, _ = cluster_ports(df, n_clusters=n_port_clusters)
    
    if verbose:
        print("Adding volume features...")
    df = add_volume_features(df)
    
    if verbose:
        print("Adding company features...")
    df = add_company_features(df)
    
    if verbose:
        print("Adding product features...")
    df = add_product_features(df)
    
    if target_col in df.columns:
        if verbose:
            print("Adding target encoding...")
        df = add_target_encoding(
            df, target_col, 
            group_cols=["company_name_clean", "supplier_name_clean"]
        )
        
        if verbose:
            print("Adding frequency encoding...")
        df = add_frequency_encoding(
            df, cols=["company_name_clean", "route_id"]
        )
    
    if verbose:
        print(f"Feature engineering complete. Shape: {df.shape}")
    
    return df
