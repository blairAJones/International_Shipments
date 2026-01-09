"""
Neural network models for cost prediction.
No sklearn imports to avoid memory corruption on macOS.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib
from typing import Optional, Dict, List, Tuple, Any


# =============================================================================
# DEFAULT COLUMN LISTS
# =============================================================================

DEFAULT_NUMERICAL_COLS = [
    "Containers Count", "arrival_year", "day_of_year", "Quantity", "TEU",
    "route_freq", "dept_port_volume", "arr_port_volume", "maritime_distance",
    "company_avg_cost", "company_freq", "months_since_start", "quantity_per_teu",
    "teu_per_container", "volume_freq_interaction", "port_volume_ratio",
    "month_sin", "month_cos"
]

DEFAULT_BOOL_COLS = ["top_company", "top_supplier", "garment", "top_company_supplier"]
DEFAULT_ONEHOT_COLS = ["Category_openAI"]#, "Quantity Unit"]
DEFAULT_EMBED_COLS = [
    "route_id", "company_name_clean", "Departure Port",
    "Destination Port", "Carrier SCAC Code", "Supplier Country"
]


# =============================================================================
# MODEL ARCHITECTURES
# =============================================================================

class NeuralNetWithEmbeddings(nn.Module):
    """MLP with entity embeddings for high-cardinality categoricals."""
    
    def __init__(self, in_features: int, cardinalities: Dict[str, int], emb_dim: int = 8):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(card, emb_dim)
            for col, card in cardinalities.items()
        })
        self.emb_dropout = nn.Dropout(0.2)
        total_emb_dim = emb_dim * len(cardinalities)
        
        self.net = nn.Sequential(
            nn.Linear(in_features + total_emb_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )
    
    def forward(self, x: torch.Tensor, embed_idx_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        emb_list = [self.embeddings[col](embed_idx_dict[col]) for col in self.embeddings.keys()]
        emb_concat = self.emb_dropout(torch.cat(emb_list, dim=1))
        x = torch.cat([x, emb_concat], dim=1)
        return self.net(x)


class AttentionNNWithEmbeddings(nn.Module):
    """MLP with attention over features and entity embeddings."""
    
    def __init__(self, in_features: int, cardinalities: Dict[str, int], emb_dim: int = 8):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(card, emb_dim)
            for col, card in cardinalities.items()
        })
        self.emb_dropout = nn.Dropout(0.2)
        
        total_emb_dim = emb_dim * len(cardinalities)
        total_in = in_features + total_emb_dim
        
        self.attention = nn.Sequential(
            nn.Linear(total_in, total_in),
            nn.Tanh(),
            nn.Linear(total_in, total_in),
            nn.Softmax(dim=1)
        )
        
        self.network = nn.Sequential(
            nn.Linear(total_in, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x: torch.Tensor, embed_idx_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        emb_list = [self.embeddings[col](embed_idx_dict[col]) for col in self.embeddings.keys()]
        emb_concat = self.emb_dropout(torch.cat(emb_list, dim=1))
        x = torch.cat([x, emb_concat], dim=1)
        att_weights = self.attention(x)
        x_attended = x * att_weights
        return self.network(x_attended)


class ResidualBlock(nn.Module):
    """Residual block with skip connection."""
    
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.dropout(x + self.block(x)))


class ResNetWithEmbeddings(nn.Module):
    """ResNet-style architecture with entity embeddings."""
    
    def __init__(self, in_features: int, cardinalities: Dict[str, int], emb_dim: int = 6):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(card, emb_dim)
            for col, card in cardinalities.items()
        })
        self.emb_dropout = nn.Dropout(0.2)
        
        total_emb_dim = emb_dim * len(cardinalities)
        
        self.input_proj = nn.Sequential(
            nn.Linear(in_features + total_emb_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.res1 = ResidualBlock(128, dropout=0.3)
        self.res2 = ResidualBlock(128, dropout=0.3)
        
        self.output = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128, 1)
        )
    
    def forward(self, x: torch.Tensor, embed_idx_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        emb_list = [self.embeddings[col](embed_idx_dict[col]) for col in self.embeddings.keys()]
        emb_concat = self.emb_dropout(torch.cat(emb_list, dim=1))
        x = torch.cat([x, emb_concat], dim=1)
        x = self.input_proj(x)
        x = self.res1(x)
        x = self.res2(x)
        return self.output(x)


# =============================================================================
# DATA PREPARATION (no sklearn)
# =============================================================================

def train_test_split_manual(arrays, test_size=0.2, random_state=None):
    """Manual train/test split without sklearn."""
    if random_state is not None:
        np.random.seed(random_state)
    
    n = len(arrays[0])
    indices = np.random.permutation(n)
    split_idx = int(n * (1 - test_size))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    
    result = []
    for arr in arrays:
        if isinstance(arr, pd.DataFrame):
            result.append(arr.iloc[train_idx])
            result.append(arr.iloc[test_idx])
        elif isinstance(arr, pd.Series):
            result.append(arr.iloc[train_idx])
            result.append(arr.iloc[test_idx])
        else:
            result.append(arr[train_idx])
            result.append(arr[test_idx])
    return result


def standardize(train, test, cols):
    """Manual standardization without sklearn."""
    train = train.copy()
    test = test.copy()
    means = train[cols].mean()
    stds = train[cols].std().replace(0, 1)
    train[cols] = (train[cols] - means) / stds
    test[cols] = (test[cols] - means) / stds
    return train, test, {"means": means, "stds": stds}


def create_embedding_mappings(df: pd.DataFrame, embed_cols: List[str]) -> Tuple[Dict, Dict]:
    """Create embedding mappings with 'Other' bucketing."""
    embed_mappings = {}
    embed_indices = {}
    
    for col in embed_cols:
        if col not in df.columns:
            continue
        col_data = df[col].fillna("Unknown")
        top_n = 50 if col in ["route_id", "company_name_clean"] else 20
        top_vals = col_data.value_counts().head(top_n).index
        cleaned = col_data.where(col_data.isin(top_vals), "Other")
        unique_vals = cleaned.unique()
        embed_mappings[col] = {v: i for i, v in enumerate(unique_vals)}
        embed_indices[col] = cleaned.map(embed_mappings[col]).astype(np.int64)
    
    return embed_mappings, embed_indices


def prepare_nn_data(
    df: pd.DataFrame,
    target_col: str = "cost_per_kg",
    numerical_cols: Optional[List[str]] = None,
    bool_cols: Optional[List[str]] = None,
    onehot_cols: Optional[List[str]] = None,
    embed_cols: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 1216,
    filter_outliers: bool = True
) -> Dict:
    """Prepare data for neural network training."""
    
    # Filter outliers (matching CIF regression notebook)
    if filter_outliers:
        n_before = len(df)
        df = df[df[target_col] > 15].copy()  # Remove lower end
        upper_threshold = df[target_col].quantile(0.995)
        df = df[df[target_col] <= upper_threshold]
        print(f"Filtered outliers: {n_before:,} → {len(df):,} rows (keeping 15 < {target_col} <= {upper_threshold:.1f})")
    
    numerical_cols = numerical_cols or DEFAULT_NUMERICAL_COLS
    bool_cols = bool_cols or DEFAULT_BOOL_COLS
    onehot_cols = onehot_cols or DEFAULT_ONEHOT_COLS
    embed_cols = embed_cols or DEFAULT_EMBED_COLS
    
    # Filter to available columns
    numerical_cols = [c for c in numerical_cols if c in df.columns]
    bool_cols = [c for c in bool_cols if c in df.columns]
    onehot_cols = [c for c in onehot_cols if c in df.columns]
    embed_cols = [c for c in embed_cols if c in df.columns]
    
    print(f"Numerical: {len(numerical_cols)}, Bool: {len(bool_cols)}, "
          f"One-hot: {len(onehot_cols)}, Embed: {len(embed_cols)}")
    
    # Create embedding mappings
    embed_mappings, embed_indices = create_embedding_mappings(df, embed_cols)
    
    # Build feature matrix
    X_numerical = df[numerical_cols].fillna(0)
    X_bool = df[bool_cols].astype(int).fillna(0) if bool_cols else pd.DataFrame(index=df.index)
    X_onehot = pd.get_dummies(df[onehot_cols], drop_first=True) if onehot_cols else pd.DataFrame(index=df.index)
    
    # Convert bool dummies to int
    for col in X_onehot.columns:
        if X_onehot[col].dtype == bool:
            X_onehot[col] = X_onehot[col].astype(int)
    
    X = pd.concat([X_numerical, X_bool, X_onehot], axis=1).fillna(0)
    y = df[target_col].fillna(df[target_col].median())
    embed_idx_df = pd.DataFrame(embed_indices)
    
    # Train/test split
    X_train, X_test, y_train, y_test, embed_train, embed_test = train_test_split_manual(
        [X, y, embed_idx_df], test_size=test_size, random_state=random_state
    )
    print(f"Train: {len(X_train):,}, Test: {len(X_test):,}")
    
    # Standardize
    X_train, X_test, scaler = standardize(X_train, X_test, numerical_cols)
    
    # Clean data
    X_train = X_train.replace([np.inf, -np.inf], 0).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], 0).fillna(0)
    
    # Convert to tensors
    X_train_t = torch.from_numpy(X_train.values.astype(np.float32))
    X_test_t = torch.from_numpy(X_test.values.astype(np.float32))
    y_train_t = torch.from_numpy(y_train.values.astype(np.float32).reshape(-1, 1))
    y_test_t = torch.from_numpy(y_test.values.astype(np.float32).reshape(-1, 1))
    
    embed_train_t = {col: torch.from_numpy(embed_train[col].values) for col in embed_cols if col in embed_train.columns}
    embed_test_t = {col: torch.from_numpy(embed_test[col].values) for col in embed_cols if col in embed_test.columns}
    
    cardinalities = {col: len(embed_mappings[col]) for col in embed_mappings}
    
    return {
        "X_train_t": X_train_t, "X_test_t": X_test_t,
        "y_train_t": y_train_t, "y_test_t": y_test_t,
        "embed_train_t": embed_train_t, "embed_test_t": embed_test_t,
        "cardinalities": cardinalities, "embed_mappings": embed_mappings,
        "scaler": scaler, "feature_names": list(X.columns),
        "numerical_cols": numerical_cols, "in_features": X_train_t.shape[1]
    }


# =============================================================================
# TRAINING
# =============================================================================

def train_with_embeddings(
    model: nn.Module,
    X_train: torch.Tensor, y_train: torch.Tensor, embed_train: Dict[str, torch.Tensor],
    X_val: torch.Tensor = None, y_val: torch.Tensor = None, embed_val: Dict[str, torch.Tensor] = None,
    num_epochs: int = 100, lr: float = 1e-3, weight_decay: float = 1e-4,
    batch_size: int = 64, verbose: bool = True
) -> Tuple[List[float], List[float]]:
    """Train neural network with embeddings."""
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    loss_fn = nn.MSELoss()
    
    n = X_train.shape[0]
    train_losses, val_losses = [], []
    
    for epoch in range(num_epochs):
        model.train()
        indices = torch.randperm(n)
        
        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            if len(idx) < 2:  # Skip batches too small for BatchNorm
                continue
            
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            embed_batch = {k: v[idx] for k, v in embed_train.items()}
            
            optimizer.zero_grad()
            y_hat = model(X_batch, embed_batch)
            loss = loss_fn(y_hat, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Evaluation
        model.eval()
        with torch.no_grad():
            train_pred = model(X_train, embed_train)
            train_rmse = torch.sqrt(loss_fn(train_pred, y_train))
            train_losses.append(train_rmse.item())
            
            if X_val is not None:
                val_pred = model(X_val, embed_val)
                val_rmse = torch.sqrt(loss_fn(val_pred, y_val))
                val_losses.append(val_rmse.item())
                scheduler.step(val_rmse)
        
        if verbose and epoch % 20 == 0:
            msg = f"Epoch {epoch}: Train RMSE={train_losses[-1]:.4f}"
            if val_losses:
                msg += f", Val RMSE={val_losses[-1]:.4f}"
            print(msg)
    
    return train_losses, val_losses


def evaluate_model(model: nn.Module, X: torch.Tensor, y: torch.Tensor, 
                   embed: Dict[str, torch.Tensor]) -> Dict:
    """Evaluate model and return metrics."""
    model.eval()
    with torch.no_grad():
        preds = model(X, embed).numpy()
    y_np = y.numpy()
    
    rmse = np.sqrt(np.mean((y_np - preds) ** 2))
    ss_res = np.sum((y_np - preds) ** 2)
    ss_tot = np.sum((y_np - y_np.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    n, p = X.shape
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    # MAPE: exclude near-zero actuals to avoid division explosion
    mask = np.abs(y_np) > 0.01  # Only include where actual > 0.01
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_np[mask] - preds[mask]) / y_np[mask])) * 100
    else:
        mape = np.nan
    
    return {"rmse": rmse, "r2": r2, "adj_r2": adj_r2, "mape": mape, "predictions": preds.flatten()}


def get_attention_importance(model, X, embed, feature_names, cardinalities, emb_dim=8):
    """Extract feature importance from attention weights."""
    model.eval()
    with torch.no_grad():
        emb_list = [model.embeddings[col](embed[col]) for col in model.embeddings.keys()]
        emb_concat = torch.cat(emb_list, dim=1)
        x = torch.cat([X, emb_concat], dim=1)
        att_weights = model.attention(x)
        avg_attention = att_weights.mean(dim=0).numpy()
    
    all_names = list(feature_names) + [f"{col}_emb_{i}" for col in cardinalities for i in range(emb_dim)]
    return pd.DataFrame({"feature": all_names, "attention": avg_attention}).sort_values("attention", ascending=False)


# =============================================================================
# SAVE / LOAD
# =============================================================================

def save_model(
    model: nn.Module,
    path: str,
    data: Dict,
    model_type: str = "mlp",
    emb_dim: int = 8,
    metrics: Optional[Dict] = None
):
    """
    Save neural network model and all metadata needed for inference.
    
    Args:
        model: Trained PyTorch model
        path: Save path (without extension, will create .pt and .meta.joblib)
        data: Data dict from prepare_nn_data containing mappings/scaler
        model_type: "mlp", "resnet", or "attention"
        emb_dim: Embedding dimension used
        metrics: Optional test metrics to include
    """
    from pathlib import Path
    path = Path(path)
    
    # Save model weights
    torch.save(model.state_dict(), path.with_suffix('.pt'))
    
    # Save metadata needed for inference
    metadata = {
        'model_type': model_type,
        'emb_dim': emb_dim,
        'in_features': data['in_features'],
        'cardinalities': data['cardinalities'],
        'embed_mappings': data['embed_mappings'],
        'scaler': data['scaler'],
        'feature_names': data['feature_names'],
        'numerical_cols': data['numerical_cols'],
        'metrics': metrics
    }
    joblib.dump(metadata, path.with_suffix('.meta.joblib'))
    
    print(f"Saved model to {path.with_suffix('.pt')}")
    print(f"Saved metadata to {path.with_suffix('.meta.joblib')}")


def load_model(path: str) -> Tuple[nn.Module, Dict]:
    """
    Load neural network model and metadata.
    
    Args:
        path: Path to saved model (without extension)
        
    Returns:
        Tuple of (model, metadata)
    """
    from pathlib import Path
    path = Path(path)
    
    # Load metadata first to get architecture info
    metadata = joblib.load(path.with_suffix('.meta.joblib'))
    
    # Recreate model architecture
    model_type = metadata['model_type']
    if model_type == "attention":
        ModelClass = AttentionNNWithEmbeddings
    elif model_type == "resnet":
        ModelClass = ResNetWithEmbeddings
    else:
        ModelClass = NeuralNetWithEmbeddings
    
    model = ModelClass(
        in_features=metadata['in_features'],
        cardinalities=metadata['cardinalities'],
        emb_dim=metadata['emb_dim']
    )
    
    # Load weights
    model.load_state_dict(torch.load(path.with_suffix('.pt'), weights_only=True))
    model.eval()
    
    print(f"Loaded {model_type} model from {path}")
    return model, metadata


# =============================================================================
# PIPELINE
# =============================================================================

def run_nn_pipeline(
    df: pd.DataFrame,
    target_col: str = "cost_per_kg",
    model_type: str = "mlp",  # "mlp", "resnet", or "attention"
    numerical_cols: Optional[List[str]] = None,
    bool_cols: Optional[List[str]] = None,
    onehot_cols: Optional[List[str]] = None,
    embed_cols: Optional[List[str]] = None,
    emb_dim: int = 8,
    num_epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    filter_outliers: bool = True,
    save_path: Optional[str] = None,
    verbose: bool = True
) -> Dict:
    """Run full neural network pipeline."""
    
    print("Using device: cpu")
    
    data = prepare_nn_data(
        df, target_col,
        numerical_cols=numerical_cols, bool_cols=bool_cols,
        onehot_cols=onehot_cols, embed_cols=embed_cols,
        filter_outliers=filter_outliers
    )
    
    # Create model
    if model_type == "attention":
        ModelClass = AttentionNNWithEmbeddings
    elif model_type == "resnet":
        ModelClass = ResNetWithEmbeddings
    else:
        ModelClass = NeuralNetWithEmbeddings
        if model_type not in ("mlp",):
            print(f"Warning: unknown model_type '{model_type}', using 'mlp'")
    
    model = ModelClass(in_features=data["in_features"], cardinalities=data["cardinalities"], emb_dim=emb_dim)
    
    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model: {model_type}, Parameters: {total_params:,}")
    
    # Train
    train_losses, val_losses = train_with_embeddings(
        model,
        data["X_train_t"], data["y_train_t"], data["embed_train_t"],
        X_val=data["X_test_t"], y_val=data["y_test_t"], embed_val=data["embed_test_t"],
        num_epochs=num_epochs, lr=lr, weight_decay=weight_decay,
        batch_size=batch_size, verbose=verbose
    )
    
    # Evaluate
    if verbose:
        print("\n" + "=" * 60)
        print("FINAL EVALUATION")
        print("=" * 60)
    
    train_metrics = evaluate_model(model, data["X_train_t"], data["y_train_t"], data["embed_train_t"])
    test_metrics = evaluate_model(model, data["X_test_t"], data["y_test_t"], data["embed_test_t"])
    
    if verbose:
        print(f"Train RMSE: {train_metrics['rmse']:.4f}, R²: {train_metrics['r2']:.4f}")
        print(f"Test RMSE: {test_metrics['rmse']:.4f}, R²: {test_metrics['r2']:.4f}")
        print(f"Test Adjusted R²: {test_metrics['adj_r2']:.4f}")
        print(f"Test MAPE: {test_metrics['mape']:.2f}%")
    
    attention_importance = None
    if model_type == "attention":
        attention_importance = get_attention_importance(
            model, data["X_test_t"], data["embed_test_t"],
            data["feature_names"], data["cardinalities"], emb_dim
        )
        if verbose:
            print("\nAttention Feature Importance (Top 20):")
            print(attention_importance.head(20).to_string(index=False))
    
    # Save model if path provided
    if save_path:
        save_model(
            model=model,
            path=save_path,
            data=data,
            model_type=model_type,
            emb_dim=emb_dim,
            metrics=test_metrics
        )
    
    return {
        "model": model, "train_losses": train_losses, "val_losses": val_losses,
        "train_metrics": train_metrics, "test_metrics": test_metrics,
        "attention_importance": attention_importance, "data": data,
        "model_type": model_type, "emb_dim": emb_dim
    }
