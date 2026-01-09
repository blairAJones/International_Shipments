"""
Central configuration for footwear analysis project.
"""
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "csv_files"
PORTS_CSV = DATA_DIR / "ports" / "ports.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

# Create directories if they don't exist
for dir_path in [OUTPUT_DIR, FIGURES_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATA CLEANING
# =============================================================================

MIN_COMPANY_SHIPMENTS = 100
FUZZY_MATCH_THRESHOLD = 91
ENTITY_CLUSTER_THRESHOLD = 92

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

N_PORT_CLUSTERS = 15
TARGET_ENCODING_FOLDS = 5

# =============================================================================
# MODEL HYPERPARAMETERS
# =============================================================================

RANDOM_STATE = 1216
CV_FOLDS = 5
TEST_SIZE = 0.20

# Random Forest defaults
RF_PARAMS = {
    "n_estimators": 100,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# XGBoost defaults
XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.03,
    "max_depth": 9,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1,
    "reg_alpha": 0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# Neural network
NN_PARAMS = {
    "hidden_dims": [256, 128, 64],
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "batch_size": 256,
    "epochs": 100,
    "patience": 10
}

# =============================================================================
# FEATURE LISTS
# =============================================================================

NUMERICAL_COLS = [
    "Containers Count", "Quantity", "TEU", "day_of_year",
    "route_freq", "dept_port_volume", "arr_port_volume", 
    "maritime_distance", "company_avg_cost", "company_freq",
    "months_since_start", "quantity_per_teu", "teu_per_container",
    "volume_freq_interaction", "port_volume_ratio", "month_sin", "month_cos"
]

BOOL_COLS = ["top_company", "top_supplier", "garment", "top_company_supplier"]

CATEGORICAL_COLS = ["Quantity Unit", "Category_openAI", "route_id"]

# Neural network specific columns
NN_NUMERICAL_COLS = [
    "Containers Count", "arrival_year", "day_of_year", "Quantity", "TEU",
    "route_freq", "dept_port_volume", "arr_port_volume", "maritime_distance",
    "company_avg_cost", "company_freq", "months_since_start", "quantity_per_teu",
    "teu_per_container", "volume_freq_interaction", "port_volume_ratio",
    "month_sin", "month_cos"
]

NN_BOOL_COLS = ["top_company", "top_supplier", "garment", "top_company_supplier"]

# Low cardinality → one-hot encoded
NN_ONEHOT_COLS = ["Category_openAI", "Quantity Unit"]

# High cardinality → learned embeddings
NN_EMBED_COLS = [
    "route_id", "company_name_clean", "Departure Port",
    "Destination Port", "Carrier SCAC Code", "Supplier Country"
]

DELAY_FEATURES = [
    "maritime_distance", "TEU", "Weight", "arrival_month", "arrival_weekday",
    "dept_port_volume", "arr_port_volume", "route_freq",
    "Company China Concentration", "Company Scac Codes Diversity"
]

COST_FEATURES = NUMERICAL_COLS + BOOL_COLS
