"""
Run script - edit parameters here and run directly.

Usage:
    python run.py
"""

# =============================================================================
# CONFIGURATION - EDIT THESE
# =============================================================================

# Paths (adjust to your local setup)
RAW_DATA_DIR = "data/csv_files"
PORTS_CSV = "data/ports/ports.csv"
OUTPUT_CSV = "outputs/shoes_cleaned.csv"
FEATURES_CSV = "outputs/shoes_with_features.csv"

# Create output directories if they don't exist
import os
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

# What to run
RUN_CLEANING = False
RUN_FEATURES = False
RUN_DELAY_MODEL = False
RUN_COST_MODEL = False
RUN_NEURAL_NET = True
RUN_TARIFF_ANALYSIS = True

# Delay model settings
MIN_DATE = "2022-04-01"            # Filter data to this date onwards
TUNE_MODELS = True                 # Run hyperparameter tuning
SAVE_MODELS = True                 # Save trained models to disk

# Embedding settings
ADD_EMBEDDINGS = True              # Generate embeddings and categories
USE_OPENAI = True                  # Use OpenAI embeddings (requires .env)
USE_LOCAL = True                   # Use local SentenceTransformer embeddings
LOAD_EMBEDDINGS_IF_EXIST = True    # Load saved .npy instead of regenerating

# Tariff analysis settings
TARIFF_CUTOFF_DATE = "2025-04-01"  # Policy change date for DiD
TREATMENT_COL = "dep_port_clean_COUNTRY"
TREATMENT_VALUE = "CN"             # Treatment group (China)

# Neural network settings
NN_MODEL_TYPE = "attention"              # "mlp", "resnet", or "attention"
NN_EPOCHS = 500
NN_BATCH_SIZE = 64
NN_LEARNING_RATE = 1e-3
NN_WEIGHT_DECAY = 1e-4
NN_EMB_DIM = 8

# =============================================================================
# EXECUTION - DON'T EDIT BELOW UNLESS NEEDED
# =============================================================================

import pandas as pd
from pathlib import Path


def main():
    df = None
    
    # 1. Data Cleaning
    if RUN_CLEANING:
        print("\n" + "=" * 60)
        print("STEP 1: DATA CLEANING")
        print("=" * 60)
        
        from data import run_full_cleaning_pipeline
        
        df = run_full_cleaning_pipeline(
            raw_data_dir=RAW_DATA_DIR,
            ports_csv_path=PORTS_CSV,
            output_path=OUTPUT_CSV,
            add_embeddings=ADD_EMBEDDINGS,
            use_openai=USE_OPENAI,
            use_local=USE_LOCAL,
            load_embeddings_if_exist=LOAD_EMBEDDINGS_IF_EXIST,
            verbose=True
        )
    
    # 2. Feature Engineering
    if RUN_FEATURES:
        print("\n" + "=" * 60)
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 60)
        
        from features import run_feature_engineering
        
        if df is None:
            df = pd.read_csv(OUTPUT_CSV)
        
        df = run_feature_engineering(df, verbose=True)
        df.to_csv(FEATURES_CSV, index=False)
        print(f"Saved to {FEATURES_CSV}")
    
    # 3. Delay Prediction
    if RUN_DELAY_MODEL:
        print("\n" + "=" * 60)
        print("STEP 3: DELAY PREDICTION MODELS")
        print("=" * 60)
        
        from models.delay import run_delay_prediction_pipeline
        
        if df is None:
            df = pd.read_csv(FEATURES_CSV)
        
        delay_results = run_delay_prediction_pipeline(
            df,
            min_date=MIN_DATE,
            tune_models=TUNE_MODELS,
            save_path="outputs/models/delay_model.joblib" if SAVE_MODELS else None,
            verbose=True
        )
    
    # 4. Cost Prediction
    if RUN_COST_MODEL:
        print("\n" + "=" * 60)
        print("STEP 4: COST PREDICTION MODELS")
        print("=" * 60)
        
        from models.cost import run_cost_prediction_pipeline
        from config import NUMERICAL_COLS, CATEGORICAL_COLS, BOOL_COLS
        
        if df is None:
            df = pd.read_csv(FEATURES_CSV)
        
        cost_results = run_cost_prediction_pipeline(
            df,
            numerical_cols=NUMERICAL_COLS,
            categorical_cols=CATEGORICAL_COLS,
            bool_cols=BOOL_COLS,
            tune=TUNE_MODELS,
            save_path="outputs/models/cost_model.joblib" if SAVE_MODELS else None,
            verbose=True
        )
    
    # 5. Neural Network
    if RUN_NEURAL_NET:
        print("\n" + "=" * 60)
        print("STEP 5: NEURAL NETWORK")
        print("=" * 60)
        
        from models.neural import run_nn_pipeline
        
        if df is None:
            df = pd.read_csv(FEATURES_CSV, low_memory=False)
        
        nn_results = run_nn_pipeline(
            df,
            model_type=NN_MODEL_TYPE,
            emb_dim=NN_EMB_DIM,
            num_epochs=NN_EPOCHS,
            lr=NN_LEARNING_RATE,
            weight_decay=NN_WEIGHT_DECAY,
            batch_size=NN_BATCH_SIZE,
            save_path="outputs/models/nn_model" if SAVE_MODELS else None,
            verbose=True
        )
    
    # 6. Tariff Analysis
    if RUN_TARIFF_ANALYSIS:
        print("\n" + "=" * 60)
        print("STEP 6: TARIFF IMPACT ANALYSIS")
        print("=" * 60)
        
        from analysis.tariff import run_full_statistical_analysis
        
        if df is None:
            df = pd.read_csv(FEATURES_CSV)
        
        tariff_results = run_full_statistical_analysis(
            df,
            tariff_date=TARIFF_CUTOFF_DATE,
            start_date=MIN_DATE,
            verbose=True,
            save_report="outputs/tariff_analysis_report.txt"
        )
    
    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
