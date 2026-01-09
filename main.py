"""
Main orchestration script for footwear import analysis.

Usage:
    # Data preparation
    python main.py --clean              # Run data cleaning
    python main.py --features           # Run feature engineering
    
    # Prediction models
    python main.py --delay              # Train delay prediction models
    python main.py --cost               # Train cost prediction models
    python main.py --nn                 # Train neural network
    
    # Tariff impact analysis
    python main.py --tariff             # Run tariff impact analysis
    
    # Full pipelines
    python main.py --all-models         # Clean + features + all models
    python main.py --all-tariff         # Clean + features + tariff analysis
"""

import argparse
import pandas as pd
from pathlib import Path

# Import project modules
from config import (
    RAW_DATA_DIR, PORTS_CSV, OUTPUT_DIR, MODELS_DIR,
    NUMERICAL_COLS, CATEGORICAL_COLS, BOOL_COLS,
    RANDOM_STATE, TEST_SIZE
)


def run_cleaning(raw_dir: str = None, ports_csv: str = None, output: str = None):
    """Run data cleaning pipeline."""
    from data.cleaning import run_full_cleaning_pipeline
    
    raw_dir = raw_dir or str(RAW_DATA_DIR)
    ports_csv = ports_csv or str(PORTS_CSV)
    output = output or str(OUTPUT_DIR / "shoes_cleaned.csv")
    
    print("\n" + "=" * 60)
    print("DATA CLEANING")
    print("=" * 60)
    
    df = run_full_cleaning_pipeline(
        raw_data_dir=raw_dir,
        ports_csv_path=ports_csv,
        output_path=output,
        add_embeddings=False,
        verbose=True
    )
    
    print(f"\nSaved cleaned data to {output}")
    return df


def run_feature_engineering(input_csv: str = None, output: str = None):
    """Run feature engineering pipeline."""
    from features.engineering import run_feature_engineering
    
    input_csv = input_csv or str(OUTPUT_DIR / "shoes_cleaned.csv")
    output = output or str(OUTPUT_DIR / "shoes_with_features.csv")
    
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)
    
    df = pd.read_csv(input_csv)
    df = run_feature_engineering(df, verbose=True)
    df.to_csv(output, index=False)
    
    print(f"\nSaved features to {output}")
    return df


def run_delay_models(input_csv: str = None, min_date: str = "2022-07-01", save_model: bool = True):
    """Train delay prediction models."""
    from models.delay import run_delay_prediction_pipeline
    
    input_csv = input_csv or str(OUTPUT_DIR / "shoes_with_features.csv")
    model_path = str(MODELS_DIR / "delay_model.joblib") if save_model else None
    
    print("\n" + "=" * 60)
    print("DELAY PREDICTION MODELS")
    print("=" * 60)
    
    df = pd.read_csv(input_csv)
    
    results = run_delay_prediction_pipeline(
        df,
        min_date=min_date,
        tune_models=True,
        save_path=model_path,
        verbose=True
    )
    
    return results


def run_cost_models(input_csv: str = None, save_model: bool = True):
    """Train cost prediction models."""
    from models.cost import run_cost_prediction_pipeline
    
    input_csv = input_csv or str(OUTPUT_DIR / "shoes_with_features.csv")
    model_path = str(MODELS_DIR / "cost_model.joblib") if save_model else None
    
    print("\n" + "=" * 60)
    print("COST PREDICTION MODELS")
    print("=" * 60)
    
    df = pd.read_csv(input_csv)
    
    results = run_cost_prediction_pipeline(
        df,
        numerical_cols=NUMERICAL_COLS,
        categorical_cols=CATEGORICAL_COLS,
        bool_cols=BOOL_COLS,
        tune=True,
        save_path=model_path,
        verbose=True
    )
    
    return results


def run_neural_network(input_csv: str = None, model_type: str = "attention"):
    """Train neural network models."""
    from models.neural import run_nn_pipeline
    
    input_csv = input_csv or str(OUTPUT_DIR / "shoes_with_features.csv")
    
    print("\n" + "=" * 60)
    print(f"NEURAL NETWORK ({model_type.upper()})")
    print("=" * 60)
    
    df = pd.read_csv(input_csv)
    
    results = run_nn_pipeline(
        df,
        model_type=model_type,
        epochs=100,
        verbose=True
    )
    
    return results


def run_tariff_analysis(
    input_csv: str = None,
    treatment_col: str = "dep_port_clean_COUNTRY",
    treatment_value: str = "CN",
    cutoff_date: str = "2025-04-01"
):
    """Run tariff impact analysis."""
    from analysis.tariff import run_full_statistical_analysis
    
    input_csv = input_csv or str(OUTPUT_DIR / "shoes_with_features.csv")
    
    print("\n" + "=" * 60)
    print("TARIFF IMPACT ANALYSIS")
    print("=" * 60)
    
    df = pd.read_csv(input_csv)
    
    # Analyze multiple metrics
    results = {}
    
    # 1. Delay patterns
    print("\n>>> Analyzing delay patterns...")
    results["delay"] = run_full_statistical_analysis(
        df,
        value_col="delay_days",
        treatment_col=treatment_col,
        treatment_value=treatment_value,
        cutoff_date=cutoff_date,
        verbose=True
    )
    
    # 2. Cost patterns (if available)
    if "cost_per_kg" in df.columns:
        print("\n>>> Analyzing cost patterns...")
        results["cost"] = run_full_statistical_analysis(
            df,
            value_col="cost_per_kg",
            treatment_col=treatment_col,
            treatment_value=treatment_value,
            cutoff_date=cutoff_date,
            verbose=True
        )
    
    # 3. Volume analysis by origin
    print("\n>>> Analyzing volume shifts by origin...")
    volume_by_origin = df.groupby([
        pd.to_datetime(df["Arrival Date"]).dt.to_period("M"),
        treatment_col
    ]).size().unstack(fill_value=0)
    
    print("\nMonthly shipment counts by origin (last 6 months):")
    print(volume_by_origin.tail(6))
    
    return results


def run_models_pipeline():
    """Run data prep + all prediction models."""
    print("\n" + "=" * 60)
    print("PREDICTION MODELS PIPELINE")
    print("=" * 60)
    
    # 1. Clean data
    df = run_cleaning()
    
    # 2. Engineer features
    df = run_feature_engineering()
    
    # 3. Train models
    run_delay_models()
    run_cost_models()
    
    # 4. Neural network (optional - slower)
    # run_neural_network()
    
    print("\n" + "=" * 60)
    print("MODELS PIPELINE COMPLETE")
    print("=" * 60)


def run_tariff_pipeline(cutoff_date: str = "2025-04-01"):
    """Run data prep + tariff impact analysis."""
    print("\n" + "=" * 60)
    print("TARIFF ANALYSIS PIPELINE")
    print("=" * 60)
    
    # 1. Clean data
    df = run_cleaning()
    
    # 2. Engineer features
    df = run_feature_engineering()
    
    # 3. Tariff analysis
    run_tariff_analysis(cutoff_date=cutoff_date)
    
    print("\n" + "=" * 60)
    print("TARIFF PIPELINE COMPLETE")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Footwear Import Analysis")
    
    # Data prep
    parser.add_argument("--clean", action="store_true", help="Run data cleaning")
    parser.add_argument("--features", action="store_true", help="Run feature engineering")
    
    # Prediction models
    parser.add_argument("--delay", action="store_true", help="Train delay prediction models")
    parser.add_argument("--cost", action="store_true", help="Train cost prediction models")
    parser.add_argument("--nn", action="store_true", help="Train neural network")
    
    # Tariff analysis
    parser.add_argument("--tariff", action="store_true", help="Run tariff impact analysis")
    
    # Full pipelines
    parser.add_argument("--all-models", action="store_true", help="Run full models pipeline")
    parser.add_argument("--all-tariff", action="store_true", help="Run full tariff analysis pipeline")
    
    # Options
    parser.add_argument("--input", type=str, help="Input CSV path")
    parser.add_argument("--raw-dir", type=str, help="Raw data directory")
    parser.add_argument("--ports-csv", type=str, help="Ports reference CSV")
    parser.add_argument("--nn-type", type=str, default="attention", 
                       choices=["basic", "embedding", "attention"],
                       help="Neural network architecture")
    parser.add_argument("--cutoff", type=str, default="2025-04-01",
                       help="Tariff policy cutoff date (YYYY-MM-DD)")
    parser.add_argument("--min-date", type=str, default="2022-07-01",
                       help="Minimum date for delay model (YYYY-MM-DD)")
    
    args = parser.parse_args()
    
    # If no args specified, show help
    if not any([args.clean, args.features, args.delay, args.cost, 
                args.nn, args.tariff, args.all_models, args.all_tariff]):
        parser.print_help()
        return
    
    # Full pipelines
    if args.all_models:
        run_models_pipeline()
        return
    
    if args.all_tariff:
        run_tariff_pipeline(cutoff_date=args.cutoff)
        return
    
    # Individual steps
    if args.clean:
        run_cleaning(raw_dir=args.raw_dir, ports_csv=args.ports_csv)
    
    if args.features:
        run_feature_engineering(input_csv=args.input)
    
    if args.tariff:
        run_tariff_analysis(input_csv=args.input, cutoff_date=args.cutoff)
    
    if args.delay:
        run_delay_models(input_csv=args.input, min_date=args.min_date)
    
    if args.cost:
        run_cost_models(input_csv=args.input)
    
    if args.nn:
        run_neural_network(input_csv=args.input, model_type=args.nn_type)


if __name__ == "__main__":
    main()
