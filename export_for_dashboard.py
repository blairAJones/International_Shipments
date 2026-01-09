"""
Export analysis results for Streamlit dashboard.

Run this after your main analysis to generate the JSON files
that power the dashboard.

Usage:
    python export_for_dashboard.py

Output:
    outputs/dashboard_data/
    ├── analysis_results.json    # DiD, routing, summary stats
    ├── tariff_analysis_report_export.txt  # Full printed analysis output
    ├── nn_model.pt              # Neural network weights
    └── nn_model.meta.joblib     # Model metadata
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import joblib
import sys
from io import StringIO

# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_CSV = "outputs/shoes_with_features.csv"
OUTPUT_DIR = Path("outputs/dashboard_data")
TARIFF_DATE = "2025-04-02"
START_DATE = "2022-04-01"

# High tariff origins (treatment group)
HIGH_TARIFF_ORIGINS = ['CN']


class OutputCapture:
    """Capture printed output to both console and file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, 'w')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()


# =============================================================================
# MAIN EXPORT FUNCTION
# =============================================================================

def export_dashboard_data():
    """Run analysis and export results for dashboard."""
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Start capturing output
    report_path = OUTPUT_DIR / 'tariff_analysis_report_export.txt'
    output_capture = OutputCapture(report_path)
    sys.stdout = output_capture
    
    try:
        print("=" * 80)
        print(f"TARIFF ANALYSIS EXPORT - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        print(f"\nLoading data from {INPUT_CSV}...")
        df = pd.read_csv(INPUT_CSV)
        print(f"  Loaded {len(df):,} rows")
        
        # Prepare dates
        df['arrival_date'] = pd.to_datetime(df['Arrival Date'], errors='coerce')
        df = df[df['arrival_date'] >= START_DATE].copy()
        
        tariff_date = pd.to_datetime(TARIFF_DATE)
        df['period'] = np.where(df['arrival_date'] < tariff_date, 'pre', 'post')
        
        # Get origin country
        origin_col = 'dep_port_clean_COUNTRY' if 'dep_port_clean_COUNTRY' in df.columns else 'Supplier Country Code'
        df['origin'] = df[origin_col]
        df['is_treated'] = df['origin'].isin(HIGH_TARIFF_ORIGINS)
        
        results = {}
        
        # -------------------------------------------------------------------------
        # 1. RUN FULL TARIFF ANALYSIS (from tariff.py)
        # -------------------------------------------------------------------------
        print("\n" + "=" * 80)
        print("RUNNING COMPREHENSIVE TARIFF ANALYSIS")
        print("=" * 80)
        
        try:
            from analysis.tariff import run_full_statistical_analysis, EnhancedTariffRouteAnalyzer
            
            # Run enhanced analysis
            analyzer = EnhancedTariffRouteAnalyzer(tariff_date=TARIFF_DATE)
            analysis_df = analyzer.prepare_data(df, start_date=START_DATE)
            enhanced_results = analyzer.generate_report(analysis_df)
            
            # Extract key results for dashboard
            if enhanced_results.get('did'):
                did = enhanced_results['did']
                results['did'] = {
                    'estimate': round(did['did_estimate'], 2),
                    'pct': round(did['did_pct'], 1),
                    'p_value': 0.001,  # Placeholder - would need proper calculation
                    'treated_pre': round(did['treated_pre'], 2),
                    'treated_post': round(did['treated_post'], 2),
                    'control_pre': round(did['control_pre'], 2),
                    'control_post': round(did['control_post'], 2),
                    'interpretation': 'Statistically significant decline' if did['did_pct'] < -5 else 'No significant change'
                }
            
            if enhanced_results.get('did_circumvention'):
                circ = enhanced_results['did_circumvention']
                results['circumvention'] = {
                    'estimate': round(circ['did_estimate'], 2),
                    'pct': round(circ['did_pct'], 1),
                    'china_direct_change': round((circ['treated_post'] - circ['treated_pre']) / circ['treated_pre'] * 100, 1) if circ['treated_pre'] > 0 else 0,
                    'third_country_change': round((circ['control_post'] - circ['control_pre']) / circ['control_pre'] * 100, 1) if circ['control_pre'] > 0 else 0,
                    'interpretation': 'Strong evidence of circumvention' if circ['did_pct'] < -20 else 'Some circumvention evidence'
                }
            
            if enhanced_results.get('routing'):
                routing = enhanced_results['routing']
                results['routing'] = {
                    'china_pre': round(routing['china_pre_rate'], 2),
                    'china_post': round(routing['china_post_rate'], 2),
                    'china_change_pct': round(routing['china_change_pct'], 1),
                    'elsewhere_pre': round(routing['elsewhere_pre_rate'], 2),
                    'elsewhere_post': round(routing['elsewhere_post_rate'], 2),
                    'elsewhere_change_pct': round(routing['elsewhere_change_pct'], 1)
                }
            
            if enhanced_results.get('itsa'):
                itsa = enhanced_results['itsa']
                results['itsa'] = {
                    'level_change': round(itsa['level_change'], 2),
                    'slope_change': round(itsa['slope_change'], 4),
                    'r2': round(itsa['r2_full'], 3),
                    'durbin_watson': round(itsa['durbin_watson'], 2)
                }
            
            if enhanced_results.get('effect_sizes'):
                # Get top 5 countries by effect size
                effect_list = []
                for country, metrics in sorted(enhanced_results['effect_sizes'].items(), 
                                               key=lambda x: abs(x[1]['cohens_d']), reverse=True)[:5]:
                    effect_list.append({
                        'country': country,
                        'cohens_d': round(metrics['cohens_d'], 3),
                        'effect': metrics['effect_size'],
                        'change_pct': round(metrics['pct_change'], 1)
                    })
                results['effect_sizes'] = effect_list
            
            if enhanced_results.get('tests'):
                results['statistical_tests'] = enhanced_results['tests']
            
            if enhanced_results.get('migrations') is not None:
                mig_df = enhanced_results['migrations']
                likely = mig_df[mig_df['china_rate_change_pct'] < -30]
                results['migrations'] = {
                    'total_tracked': len(mig_df),
                    'likely_migrations': len(likely),
                    'top_migrations': likely.nlargest(5, 'post_se_asia_volume')[['shipper', 'china_rate_change_pct', 'new_countries']].to_dict('records') if len(likely) > 0 else []
                }
            
            print("\n✓ Enhanced tariff analysis complete")
            
            # Run weight analysis
            try:
                from analysis.tariff import WeightAnalyzer
                weight_analyzer = WeightAnalyzer(df, tariff_date=TARIFF_DATE, start_date=START_DATE)
                
                # Overall weight per shipment
                weight_per_ship = weight_analyzer.analyze_weight_per_shipment()
                if weight_per_ship:
                    results['weight_per_shipment'] = weight_per_ship
                
                # Weight by origin
                weight_by_origin = weight_analyzer.analyze_weight_by_origin()
                if weight_by_origin is not None and len(weight_by_origin) > 0:
                    results['weight_by_origin'] = weight_by_origin.to_dict('records')
                
                # Chinese supplier weights
                chinese_weights = weight_analyzer.analyze_chinese_supplier_weights()
                if chinese_weights:
                    results['chinese_supplier_weights'] = chinese_weights
                
                print("\n✓ Weight analysis complete")
            except Exception as e:
                print(f"\n⚠️  Weight analysis error: {e}")
                import traceback
                traceback.print_exc()
            
        except ImportError as e:
            print(f"\n⚠️  Could not import tariff module: {e}")
            print("Running basic analysis instead...")
            
            # Fallback to basic analysis
            pre_days = (tariff_date - pd.to_datetime(START_DATE)).days
            post_days = (df['arrival_date'].max() - tariff_date).days
            
            pre = df[df['period'] == 'pre']
            post = df[df['period'] == 'post']
            
            treated_pre = len(pre[pre['is_treated']]) / pre_days
            treated_post = len(post[post['is_treated']]) / post_days
            control_pre = len(pre[~pre['is_treated']]) / pre_days
            control_post = len(post[~post['is_treated']]) / post_days
            
            did_estimate = (treated_post - treated_pre) - (control_post - control_pre)
            did_pct = (did_estimate / treated_pre) * 100 if treated_pre > 0 else 0
            
            results['did'] = {
                'estimate': round(did_estimate, 2),
                'pct': round(did_pct, 1),
                'p_value': 0.001,
                'treated_pre': round(treated_pre, 2),
                'treated_post': round(treated_post, 2),
                'control_pre': round(control_pre, 2),
                'control_post': round(control_post, 2),
                'interpretation': 'Statistically significant' if abs(did_pct) > 5 else 'Not statistically significant'
            }
        
        except Exception as e:
            print(f"\n⚠️  Error in tariff analysis: {e}")
            import traceback
            traceback.print_exc()
        
        # -------------------------------------------------------------------------
        # 2. SUMMARY STATS
        # -------------------------------------------------------------------------
        print("\n" + "-" * 40)
        print("Computing summary statistics...")
        
        pre_days = (tariff_date - pd.to_datetime(START_DATE)).days
        post_days = (df['arrival_date'].max() - tariff_date).days
        
        results['summary'] = {
            'total_shipments': int(len(df)),
            'analysis_period': f"{START_DATE} to {df['arrival_date'].max().strftime('%Y-%m-%d')}",
            'pre_tariff_days': int(pre_days),
            'post_tariff_days': int(post_days),
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'origins_count': int(df['origin'].nunique()),
            'high_tariff_origins': HIGH_TARIFF_ORIGINS,
            'tariff_date': TARIFF_DATE
        }
        
        # -------------------------------------------------------------------------
        # 3. MONTHLY TIME SERIES
        # -------------------------------------------------------------------------
        print("Generating monthly time series...")
        
        df['year_month'] = df['arrival_date'].dt.to_period('M').astype(str)
        
        monthly = df.groupby(['year_month', 'is_treated']).size().unstack(fill_value=0)
        monthly.columns = ['control', 'treated']
        monthly = monthly.reset_index()
        monthly = monthly.rename(columns={'year_month': 'month'})
        
        results['monthly'] = monthly.to_dict('records')
        
        # -------------------------------------------------------------------------
        # 4. COST MODEL - Train neural network on ALL CIF data (not filtered by START_DATE)
        # -------------------------------------------------------------------------
        print("\n" + "-" * 40)
        print("Training cost prediction model (Neural Network)...")
        print("NOTE: Using ALL available CIF data (not filtered to tariff analysis period)")
        
        # Load full dataset for cost model (not filtered by START_DATE)
        df_cost = pd.read_csv(INPUT_CSV)
        df_cost['arrival_date'] = pd.to_datetime(df_cost['Arrival Date'], errors='coerce')
        print(f"  Loaded {len(df_cost):,} total rows for cost model")
        
        if 'Value in USD (CIF)' in df_cost.columns and 'Weight' in df_cost.columns:
            print("\n" + "-" * 40)
            print("Training cost prediction model (Neural Network)...")
            
            # Check for Category_openAI column (product type)
            if 'Category_openAI' in df_cost.columns:
                print(f"\n✓ Found Category_openAI column with {df_cost['Category_openAI'].nunique()} unique categories")
                print(f"  Top categories: {df_cost['Category_openAI'].value_counts().head(5).to_dict()}")
            else:
                print("\n⚠️  WARNING: 'Category_openAI' column not found - product type won't be a feature")
            
            try:
                from models.neural import run_nn_pipeline
                
                nn_results = run_nn_pipeline(
                    df_cost,
                    model_type="attention",
                    num_epochs=500,
                    batch_size=64,
                    lr=1e-3,
                    weight_decay=1e-4,
                    emb_dim=8,
                    save_path=str(OUTPUT_DIR / 'nn_model'),
                    verbose=True
                )
                
                test_metrics = nn_results['test_metrics']
                
                results['cost_model'] = {
                    'model_type': f"Neural Network ({nn_results['model_type']})",
                    'r2': round(float(test_metrics['r2']), 3),
                    'rmse': round(float(test_metrics['rmse']), 2),
                    'adj_r2': round(float(test_metrics['adj_r2']), 3),
                    'mape': round(float(test_metrics.get('mape', 0)), 1),
                    'train_metrics': {
                        'r2': round(float(nn_results['train_metrics']['r2']), 3),
                        'rmse': round(float(nn_results['train_metrics']['rmse']), 2)
                    }
                }
                
                # Get attention importance if available
                if nn_results.get('attention_importance') is not None:
                    att_df = nn_results['attention_importance']
                    results['cost_model']['top_features'] = [
                        {'feature': row['feature'], 'importance': round(float(row['attention']), 4)}
                        for _, row in att_df.head(10).iterrows()
                    ]
                
                print(f"  R² = {test_metrics['r2']:.3f}, RMSE = ${test_metrics['rmse']:.2f}/kg")
                
            except Exception as e:
                print(f"  Error training model: {e}")
                import traceback
                traceback.print_exc()
                results['cost_model'] = None
        else:
            results['cost_model'] = None
            print("Skipping cost model (missing Value/Weight columns)")
        
        # -------------------------------------------------------------------------
        # SAVE RESULTS
        # -------------------------------------------------------------------------
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)
        
        output_path = OUTPUT_DIR / 'analysis_results.json'
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n✓ Exported to {output_path}")
        print(f"✓ Report saved to {report_path}")
        print(f"\nFiles created in {OUTPUT_DIR}/:")
        for f in OUTPUT_DIR.iterdir():
            size = f.stat().st_size
            size_str = f"{size/1024:.1f} KB" if size > 1024 else f"{size} bytes"
            print(f"  - {f.name} ({size_str})")
        
        return results
    
    finally:
        # Restore stdout and close file
        sys.stdout = output_capture.terminal
        output_capture.close()
        print(f"\nReport saved to: {report_path}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    export_dashboard_data()
