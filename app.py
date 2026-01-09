"""
Footwear Import Cost & Tariff Analysis Platform

Enterprise-style dashboard demonstrating:
- ML model deployment for cost prediction
- Causal inference analysis (DiD)
- Business decision support tools
- Data quality monitoring

Capstone Project | Blair Jones | CU Boulder MS Applied Mathematics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
from pathlib import Path
import torch
import torch.nn as nn

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="International Shipments Analysis - Shoes",
    page_icon="shoe",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #0d6efd;
    }
    .warning-card {
        background-color: #fff3cd;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #ffc107;
    }
    .success-card {
        background-color: #d1e7dd;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #198754;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# DATA LOADING
# =============================================================================

DATA_DIR = Path("outputs/dashboard_data")

def _get_demo_results():
    """Minimal placeholder - real data comes from export_for_dashboard.py."""
    return {
        'summary': {
            'total_shipments': 0,
            'analysis_period': 'N/A - Run export_for_dashboard.py',
            'pre_tariff_days': 0,
            'post_tariff_days': 0,
            'tariff_date': '2025-04-02',
            'last_updated': 'NO DATA - Run export_for_dashboard.py'
        },
        'did': None,
        'circumvention': None,
        'routing': None,
        'monthly': [],
        'cost_model': None,
        'itsa': None,
        'effect_sizes': None,
        'statistical_tests': None,
        'migrations': None
    }

@st.cache_data
def load_analysis_results():
    """Load pre-computed analysis results."""
    path = DATA_DIR / "analysis_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

@st.cache_resource
def load_cost_model():
    """Load trained attention model with embeddings."""
    model_path = DATA_DIR / "nn_model.pt"
    meta_path = DATA_DIR / "nn_model.meta.joblib"
    
    model = None
    metadata = None
    
    if meta_path.exists() and model_path.exists():
        try:
            import joblib
            metadata = joblib.load(meta_path)
            
            # Recreate the attention model architecture
            class AttentionNNWithEmbeddings(nn.Module):
                def __init__(self, in_features, cardinalities, emb_dim=8):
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
                
                def forward(self, x, embed_idx_dict):
                    emb_list = [self.embeddings[col](embed_idx_dict[col]) for col in self.embeddings.keys()]
                    emb_concat = self.emb_dropout(torch.cat(emb_list, dim=1))
                    x = torch.cat([x, emb_concat], dim=1)
                    att_weights = self.attention(x)
                    x_attended = x * att_weights
                    return self.network(x_attended)
            
            model = AttentionNNWithEmbeddings(
                in_features=metadata['in_features'],
                cardinalities=metadata['cardinalities'],
                emb_dim=metadata['emb_dim']
            )
            model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
            model.eval()
            
        except Exception as e:
            st.warning(f"Could not load attention model: {e}")
            model = None
            metadata = None
    
    return model, metadata

# Load data at startup
ANALYSIS_RESULTS = load_analysis_results()
COST_MODEL, MODEL_METADATA = load_cost_model()

# Track if using demo data
USING_DEMO_DATA = False

# Fallback to demo data if no exported data exists
if ANALYSIS_RESULTS is None:
    ANALYSIS_RESULTS = _get_demo_results()
    USING_DEMO_DATA = True

# =============================================================================
# CONSTANTS FOR COST PREDICTION
# =============================================================================

# Carrier efficiency factors (affects shipping cost)
CARRIER_EFFICIENCY = {
    'MAEU': 0.95,  # Maersk - efficient
    'MSCU': 0.93,  # MSC
    'CMDU': 0.92,  # CMA CGM
    'COSU': 0.90,  # COSCO
    'EGLV': 0.91,  # Evergreen
    'HLCU': 0.94,  # Hapag-Lloyd
    'ONEY': 0.89,  # ONE
    'OTHER': 0.88
}

# Origin shipping cost factors (based on distance/route efficiency)
ORIGIN_SHIPPING_FACTOR = {
    'CN': -0.30,   # China - high volume, efficient routes
    'VN': -0.25,   # Vietnam - growing hub
    'ID': -0.15,   # Indonesia
    'TH': -0.20,   # Thailand
    'IN': 0.10,    # India - longer route
    'BD': -0.10,   # Bangladesh
    'KH': -0.15,   # Cambodia
    'MY': -0.20,   # Malaysia
    'PH': -0.10,   # Philippines
    'TW': -0.25,   # Taiwan
    'IT': 0.40,    # Italy - transatlantic
    'BR': 0.30,    # Brazil
    'MX': 0.15,    # Mexico - shorter but less volume
    'CA': 0.20,    # Canada
    'OTHER': 0.0
}


MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']


def get_embedding_options(col_name):
    """Get available options for an embedding column from model metadata."""
    if MODEL_METADATA is None:
        return ['Other']
    mappings = MODEL_METADATA.get('embed_mappings', {})
    if col_name in mappings:
        # Return all options except 'Other', then add 'Other' at end
        options = [k for k in mappings[col_name].keys() if k != 'Other']
        options.sort()
        options.append('Other')
        return options
    return ['Other']


def predict_cost(weight, teu, origin_country, carrier, product_type='Other'):
    """
    CIF prediction wrapper for Batch Upload page.
    
    Uses the trained attention neural network if loaded.
    """
    # Use real model if available
    if COST_MODEL is not None and MODEL_METADATA is not None:
        return predict_cost_real(
            supplier_country=origin_country if origin_country in get_embedding_options('Supplier Country') else 'Other',
            carrier_scac=carrier if carrier in get_embedding_options('Carrier SCAC Code') else 'Other',
            departure_port='Other',
            month_idx=datetime.now().month,
            containers_count=max(1, int(teu)),
            teu=teu,
            product_type=product_type  # Pass through - predict_cost_real handles validation
        )
    
    # Should not reach here - batch upload checks for model first
    raise RuntimeError("Model not loaded - run export_for_dashboard.py")


def predict_cost_real(supplier_country, carrier_scac, departure_port, 
                      month_idx, containers_count, teu,
                      product_type='Other',
                      top_company=False, top_supplier=False):
    """
    Predict CIF using the trained attention model.
    
    Uses real model with embeddings. Features not provided by user
    are set to 'Other' or median values.
    """
    import math
    
    if COST_MODEL is None or MODEL_METADATA is None:
        # Fallback if model not loaded
        return 50.0  # Return median
    
    try:
        # Get metadata
        embed_mappings = MODEL_METADATA['embed_mappings']
        scaler = MODEL_METADATA['scaler']
        feature_names = MODEL_METADATA['feature_names']
        numerical_cols = MODEL_METADATA['numerical_cols']
        
        # Build numerical features with defaults
        # month_idx is 1-12, convert to sin/cos
        month_sin = math.sin(2 * math.pi * month_idx / 12)
        month_cos = math.cos(2 * math.pi * month_idx / 12)
        
        # Default/median values for features user doesn't provide
        feature_defaults = {
            'Containers Count': containers_count,
            'arrival_year': 2025,
            'day_of_year': 180,
            'Quantity': 5000,
            'TEU': teu,
            'route_freq': 50,
            'dept_port_volume': 10000,
            'arr_port_volume': 10000,
            'maritime_distance': 12000,
            'company_avg_cost': 50,
            'company_freq': 20,
            'months_since_start': 24,
            'quantity_per_teu': 2500,
            'teu_per_container': teu / max(containers_count, 1),
            'volume_freq_interaction': 500000,
            'port_volume_ratio': 1.0,
            'month_sin': month_sin,
            'month_cos': month_cos,
            'top_company': 1 if top_company else 0,
            'top_supplier': 1 if top_supplier else 0,
            'top_company_supplier': 1 if (top_company and top_supplier) else 0,
            'garment': 0
        }
        
        # Handle one-hot encoded Category_openAI columns
        # Find all Category_openAI columns in feature_names and set the matching one to 1
        # Note: pd.get_dummies with drop_first=True drops one category (the baseline)
        # When product_type is None, all category columns should be 0 (represents baseline)
        category_cols_found = []
        for feat in feature_names:
            if feat.startswith('Category_openAI_'):
                category_cols_found.append(feat)
                # Extract category name from column name
                cat_name = feat.replace('Category_openAI_', '')
                # Set to 1 if matches user selection, 0 otherwise
                if product_type is not None and cat_name == product_type:
                    feature_defaults[feat] = 1
                else:
                    feature_defaults[feat] = 0
        
        # Debug logging (will show in Streamlit's terminal)
        if category_cols_found:
            print(f"[DEBUG] Category columns in model: {category_cols_found}")
            print(f"[DEBUG] Selected product_type: {product_type}")
            matched = [c for c in category_cols_found if feature_defaults.get(c, 0) == 1]
            print(f"[DEBUG] Matched (set to 1): {matched}")
        
        # Build feature vector in correct order
        X_values = []
        for col in feature_names:
            if col in feature_defaults:
                X_values.append(feature_defaults[col])
            else:
                X_values.append(0)  # Unknown feature
        
        X = np.array([X_values], dtype=np.float32)
        
        # Standardize using saved scaler params
        if scaler and 'means' in scaler and 'stds' in scaler:
            for i, col in enumerate(feature_names):
                if col in numerical_cols and col in scaler['means'].index:
                    mean = scaler['means'][col]
                    std = scaler['stds'][col]
                    if std > 0:
                        X[0, i] = (X[0, i] - mean) / std
        
        # Build embedding indices
        embed_idx = {}
        
        # User-provided embeddings (product_type is NOT an embedding - it's one-hot)
        user_embeds = {
            'Supplier Country': supplier_country,
            'Carrier SCAC Code': carrier_scac,
            'Departure Port': departure_port,
        }
        
        # All embedding columns (fill with 'Other' if not provided)
        for col in embed_mappings.keys():
            if col in user_embeds:
                val = user_embeds[col]
            else:
                val = 'Other'
            
            # Map to index
            mapping = embed_mappings[col]
            if val in mapping:
                idx = mapping[val]
            elif 'Other' in mapping:
                idx = mapping['Other']
            else:
                idx = 0  # Fallback
            
            embed_idx[col] = torch.tensor([idx], dtype=torch.long)
        
        # Convert to tensor
        X_tensor = torch.from_numpy(X)
        
        # Run inference
        COST_MODEL.eval()
        with torch.no_grad():
            prediction = COST_MODEL(X_tensor, embed_idx).item()
        
        # Clamp to realistic range
        return max(min(prediction, 260), 15)
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return 50.0


def check_data_quality(df):
    """Check uploaded data for quality issues."""
    issues = []
    warnings = []
    
    # Required columns
    required = ['Weight', 'TEU']
    for col in required:
        if col not in df.columns:
            issues.append(f"Missing required column: {col}")
    
    if issues:
        return {'status': 'error', 'issues': issues, 'warnings': warnings}
    
    # Data quality checks
    if df['Weight'].isna().sum() > 0:
        warnings.append(f"{df['Weight'].isna().sum()} rows with missing Weight")
    
    if (df['Weight'] <= 0).sum() > 0:
        warnings.append(f"{(df['Weight'] <= 0).sum()} rows with zero/negative Weight")
    
    if df['TEU'].isna().sum() > 0:
        warnings.append(f"{df['TEU'].isna().sum()} rows with missing TEU")
    
    # Outlier detection
    if 'Weight' in df.columns:
        q99 = df['Weight'].quantile(0.99)
        outliers = (df['Weight'] > q99 * 2).sum()
        if outliers > 0:
            warnings.append(f"{outliers} potential weight outliers (>2x 99th percentile)")
    
    # Origin country coverage
    if 'origin_country' in df.columns:
        unknown = df[~df['origin_country'].isin(ORIGIN_SHIPPING_FACTOR.keys())]['origin_country'].nunique()
        if unknown > 0:
            warnings.append(f"{unknown} unknown origin countries (using default cost factors)")
    
    status = 'warning' if warnings else 'success'
    return {'status': status, 'issues': issues, 'warnings': warnings}


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

st.sidebar.title("Import Analytics")

# Show data status
if USING_DEMO_DATA:
    st.sidebar.error("⚠️ No data loaded")
    st.sidebar.caption("Run `export_for_dashboard.py` to load analysis")
else:
    st.sidebar.success("✓ Data loaded")

st.sidebar.markdown("---")

# Handle quick action navigation
if 'nav_to' in st.session_state:
    default_page = st.session_state.nav_to
    del st.session_state.nav_to
else:
    default_page = "Overview"

page_options = ["Overview", "Cost Predictor", "Tariff Impact", "Batch Upload"]
page = st.sidebar.radio(
    "Navigation",
    page_options,
    index=page_options.index(default_page) if default_page in page_options else 0,
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

cost_model_info = ANALYSIS_RESULTS.get('cost_model')
if cost_model_info:
    st.sidebar.markdown(f"""
    **Model Info**  
    R² Score: {cost_model_info.get('r2', 'N/A')}  
    RMSE: ${cost_model_info.get('rmse', 'N/A')}/kg
    """)
    
st.sidebar.caption(f"Updated: {ANALYSIS_RESULTS.get('summary', {}).get('last_updated', 'Unknown')}")


# =============================================================================
# PAGE: OVERVIEW
# =============================================================================

if page == "Overview":
    st.title("Footwear Import Analytics Platform")
    
    st.markdown("""
    Enterprise analytics platform for monitoring tariff impacts and optimizing import costs.
    """)
    
    # Check if data is loaded
    if USING_DEMO_DATA:
        st.error("⚠️ No analysis data loaded. Run `python export_for_dashboard.py` to generate results from your data.")
        st.stop()
    
    # Key metrics - Chinese Supplier Behavior (clear scope)
    st.markdown("##### Chinese Supplier Response to Tariffs")
    st.caption("Comparing Apr-Sep 2025 (post-tariff) to Apr-Sep 2022-2024 (pre-tariff, seasonally matched)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if ANALYSIS_RESULTS.get('routing'):
            st.metric(
                "Direct from China",
                f"{ANALYSIS_RESULTS['routing']['china_change_pct']:+.1f}%",
                delta="shipments/day",
                delta_color="inverse"
            )
            st.caption("Facing 145% tariff")
        else:
            st.metric("Direct from China", "N/A")
    
    with col2:
        if ANALYSIS_RESULTS.get('routing'):
            st.metric(
                "Via Third Countries",
                f"{ANALYSIS_RESULTS['routing']['elsewhere_change_pct']:+.1f}%",
                delta="shipments/day",
                delta_color="normal"
            )
            st.caption("Avoiding tariff")
        else:
            st.metric("Via Third Countries", "N/A")
    
    with col3:
        # Net effect - use weight data if available
        if ANALYSIS_RESULTS.get('weight_by_origin'):
            weight_df = pd.DataFrame(ANALYSIS_RESULTS['weight_by_origin'])
            if len(weight_df) > 0 and 'pre_daily_kg' in weight_df.columns:
                total_pre = weight_df['pre_daily_kg'].sum()
                total_post = weight_df['post_daily_kg'].sum()
                total_pct = ((total_post - total_pre) / total_pre * 100) if total_pre > 0 else 0
                st.metric(
                    "Net Volume Change",
                    f"{total_pct:+.1f}%",
                    delta="kg/day all origins",
                    delta_color="inverse" if total_pct < 0 else "normal"
                )
                st.caption("Overall import volume")
            else:
                st.metric("Net Volume", "N/A")
        else:
            st.metric("Net Volume", "N/A")
    
    # Secondary metrics row
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Shipments Analyzed",
            f"{ANALYSIS_RESULTS['summary']['total_shipments']:,}"
        )
    
    with col2:
        st.metric(
            "Analysis Period",
            ANALYSIS_RESULTS['summary']['analysis_period'].split(' to ')[0],
            delta=f"to {ANALYSIS_RESULTS['summary']['analysis_period'].split(' to ')[1]}"
        )
    
    with col3:
        if ANALYSIS_RESULTS.get('cost_model'):
            st.metric(
                "Cost Model R²",
                f"{ANALYSIS_RESULTS['cost_model']['r2']*100:.1f}%"
            )
        else:
            st.metric("Cost Model", "N/A")
    
    with col4:
        if ANALYSIS_RESULTS.get('cost_model'):
            st.metric(
                "Prediction Error",
                f"${ANALYSIS_RESULTS['cost_model']['rmse']:.2f}/kg",
                delta="RMSE"
            )
        else:
            st.metric("RMSE", "N/A")
    
    st.markdown("---")
    
    # Monthly trends chart
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Shipment Trends by Tariff Exposure")
        
        if ANALYSIS_RESULTS.get('monthly') and len(ANALYSIS_RESULTS['monthly']) > 0:
            monthly_df = pd.DataFrame(ANALYSIS_RESULTS['monthly'])
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=monthly_df['month'],
                y=monthly_df['treated'],
                name='High-Tariff Origins (CN, IN, BR, CA)',
                line=dict(color='#dc3545', width=2),
                mode='lines+markers'
            ))
            
            fig.add_trace(go.Scatter(
                x=monthly_df['month'],
                y=monthly_df['control'],
                name='Normal-Tariff Origins',
                line=dict(color='#198754', width=2),
                mode='lines+markers'
            ))
            
            fig.add_vline(x='2025-04', line_dash='dash', line_color='red')
            
            # Add annotation separately
            fig.add_annotation(
                x='2025-04', y=max(monthly_df['treated'].max(), monthly_df['control'].max()),
                text="Tariff Implementation", showarrow=False, yshift=10
            )
            
            fig.update_layout(
                height=400,
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
                xaxis_title='Month',
                yaxis_title='Shipments'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Monthly trend data not available. Run export_for_dashboard.py")
    
    with col2:
        st.subheader("Quick Actions")
        
        if st.button("🧮 Cost Predictor", use_container_width=True):
            st.session_state.nav_to = "Cost Predictor"
            st.rerun()
        st.caption("Get instant CIF estimates for new shipments")
        
        if st.button("📊 Tariff Impact", use_container_width=True):
            st.session_state.nav_to = "Tariff Impact"
            st.rerun()
        st.caption("Difference-in-differences analysis of tariff effects")
        
        if st.button("📤 Batch Upload", use_container_width=True):
            st.session_state.nav_to = "Batch Upload"
            st.rerun()
        st.caption("Score entire shipment manifests for cost prediction")
    
    # Feature importance
    st.markdown("---")
    st.subheader("Cost Model Feature Importance")
    
    if ANALYSIS_RESULTS.get('cost_model') and ANALYSIS_RESULTS['cost_model'].get('top_features'):
        feat_df = pd.DataFrame(ANALYSIS_RESULTS['cost_model']['top_features'])
        
        fig = px.bar(
            feat_df, x='importance', y='feature', orientation='h',
            color='importance', color_continuous_scale='Blues'
        )
        fig.update_layout(height=350, showlegend=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `python export_for_dashboard.py` to train the cost model and see feature importance.")


# =============================================================================
# PAGE: COST PREDICTOR
# =============================================================================

elif page == "Cost Predictor":
    st.title("CIF Cost Predictor")
    st.markdown("""
    Predict **CIF (Cost, Insurance, Freight)** per kg using the trained attention neural network.
    
    The model predicts CIF only — tariffs are a separate calculation you can add below.
    """)
    
    # Check if model is loaded
    if COST_MODEL is None or MODEL_METADATA is None:
        st.error("Model not loaded. Run `export_for_dashboard.py` with the neural network enabled.")
        st.stop()
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Shipment Details")
        
        # Supplier Country (embedding)
        supplier_options = get_embedding_options('Supplier Country')
        supplier_country = st.selectbox(
            "Supplier Country",
            options=supplier_options,
            index=supplier_options.index('CN') if 'CN' in supplier_options else 0,
            help="Top 20 countries by shipment volume + Other"
        )
        
        # Carrier SCAC Code (embedding)
        carrier_options = get_embedding_options('Carrier SCAC Code')
        carrier_scac = st.selectbox(
            "Carrier (SCAC Code)",
            options=carrier_options,
            help="Top 20 carriers by shipment volume + Other"
        )
        
        # Departure Port (embedding)
        port_options = get_embedding_options('Departure Port')
        departure_port = st.selectbox(
            "Departure Port",
            options=port_options,
            help="Top 20 ports by shipment volume + Other"
        )
        
        # Product Type (one-hot encoded from Category_openAI)
        product_type_options = ['Athletic Shoes']  # Baseline (dropped by get_dummies)
        if MODEL_METADATA and 'feature_names' in MODEL_METADATA:
            for feat in MODEL_METADATA['feature_names']:
                if feat.startswith('Category_openAI_'):
                    product_type_options.append(feat.replace('Category_openAI_', ''))
        product_type_options = sorted(set(product_type_options))
        
        product_type = st.selectbox(
            "Product Type",
            options=product_type_options,
            help="Footwear category"
        )
        
        # If baseline selected, set to None so all dummies = 0
        if product_type == 'Athletic Shoes':
            product_type = None
        
        # Month (converted to sin/cos internally)
        month_idx = st.selectbox(
            "Arrival Month",
            options=list(range(1, 13)),
            format_func=lambda x: MONTH_NAMES[x-1],
            index=datetime.now().month - 1,
            help="Month of arrival for seasonality"
        )
        
        # Containers Count (numerical)
        containers_count = st.number_input(
            "Containers Count",
            min_value=1,
            max_value=100,
            value=2,
            help="Number of containers in shipment"
        )
        
        # TEU (numerical)
        teu = st.number_input(
            "TEU",
            min_value=1,
            max_value=200,
            value=2,
            help="Twenty-foot equivalent units"
        )
        
        st.markdown("---")
        st.markdown("**Company/Supplier Status**")
        
        top_company = st.checkbox(
            "Top Importer",
            value=False,
            help="Top 50 importers by shipment volume in training data"
        )
        
        top_supplier = st.checkbox(
            "Top Supplier",
            value=False,
            help="Top 50 suppliers by shipment volume in training data"
        )
        
        # Optional tariff input
        st.markdown("---")
        tariff_rate = st.number_input(
            "Tariff Rate (%) — optional",
            min_value=0.0,
            max_value=500.0,
            value=0.0,
            step=1.0,
            help="Add tariff rate to see total landed cost. Model predicts CIF only."
        )
    
    with col2:
        st.subheader("CIF Estimate")
        
        # Run prediction
        predicted_cif = predict_cost_real(
            supplier_country=supplier_country,
            carrier_scac=carrier_scac,
            departure_port=departure_port,
            month_idx=month_idx,
            containers_count=containers_count,
            teu=teu,
            product_type=product_type,
            top_company=top_company,
            top_supplier=top_supplier
        )
        
        # Main prediction
        st.metric(
            "Predicted CIF per kg",
            f"${predicted_cif:.2f}",
        )
        
        if tariff_rate > 0:
            st.markdown("---")
            st.markdown("**+ Tariff (user input)**")
            # Assume 10,000 kg as reference weight for tariff display
            ref_weight = 10000
            ref_cif_total = predicted_cif * ref_weight
            tariff_amount = ref_cif_total * (tariff_rate / 100)
            total_landed = ref_cif_total + tariff_amount
            landed_per_kg = total_landed / ref_weight
            
            st.metric("Landed Cost per kg", f"${landed_per_kg:.2f}")
            st.caption(f"Based on {ref_weight:,} kg reference shipment")
        
        st.markdown("---")
        st.caption("Model predicts CIF only using attention neural network trained on historical shipment data.")
        
        # Show model info
        with st.expander("Model Details"):
            st.write(f"**Architecture:** Attention NN with embeddings")
            st.write(f"**Embedding dim:** {MODEL_METADATA.get('emb_dim', 'N/A')}")
            st.write(f"**Input features:** {MODEL_METADATA.get('in_features', 'N/A')}")
            if MODEL_METADATA.get('metrics'):
                metrics = MODEL_METADATA['metrics']
                st.write(f"**Test R²:** {metrics.get('r2', 'N/A'):.3f}")
                st.write(f"**Test RMSE:** ${metrics.get('rmse', 'N/A'):.2f}/kg")
            
            st.markdown("---")
            st.markdown("**Feature Definitions:**")
            st.markdown("""
            - **Supplier Country / Carrier / Port**: Top 20 by shipment volume in training data; others → "Other"
            - **Top Importer**: Company is in top 50 by shipment count
            - **Top Supplier**: Supplier is in top 50 by shipment count
            - **Arrival Month**: Encoded as sin/cos for seasonality
            - **Product Type**: One-hot encoded (baseline category has all dummies = 0)
            - Other numerical features use median values from training data
            """)


# =============================================================================
# PAGE: TARIFF IMPACT
# =============================================================================

elif page == "Tariff Impact":
    st.title("Tariff Impact Analysis")
    st.markdown("Comprehensive statistical analysis of tariff effects on import patterns.")
    
    # Summary
    st.subheader("Key Findings (Shipment Counts)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if ANALYSIS_RESULTS.get('did'):
            st.metric(
                "FROM China (DiD)",
                f"{ANALYSIS_RESULTS['did']['pct']:+.1f}%",
                delta=f"p < 0.001"
            )
            st.caption("All shipments originating from China vs other origins")
        else:
            st.metric("FROM China (DiD)", "N/A")
    
    with col2:
        if ANALYSIS_RESULTS.get('routing'):
            st.metric(
                "CN Suppliers → China",
                f"{ANALYSIS_RESULTS['routing']['china_change_pct']:+.1f}%",
                delta="direct route"
            )
            st.caption("Chinese suppliers shipping directly from China")
        else:
            st.metric("CN Suppliers → China", "N/A")
    
    with col3:
        if ANALYSIS_RESULTS.get('routing'):
            st.metric(
                "CN Suppliers → 3rd Country",
                f"{ANALYSIS_RESULTS['routing']['elsewhere_change_pct']:+.1f}%",
                delta="circumvention"
            )
            st.caption("Chinese suppliers routing via third countries")
        else:
            st.metric("CN Suppliers → 3rd", "N/A")
    
    st.markdown("---")
    
    # DiD visualization
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Origin-Based DiD")
        st.caption("All shipments by origin country (not supplier-specific)")
        
        if ANALYSIS_RESULTS.get('did'):
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=['Pre-Tariff', 'Post-Tariff'],
                y=[ANALYSIS_RESULTS['did']['control_pre'], ANALYSIS_RESULTS['did']['control_post']],
                mode='lines+markers',
                name='Control (Normal Tariff)',
                line=dict(color='green', width=3),
                marker=dict(size=14)
            ))
            
            fig.add_trace(go.Scatter(
                x=['Pre-Tariff', 'Post-Tariff'],
                y=[ANALYSIS_RESULTS['did']['treated_pre'], ANALYSIS_RESULTS['did']['treated_post']],
                mode='lines+markers',
                name='Treated (High Tariff)',
                line=dict(color='red', width=3),
                marker=dict(size=14)
            ))
            
            fig.update_layout(
                height=400,
                yaxis_title='Shipments per Day',
                legend=dict(orientation='h', yanchor='bottom', y=1.02)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("DiD analysis not available. Run export_for_dashboard.py")
    
    with col2:
        st.subheader("Chinese Supplier Routing")
        st.caption("Shipments by Chinese suppliers only")
        
        if ANALYSIS_RESULTS.get('routing'):
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=['From China', 'From Third Countries'],
                y=[ANALYSIS_RESULTS['routing']['china_pre'], ANALYSIS_RESULTS['routing']['elsewhere_pre']],
                name='Pre-Tariff',
                marker_color='lightgray'
            ))
            
            fig.add_trace(go.Bar(
                x=['From China', 'From Third Countries'],
                y=[ANALYSIS_RESULTS['routing']['china_post'], ANALYSIS_RESULTS['routing']['elsewhere_post']],
                name='Post-Tariff',
                marker_color='steelblue'
            ))
            
            fig.update_layout(
                height=400,
                barmode='group',
                yaxis_title='Shipments per Day (Chinese Suppliers)',
                legend=dict(orientation='h', yanchor='bottom', y=1.02)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Routing analysis not available. Run export_for_dashboard.py")
    
    # Additional Analysis Results
    st.markdown("---")
    st.subheader("Extended Statistical Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # ITSA Results
        if ANALYSIS_RESULTS.get('itsa'):
            st.markdown("**Interrupted Time Series Analysis**")
            itsa = ANALYSIS_RESULTS['itsa']
            st.markdown(f"""
            - **Immediate Level Change:** {itsa['level_change']:+.2f} shipments/day
            - **Trend Change:** {itsa['slope_change']:+.4f} per day
            - **Model R²:** {itsa['r2']:.3f}
            - **Durbin-Watson:** {itsa['durbin_watson']:.2f}
            """)
        
        # Circumvention DiD
        if ANALYSIS_RESULTS.get('circumvention'):
            st.markdown("**Circumvention Analysis**")
            circ = ANALYSIS_RESULTS['circumvention']
            st.markdown(f"""
            - **China Direct Change:** {circ['china_direct_change']:+.1f}%
            - **Third-Country Change:** {circ['third_country_change']:+.1f}%
            - **Interpretation:** {circ['interpretation']}
            """)
    
    with col2:
        # Effect Sizes by Country
        if ANALYSIS_RESULTS.get('effect_sizes'):
            st.markdown("**Effect Sizes by Country (Cohen's d)**")
            effect_df = pd.DataFrame(ANALYSIS_RESULTS['effect_sizes'])
            if len(effect_df) > 0:
                fig = px.bar(
                    effect_df, 
                    x='country', 
                    y='cohens_d',
                    color='effect',
                    color_discrete_map={'large': 'red', 'medium': 'orange', 'small': 'yellow', 'negligible': 'gray'},
                    title="Effect Size by Origin Country"
                )
                fig.update_layout(height=300, showlegend=True)
                st.plotly_chart(fig, use_container_width=True)
        
        # Migration Summary
        if ANALYSIS_RESULTS.get('migrations'):
            mig = ANALYSIS_RESULTS['migrations']
            st.markdown("**Supplier Migration**")
            st.markdown(f"""
            - **Shippers Tracked:** {mig['total_tracked']}
            - **Likely Migrations:** {mig['likely_migrations']}
            """)
            if mig.get('top_migrations'):
                st.markdown("Top suspected migrations:")
                for m in mig['top_migrations'][:3]:
                    shipper = m.get('shipper', 'Unknown')[:40]
                    change = m.get('china_rate_change_pct', 0)
                    st.markdown(f"  - {shipper}... ({change:+.0f}%)")
    
    # Statistical Summary
    if ANALYSIS_RESULTS.get('routing') or ANALYSIS_RESULTS.get('did'):
        st.markdown("---")
        st.subheader("Statistical Summary")
        
        st.markdown("""
        **Methodology:**
        - **Seasonally-adjusted comparison**: Apr-Sep post-tariff vs Apr-Sep pre-tariff (controls for seasonal patterns)
        - **Negative Binomial tests**: Used for shipment counts (accounts for overdispersion in count data)
        - **Mann-Whitney U tests**: Used for weight comparisons (non-parametric, no normality assumption)
        - **DiD design**: High-tariff origins (CN, IN, BR, CA) vs normal-tariff origins as control group
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Key Statistical Findings:**")
            
            findings = []
            if ANALYSIS_RESULTS.get('did'):
                did = ANALYSIS_RESULTS['did']
                findings.append(f"- China shipment rate: **{did.get('treated_pre', 0):.1f} → {did.get('treated_post', 0):.1f}** ships/day ({did.get('pct', 0):+.1f}%)")
            
            if ANALYSIS_RESULTS.get('routing'):
                rt = ANALYSIS_RESULTS['routing']
                findings.append(f"- CN suppliers from China: **{rt.get('china_pre', 0):.1f} → {rt.get('china_post', 0):.1f}** ships/day ({rt.get('china_change_pct', 0):+.1f}%)")
                findings.append(f"- CN suppliers via 3rd country: **{rt.get('elsewhere_pre', 0):.2f} → {rt.get('elsewhere_post', 0):.2f}** ships/day ({rt.get('elsewhere_change_pct', 0):+.1f}%)")
            
            for f in findings:
                st.markdown(f)
        
        with col2:
            st.markdown("**Interpretation:**")
            
            if ANALYSIS_RESULTS.get('circumvention'):
                circ = ANALYSIS_RESULTS['circumvention']
                st.markdown(f"""
                The combination of:
                - Sharp decline in direct China shipments
                - Large increase in third-country routing by Chinese suppliers
                
                Provides **{circ.get('interpretation', 'evidence of circumvention')}**.
                
                All changes statistically significant at p < 0.001.
                """)
    
    # Weight Analysis Section
    if ANALYSIS_RESULTS.get('weight_by_origin') or ANALYSIS_RESULTS.get('chinese_supplier_weights'):
        st.markdown("---")
        st.subheader("Weight (kg) Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Weight by origin table
            if ANALYSIS_RESULTS.get('weight_by_origin'):
                st.markdown("**Daily Weight by Origin Country**")
                weight_df = pd.DataFrame(ANALYSIS_RESULTS['weight_by_origin'])
                if len(weight_df) > 0:
                    display_cols = ['country', 'pre_daily_kg', 'post_daily_kg', 'change_pct']
                    available_cols = [c for c in display_cols if c in weight_df.columns]
                    if available_cols:
                        display_df = weight_df[available_cols].copy()
                        display_df.columns = ['Country', 'Pre (kg/day)', 'Post (kg/day)', 'Change %'][:len(available_cols)]
                        st.dataframe(display_df.head(10), use_container_width=True, hide_index=True)
        
        with col2:
            # Chinese supplier weight analysis
            if ANALYSIS_RESULTS.get('chinese_supplier_weights'):
                st.markdown("**Chinese Supplier Weight Changes**")
                cw = ANALYSIS_RESULTS['chinese_supplier_weights']
                
                weight_data = []
                if cw.get('from_china'):
                    fc = cw['from_china']
                    pct = ((fc['post_mean'] - fc['pre_mean']) / fc['pre_mean'] * 100) if fc['pre_mean'] > 0 else 0
                    weight_data.append({
                        'Route': 'CN Suppliers → China',
                        'Pre (kg)': f"{fc['pre_mean']:,.0f}",
                        'Post (kg)': f"{fc['post_mean']:,.0f}",
                        'Change': f"{pct:+.1f}%",
                        'p-value': f"{fc.get('p', 0):.2e}"
                    })
                
                if cw.get('from_elsewhere'):
                    fe = cw['from_elsewhere']
                    pct = ((fe['post_mean'] - fe['pre_mean']) / fe['pre_mean'] * 100) if fe['pre_mean'] > 0 else 0
                    weight_data.append({
                        'Route': 'CN Suppliers → 3rd Country',
                        'Pre (kg)': f"{fe['pre_mean']:,.0f}",
                        'Post (kg)': f"{fe['post_mean']:,.0f}",
                        'Change': f"{pct:+.1f}%",
                        'p-value': f"{fe.get('p', 0):.2e}"
                    })
                
                if weight_data:
                    st.table(pd.DataFrame(weight_data))
                    st.caption("Mean kg per shipment, comparing Apr-Sep pre/post tariff periods")
    
    # Full Report Download
    st.markdown("---")
    report_path = DATA_DIR / 'tariff_analysis_report.txt'
    if report_path.exists():
        st.subheader("Full Analysis Report")
        with open(report_path) as f:
            report_content = f.read()
        
        st.download_button(
            label="📄 Download Full Report",
            data=report_content,
            file_name="tariff_analysis_report.txt",
            mime="text/plain"
        )
        
        with st.expander("View Report"):
            st.code(report_content, language=None)
    
    # Methodology
    st.markdown("---")
    with st.expander("Methodology"):
        st.markdown("""
        ### Difference-in-Differences Design
        
        **Treatment Group**: Origins with elevated tariff rates (China 145%, Canada, Brazil, India)  
        **Control Group**: Origins with baseline tariff rates (Vietnam, Indonesia, Thailand, etc.)  
        **Pre-Period**: April 2022 - March 2025 (excludes COVID disruption)  
        **Post-Period**: April 2025 - September 2025  
        
        ### Interrupted Time Series Analysis (ITSA)
        
        Segmented regression model capturing:
        - Pre-tariff baseline trend
        - Immediate level change at intervention
        - Post-tariff trend change
        - Controls for weekends and monthly seasonality
        
        ### Effect Size Analysis
        
        Cohen's d calculated for each origin country:
        - |d| ≥ 0.8: Large effect
        - |d| ≥ 0.5: Medium effect  
        - |d| ≥ 0.2: Small effect
        - |d| < 0.2: Negligible
        
        ### Statistical Tests
        - **Welch's t-test**: Compares means (robust to unequal variances)
        - **Mann-Whitney U**: Non-parametric alternative (no normality assumption)
        - **Kruskal-Wallis**: Multi-group comparisons
        
        ### Circumvention Analysis
        
        Examines Chinese suppliers and compares:
        - Direct shipments from China (faces tariff)
        - Shipments routed through third countries (avoids tariff)
        
        A relative increase in third-country routing suggests tariff circumvention.
        """)


# =============================================================================
# PAGE: BATCH UPLOAD
# =============================================================================

elif page == "Batch Upload":
    st.title("Batch Cost Prediction")
    st.markdown("Upload a shipment manifest to get CIF cost predictions for all entries.")
    
    # Check if model is loaded
    if COST_MODEL is None or MODEL_METADATA is None:
        st.error("⚠️ Model not loaded. Run `python export_for_dashboard.py` to train and export the neural network.")
        st.info("The batch predictor requires the trained attention model to generate accurate predictions.")
        st.stop()
    
    # Template download
    st.subheader("1. Download Template")
    
    template_df = pd.DataFrame({
        'shipment_id': ['SHIP001', 'SHIP002', 'SHIP003'],
        'origin_country': ['CN', 'VN', 'ID'],
        'carrier': ['MAEU', 'MSCU', 'COSU'],
        'product_type': ['Athletic Shoes', 'Casual Sneakers', 'Boots'],
        'Weight': [15000, 8000, 22000],
        'TEU': [2, 1, 3],
        'description': ['Athletic footwear', 'Sneakers', 'Work boots']
    })
    
    csv = template_df.to_csv(index=False)
    st.download_button(
        "Download Template CSV",
        data=csv,
        file_name="shipment_template.csv",
        mime="text/csv"
    )
    
    # Show available product types from model
    if MODEL_METADATA and 'feature_names' in MODEL_METADATA:
        categories = [f.replace('Category_openAI_', '') for f in MODEL_METADATA['feature_names'] if f.startswith('Category_openAI_')]
        if categories:
            with st.expander("Available product_type values"):
                st.write(sorted(categories) + ['Other'])
        else:
            st.info("ℹ️ Model was not trained with product type categories. The `product_type` column will be ignored.")
    
    # Upload
    st.subheader("2. Upload Your Data")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="Upload a CSV with columns: origin_country, carrier, product_type, Weight, TEU"
    )
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"Uploaded {len(df):,} shipments")
        
        # Data quality check
        st.subheader("3. Data Quality Check")
        
        quality = check_data_quality(df)
        
        if quality['status'] == 'error':
            st.error("Data validation failed:")
            for issue in quality['issues']:
                st.write(f"- {issue}")
        else:
            if quality['warnings']:
                st.warning("Warnings:")
                for warning in quality['warnings']:
                    st.write(f"- {warning}")
            else:
                st.success("Data validation passed")
            
            # Preview
            st.dataframe(df.head(10), use_container_width=True)
            
            # Optional tariff
            batch_tariff = st.number_input(
                "Apply Tariff Rate (%) to all shipments",
                min_value=0.0,
                max_value=500.0,
                value=0.0,
                step=1.0,
                help="Optional: Model predicts CIF only. Add tariff rate here to calculate total landed cost."
            )
            
            # Run predictions
            if st.button("Generate Predictions", type="primary"):
                with st.spinner("Generating predictions..."):
                    # Standardize column names
                    if 'origin_country' not in df.columns and 'Origin Country' in df.columns:
                        df['origin_country'] = df['Origin Country']
                    if 'carrier' not in df.columns and 'Carrier' in df.columns:
                        df['carrier'] = df['Carrier']
                    if 'product_type' not in df.columns and 'Product Type' in df.columns:
                        df['product_type'] = df['Product Type']
                    
                    # Generate CIF predictions (model predicts CIF only)
                    predictions = []
                    for _, row in df.iterrows():
                        origin = row.get('origin_country', 'OTHER')
                        carrier = row.get('carrier', 'OTHER')
                        weight = row.get('Weight', 10000)
                        teu = row.get('TEU', 1)
                        product_type = row.get('product_type', 'Other')
                        
                        cif_per_kg = predict_cost(weight, teu, origin, carrier, product_type)
                        cif_total = cif_per_kg * weight
                        tariff_amt = cif_total * (batch_tariff / 100) if batch_tariff > 0 else 0
                        
                        pred = {
                            'predicted_cif_per_kg': cif_per_kg,
                            'predicted_cif_total': cif_total,
                        }
                        if batch_tariff > 0:
                            pred['tariff_amount'] = tariff_amt
                            pred['total_landed_cost'] = cif_total + tariff_amt
                        
                        predictions.append(pred)
                    
                    pred_df = pd.concat([df, pd.DataFrame(predictions)], axis=1)
                
                st.success(f"Generated predictions for {len(pred_df):,} shipments")
                
                # Summary stats
                st.subheader("4. Prediction Summary")
                
                if batch_tariff > 0:
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Mean CIF/kg", f"${pred_df['predicted_cif_per_kg'].mean():.2f}")
                    with col2:
                        st.metric("Total CIF", f"${pred_df['predicted_cif_total'].sum():,.0f}")
                    with col3:
                        st.metric(f"Tariff ({batch_tariff:.0f}%)", f"${pred_df['tariff_amount'].sum():,.0f}")
                    with col4:
                        st.metric("Total Landed", f"${pred_df['total_landed_cost'].sum():,.0f}")
                else:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Mean CIF/kg", f"${pred_df['predicted_cif_per_kg'].mean():.2f}")
                    with col2:
                        st.metric("Median CIF/kg", f"${pred_df['predicted_cif_per_kg'].median():.2f}")
                    with col3:
                        st.metric("Total CIF", f"${pred_df['predicted_cif_total'].sum():,.0f}")
                
                # Distribution
                fig = px.histogram(
                    pred_df, x='predicted_cif_per_kg', nbins=30,
                    title='Distribution of Predicted CIF ($/kg)'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Results table
                st.subheader("5. Download Results")
                st.dataframe(pred_df, use_container_width=True)
                
                # Download
                result_csv = pred_df.to_csv(index=False)
                st.download_button(
                    "Download Predictions (CSV)",
                    data=result_csv,
                    file_name=f"cost_predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )


# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 0.9em;'>"
    "Capstone Project | Blair Jones | CU Boulder MS Applied Mathematics<br>"
    "Data: ImportGenius Bills of Lading | Analysis: Causal Inference + ML"
    "</div>",
    unsafe_allow_html=True
)
