"""
Tariff impact analysis for footwear imports.

Comprehensive analysis including:
- Difference-in-differences (DiD) analysis
- Interrupted time series analysis (ITSA)
- Seasonal decomposition (STL)
- Effect size calculations (Cohen's d)
- Supplier migration tracking
- Chinese supplier routing analysis
- Weight analysis
- Mann-Whitney U tests
- Kruskal-Wallis tests
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mannwhitneyu, kruskal, ttest_ind, levene
from sklearn.linear_model import LinearRegression
from typing import Optional, Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# BASIC STATISTICAL TESTS
# =============================================================================

def mann_kendall_test(x: np.ndarray) -> Tuple[float, float]:
    """
    Mann-Kendall trend test for monotonic trend in time series.
    
    Args:
        x: Array of values
        
    Returns:
        Tuple of (z-statistic, p-value)
    """
    n = len(x)
    s = 0
    
    for k in range(n - 1):
        for j in range(k + 1, n):
            s += np.sign(x[j] - x[k])
    
    unique, counts = np.unique(x, return_counts=True)
    ties = counts[counts > 1]
    
    var_s = (n * (n - 1) * (2 * n + 5)) / 18
    if len(ties) > 0:
        var_s -= sum(t * (t - 1) * (2 * t + 5) for t in ties) / 18
    
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p_value


def run_mann_whitney(
    group1: np.ndarray,
    group2: np.ndarray,
    group1_name: str = "Group 1",
    group2_name: str = "Group 2",
    verbose: bool = True
) -> Dict:
    """Mann-Whitney U test for comparing two groups."""
    group1 = group1[~np.isnan(group1)]
    group2 = group2[~np.isnan(group2)]
    
    u_stat, p_value = mannwhitneyu(group1, group2, alternative="two-sided")
    
    n1, n2 = len(group1), len(group2)
    effect_size = 1 - (2 * u_stat) / (n1 * n2)
    
    result = {
        "u_statistic": u_stat,
        "p_value": p_value,
        "effect_size": effect_size,
        "significant": p_value < 0.05,
        "group1_median": np.median(group1),
        "group2_median": np.median(group2),
        "group1_n": n1,
        "group2_n": n2
    }
    
    if verbose:
        print(f"\n--- Mann-Whitney U Test ---")
        print(f"{group1_name} (n={n1}): median = {result['group1_median']:.3f}")
        print(f"{group2_name} (n={n2}): median = {result['group2_median']:.3f}")
        print(f"U-statistic: {u_stat:.1f}")
        print(f"p-value: {p_value:.4f}")
        print(f"Effect size (r): {effect_size:.3f}")
        print("✓ SIGNIFICANT DIFFERENCE" if result["significant"] else "✗ No significant difference")
    
    return result


def run_kruskal_wallis(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    verbose: bool = True
) -> Dict:
    """Kruskal-Wallis H-test for comparing multiple groups."""
    groups = [
        group[value_col].dropna().values 
        for name, group in df.groupby(group_col)
    ]
    
    h_stat, p_value = kruskal(*groups)
    group_stats = df.groupby(group_col)[value_col].agg(["median", "mean", "std", "count"])
    
    result = {
        "h_statistic": h_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
        "group_stats": group_stats
    }
    
    if verbose:
        print(f"\n--- Kruskal-Wallis Test: {value_col} by {group_col} ---")
        print(f"H-statistic: {h_stat:.3f}")
        print(f"p-value: {p_value:.4f}")
        
        if result["significant"]:
            print("✓ SIGNIFICANT: Groups differ")
            print(f"\nGroup medians:")
            for idx, row in group_stats.iterrows():
                print(f"  {idx}: {row['median']:.3f}")
        else:
            print("✗ No significant difference between groups")
    
    return result


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> Tuple[float, str]:
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    d = (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0
    
    if abs(d) >= 0.8:
        effect = "large"
    elif abs(d) >= 0.5:
        effect = "medium"
    elif abs(d) >= 0.2:
        effect = "small"
    else:
        effect = "negligible"
    
    return d, effect


# =============================================================================
# ENHANCED TARIFF ROUTE ANALYZER
# =============================================================================

class EnhancedTariffRouteAnalyzer:
    """
    Comprehensive tariff impact analysis with:
    - Seasonal adjustment (STL decomposition)
    - Difference-in-differences analysis
    - Interrupted time series analysis
    - Effect size calculations
    - Supplier migration tracking
    - Chinese supplier routing analysis
    """
    
    def __init__(self, tariff_date: str = '2025-04-02'):
        self.tariff_dates = {'reciprocal_tariffs': tariff_date}
        self.tariff_date = pd.to_datetime(tariff_date)
        self.pre_days = None
        self.post_days = None
        self.analysis_df = None
    
    def prepare_data(self, df: pd.DataFrame, start_date: str = '2022-04-01') -> pd.DataFrame:
        """Prepare data for tariff analysis."""
        analysis_df = df.copy()
        analysis_df['arrival_date'] = pd.to_datetime(analysis_df['Arrival Date'], errors='coerce')
        analysis_df = analysis_df[analysis_df['arrival_date'] >= start_date].copy()
        
        print(f"\nFiltered to data from {start_date} onwards")
        
        # Time features
        analysis_df['year_month'] = analysis_df['arrival_date'].dt.to_period('M')
        analysis_df['day_of_week'] = analysis_df['arrival_date'].dt.dayofweek
        analysis_df['month'] = analysis_df['arrival_date'].dt.month
        analysis_df['year'] = analysis_df['arrival_date'].dt.year
        
        # Period indicators
        analysis_df['period'] = 'pre_tariff'
        analysis_df.loc[analysis_df['arrival_date'] >= self.tariff_date, 'period'] = 'post_tariff'
        analysis_df['post_tariff'] = (analysis_df['period'] == 'post_tariff').astype(int)
        
        # Calculate period lengths
        pre_data = analysis_df[analysis_df['period'] == 'pre_tariff']
        post_data = analysis_df[analysis_df['period'] == 'post_tariff']
        
        self.pre_days = (pre_data['arrival_date'].max() - pre_data['arrival_date'].min()).days + 1 if len(pre_data) > 0 else 1
        self.post_days = (post_data['arrival_date'].max() - post_data['arrival_date'].min()).days + 1 if len(post_data) > 0 else 1
        
        print(f"\nTime periods:")
        print(f"  Pre-tariff: {self.pre_days} days")
        print(f"  Post-tariff: {self.post_days} days")
        
        # Origin country (from departure port)
        if 'dep_port_clean_COUNTRY' in analysis_df.columns:
            analysis_df['Origin Country'] = analysis_df['dep_port_clean_COUNTRY'].astype(str).str.upper().str.strip()
        elif 'Supplier Country' in analysis_df.columns:
            print("⚠️  WARNING: dep_port_clean_COUNTRY not found - using Supplier Country")
            analysis_df['Origin Country'] = analysis_df['Supplier Country'].astype(str).str.upper().str.strip()
        else:
            analysis_df['Origin Country'] = 'UNKNOWN'
        
        # Supplier country
        if 'Supplier Country Code' in analysis_df.columns:
            analysis_df['Supplier Country'] = analysis_df['Supplier Country Code'].astype(str).str.upper().str.strip()
        elif 'Supplier Country' in analysis_df.columns:
            analysis_df['Supplier Country'] = analysis_df['Supplier Country'].astype(str).str.upper().str.strip()
        else:
            analysis_df['Supplier Country'] = 'UNKNOWN'
        
        # High-tariff origins
        high_tariff_origins = ['CN', 'CHINA']
        analysis_df['tariff_category'] = 'normal_tariff'
        analysis_df.loc[analysis_df['Origin Country'].isin(high_tariff_origins), 'tariff_category'] = 'high_tariff'
        analysis_df['treated'] = (analysis_df['tariff_category'] == 'high_tariff').astype(int)
        
        # Circumvention flag (Chinese supplier, non-China origin)
        chinese_countries = ['CHINA', 'CN']
        analysis_df['potential_circumvention'] = (
            (analysis_df['Supplier Country'].isin(chinese_countries)) & 
            (~analysis_df['Origin Country'].isin(chinese_countries))
        ).astype(int)
        
        # Clean numeric columns
        for col in ['Containers Count', 'TEU', 'Weight', 'Value in USD (CIF)']:
            if col in analysis_df.columns:
                analysis_df[col] = pd.to_numeric(
                    analysis_df[col].astype(str).str.replace(',', '').str.strip(), 
                    errors='coerce'
                ).fillna(0)
        
        print(f"\nData prepared: {len(analysis_df):,} records")
        print(f"  High-tariff origins: {(analysis_df['treated'] == 1).sum():,} shipments")
        print(f"  Normal-tariff origins: {(analysis_df['treated'] == 0).sum():,} shipments")
        print(f"  Potential circumvention: {analysis_df['potential_circumvention'].sum():,} shipments")
        
        self.analysis_df = analysis_df
        return analysis_df
    
    def seasonal_adjustment(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Any, float]:
        """Apply STL seasonal decomposition to monthly data."""
        print("\n=== SEASONAL DECOMPOSITION ===")
        
        try:
            from statsmodels.tsa.seasonal import STL
        except ImportError:
            print("statsmodels not available - skipping seasonal adjustment")
            monthly_ts = df.groupby(df['arrival_date'].dt.to_period('M')).size().reset_index(name='shipments')
            monthly_ts['arrival_date'] = monthly_ts['arrival_date'].dt.to_timestamp()
            monthly_ts = monthly_ts.set_index('arrival_date')
            monthly_ts['seasonally_adjusted'] = monthly_ts['shipments']
            return monthly_ts, None, 0
        
        df_copy = df.copy()
        df_copy['year_month'] = df_copy['arrival_date'].dt.to_period('M')
        monthly_ts = df_copy.groupby('year_month').size().reset_index(name='shipments')
        monthly_ts['arrival_date'] = monthly_ts['year_month'].dt.to_timestamp()
        monthly_ts = monthly_ts.set_index('arrival_date').sort_index()[['shipments']]
        
        # Fill missing months
        date_range = pd.date_range(start=monthly_ts.index.min(), end=monthly_ts.index.max(), freq='MS')
        monthly_ts = monthly_ts.reindex(date_range, fill_value=0)
        
        try:
            stl = STL(monthly_ts['shipments'], seasonal=13, period=12, robust=True)
            result = stl.fit()
            
            monthly_ts['trend'] = result.trend
            monthly_ts['seasonal'] = result.seasonal
            monthly_ts['residual'] = result.resid
            monthly_ts['seasonally_adjusted'] = monthly_ts['shipments'] - monthly_ts['seasonal']
            
            var_residual = np.var(result.resid)
            var_seasonal_resid = np.var(result.seasonal + result.resid)
            seasonal_strength = max(0, 1 - (var_residual / var_seasonal_resid))
            
            print(f"Seasonal strength: {seasonal_strength:.3f} (0=no seasonality, 1=pure seasonality)")
            print(f"Seasonal range: [{result.seasonal.min():.2f}, {result.seasonal.max():.2f}]")
            
            return monthly_ts, result, seasonal_strength
        except Exception as e:
            print(f"STL decomposition failed: {e}")
            monthly_ts['seasonally_adjusted'] = monthly_ts['shipments']
            return monthly_ts, None, 0
    
    def difference_in_differences(self, df: pd.DataFrame) -> Dict:
        """DiD analysis: high-tariff vs normal-tariff origins before/after."""
        print("\n=== DIFFERENCE-IN-DIFFERENCES ANALYSIS ===")
        print("Comparing shipments FROM high-tariff vs normal-tariff origins")
        
        daily_data = df.groupby(['arrival_date', 'treated']).size().reset_index(name='shipments')
        daily_data['post_tariff'] = (daily_data['arrival_date'] >= self.tariff_date).astype(int)
        
        did_summary = daily_data.groupby(['treated', 'post_tariff']).agg({'shipments': 'sum'}).reset_index()
        did_summary['period_days'] = did_summary['post_tariff'].map({0: self.pre_days, 1: self.post_days})
        did_summary['daily_rate'] = did_summary['shipments'] / did_summary['period_days']
        
        try:
            control_pre = did_summary[(did_summary['treated']==0) & (did_summary['post_tariff']==0)]['daily_rate'].values[0]
            control_post = did_summary[(did_summary['treated']==0) & (did_summary['post_tariff']==1)]['daily_rate'].values[0]
            treated_pre = did_summary[(did_summary['treated']==1) & (did_summary['post_tariff']==0)]['daily_rate'].values[0]
            treated_post = did_summary[(did_summary['treated']==1) & (did_summary['post_tariff']==1)]['daily_rate'].values[0]
        except (IndexError, KeyError):
            print("Insufficient data for DiD analysis")
            return None
        
        did_estimate = (treated_post - treated_pre) - (control_post - control_pre)
        did_pct = (did_estimate / treated_pre * 100) if treated_pre > 0 else 0
        
        print(f"\nControl group (all others - can be adj):")
        print(f"  Pre:  {control_pre:.3f} shipments/day")
        print(f"  Post: {control_post:.3f} shipments/day")
        print(f"  Change: {control_post - control_pre:+.3f} ({(control_post-control_pre)/control_pre*100:+.1f}%)")
        
        print(f"\nTreated group (high-tariff origins: China):")
        print(f"  Pre:  {treated_pre:.3f} shipments/day")
        print(f"  Post: {treated_post:.3f} shipments/day")
        print(f"  Change: {treated_post - treated_pre:+.3f} ({(treated_post-treated_pre)/treated_pre*100:+.1f}%)")
        
        print(f"\nDifference-in-Differences Estimate:")
        print(f"  DiD effect: {did_estimate:+.3f} shipments/day ({did_pct:+.1f}%)")
        print(f"  Interpretation: Tariffs caused {did_pct:+.1f}% change in shipments from high-tariff countries")
        
        return {
            'did_estimate': did_estimate,
            'did_pct': did_pct,
            'control_pre': control_pre,
            'control_post': control_post,
            'treated_pre': treated_pre,
            'treated_post': treated_post,
            'summary': did_summary
        }
    
    def difference_in_differences_circumvention(self, df: pd.DataFrame) -> Optional[Dict]:
        """DiD for circumvention: Chinese suppliers, China vs non-China origin."""
        print("\n=== CIRCUMVENTION-SPECIFIC DiD ANALYSIS ===")
        
        chinese = df[df['Supplier Country'].isin(['CHINA', 'CN'])].copy()
        if len(chinese) == 0:
            print("No Chinese suppliers found")
            return None
        
        chinese['treated'] = chinese['Origin Country'].isin(['CHINA', 'CN']).astype(int)
        daily_data = chinese.groupby(['arrival_date', 'treated']).size().reset_index(name='shipments')
        daily_data['post_tariff'] = (daily_data['arrival_date'] >= self.tariff_date).astype(int)
        
        did_summary = daily_data.groupby(['treated', 'post_tariff']).agg({'shipments': 'sum'}).reset_index()
        did_summary['period_days'] = did_summary['post_tariff'].map({0: self.pre_days, 1: self.post_days})
        did_summary['daily_rate'] = did_summary['shipments'] / did_summary['period_days']
        
        try:
            control_pre = did_summary[(did_summary['treated']==0) & (did_summary['post_tariff']==0)]['daily_rate'].values[0]
            control_post = did_summary[(did_summary['treated']==0) & (did_summary['post_tariff']==1)]['daily_rate'].values[0]
            treated_pre = did_summary[(did_summary['treated']==1) & (did_summary['post_tariff']==0)]['daily_rate'].values[0]
            treated_post = did_summary[(did_summary['treated']==1) & (did_summary['post_tariff']==1)]['daily_rate'].values[0]
        except (IndexError, KeyError):
            print("Insufficient data for circumvention DiD")
            return None
        
        did_estimate = (treated_post - treated_pre) - (control_post - control_pre)
        did_pct = (did_estimate / treated_pre * 100) if treated_pre > 0 else 0
        
        print(f"\nFor CHINESE SUPPLIERS only:")
        print(f"\nShipping FROM China (faces tariff):")
        print(f"  Pre:  {treated_pre:.3f} shipments/day")
        print(f"  Post: {treated_post:.3f} shipments/day")
        print(f"  Change: {treated_post - treated_pre:+.3f} ({(treated_post-treated_pre)/treated_pre*100:+.1f}%)")
        
        print(f"\nShipping FROM elsewhere (avoids tariff):")
        print(f"  Pre:  {control_pre:.3f} shipments/day")
        print(f"  Post: {control_post:.3f} shipments/day")
        print(f"  Change: {control_post - control_pre:+.3f} ({(control_post-control_pre)/control_pre*100:+.1f}%)")
        
        print(f"\nDiD Estimate: {did_estimate:+.3f} shipments/day ({did_pct:+.1f}%)")
        
        if did_estimate < -1:
            print(f"  ✓ Chinese suppliers DECREASED shipments from China")
            print(f"  ✓ While INCREASING shipments from elsewhere")
            print(f"  ⚠️  Strong evidence of tariff circumvention!")
        
        return {
            'did_estimate': did_estimate,
            'did_pct': did_pct,
            'treated_pre': treated_pre,
            'treated_post': treated_post,
            'control_pre': control_pre,
            'control_post': control_post
        }
    
    def interrupted_time_series(self, df: pd.DataFrame, use_seasonal_adjusted: bool = False) -> Dict:
        """ITSA with segmented regression and controls."""
        print("\n=== INTERRUPTED TIME SERIES ANALYSIS ===")
        
        if use_seasonal_adjusted:
            monthly_ts, _, _ = self.seasonal_adjustment(df)
            ts_column = 'seasonally_adjusted'
            print("Using seasonally-adjusted monthly data")
            daily_ts = monthly_ts.reset_index()
        else:
            daily_ts = df.groupby('arrival_date').size().reset_index(name='shipments')
            ts_column = 'shipments'
            print("Using raw daily data")
        
        daily_ts['time'] = range(len(daily_ts))
        daily_ts['intervention'] = (daily_ts['arrival_date'] >= self.tariff_date).astype(int)
        
        intervention_time = daily_ts[daily_ts['intervention'] == 1]['time'].min() if daily_ts['intervention'].sum() > 0 else len(daily_ts)
        daily_ts['time_after_intervention'] = daily_ts.apply(
            lambda row: max(0, row['time'] - intervention_time) if row['intervention'] == 1 else 0,
            axis=1
        )
        
        daily_ts['day_of_week'] = pd.to_datetime(daily_ts['arrival_date']).dt.dayofweek
        daily_ts['is_weekend'] = (daily_ts['day_of_week'] >= 5).astype(int)
        daily_ts['month'] = pd.to_datetime(daily_ts['arrival_date']).dt.month
        month_dummies = pd.get_dummies(daily_ts['month'], prefix='month', drop_first=True)
        
        X_basic = daily_ts[['time', 'intervention', 'time_after_intervention']].values
        X_controls = np.column_stack([X_basic, daily_ts['is_weekend'].values, month_dummies.values])
        y = daily_ts[ts_column].values
        
        model_basic = LinearRegression().fit(X_basic, y)
        r2_basic = model_basic.score(X_basic, y)
        
        model_full = LinearRegression().fit(X_controls, y)
        r2_full = model_full.score(X_controls, y)
        
        baseline_trend = model_full.coef_[0]
        level_change = model_full.coef_[1]
        slope_change = model_full.coef_[2]
        weekend_effect = model_full.coef_[3] if len(model_full.coef_) > 3 else 0
        
        daily_ts['predicted'] = model_full.predict(X_controls)
        daily_ts['residuals'] = daily_ts[ts_column] - daily_ts['predicted']
        
        residuals = daily_ts['residuals'].values
        dw_stat = np.sum(np.diff(residuals)**2) / np.sum(residuals**2) if np.sum(residuals**2) > 0 else 2.0
        
        print(f"\nSegmented Regression Results:")
        print(f"  Model without controls: R² = {r2_basic:.3f}")
        print(f"  Model with controls: R² = {r2_full:.3f}")
        print(f"  Durbin-Watson: {dw_stat:.3f} (2.0 = no autocorrelation)")
        print(f"\n  Pre-tariff trend: {baseline_trend:+.4f} shipments/period")
        print(f"  Immediate level change: {level_change:+.2f} shipments/period")
        print(f"  Post-tariff trend change: {slope_change:+.4f} shipments/period")
        print(f"  Weekend effect: {weekend_effect:+.2f} shipments/period")
        
        return {
            'baseline_trend': baseline_trend,
            'level_change': level_change,
            'slope_change': slope_change,
            'weekend_effect': weekend_effect,
            'r2_basic': r2_basic,
            'r2_full': r2_full,
            'durbin_watson': dw_stat,
            'model': model_full,
            'data': daily_ts
        }
    
    def calculate_effect_sizes(self, df: pd.DataFrame) -> Dict:
        """Calculate Cohen's d effect sizes by origin country."""
        print("\n=== EFFECT SIZE ANALYSIS (By Origin Country) ===")
        
        results = {}
        top_countries = df['Origin Country'].value_counts().head(10).index
        
        for country in top_countries:
            country_data = df[df['Origin Country'] == country]
            pre = country_data[country_data['period'] == 'pre_tariff']
            post = country_data[country_data['period'] == 'post_tariff']
            
            if len(pre) > 10 and len(post) > 10:
                pre_rate = len(pre) / self.pre_days
                post_rate = len(post) / self.post_days
                
                pre_daily = pre.groupby('arrival_date').size()
                post_daily = post.groupby('arrival_date').size()
                
                d, effect = cohens_d(post_daily.values, pre_daily.values)
                pct_change = ((post_rate - pre_rate) / pre_rate * 100) if pre_rate > 0 else 0
                
                results[country] = {
                    'cohens_d': d,
                    'effect_size': effect,
                    'pre_rate': pre_rate,
                    'post_rate': post_rate,
                    'pct_change': pct_change
                }
        
        print("\nTop origin countries by effect size:")
        for country, metrics in sorted(results.items(), key=lambda x: abs(x[1]['cohens_d']), reverse=True)[:5]:
            print(f"  {country}:")
            print(f"    Cohen's d: {metrics['cohens_d']:+.3f} ({metrics['effect_size']})")
            print(f"    Rate change: {metrics['pre_rate']:.2f} → {metrics['post_rate']:.2f} ({metrics['pct_change']:+.1f}%)")
        
        return results
    
    def track_supplier_migration(self, df: pd.DataFrame, min_pre_volume: int = 50, 
                                  min_post_se_asia: int = 10, min_se_asia_rate: float = 0.1) -> Optional[pd.DataFrame]:
        """Track supplier migrations from China to SE Asia."""
        print("\n=== SUPPLIER MIGRATION ANALYSIS ===")
        
        print(f"\nThresholds:")
        print(f"  Pre-tariff China volume: {min_pre_volume}+ shipments")
        print(f"  Post-tariff SE Asia volume: {min_post_se_asia}+ shipments")
        print(f"  Post-tariff SE Asia rate: {min_se_asia_rate}+ shipments/day")
        
        SE_ASIA = ['VN', 'VIETNAM', 'TH', 'THAILAND', 'ID', 'INDONESIA', 'MY', 'MALAYSIA', 
                   'PH', 'PHILIPPINES', 'KH', 'CAMBODIA', 'MM', 'MYANMAR', 'BD', 'BANGLADESH']
        
        if 'Shipper' not in df.columns and 'Shipper Name' not in df.columns:
            print("No shipper column found")
            return None
        
        shipper_col = 'Shipper' if 'Shipper' in df.columns else 'Shipper Name'
        
        pre_china = df[(df['period'] == 'pre_tariff') & (df['Origin Country'].isin(['CN', 'CHINA']))]
        china_shippers = pre_china.groupby(shipper_col).size()
        significant_shippers = china_shippers[china_shippers >= min_pre_volume].index.tolist()
        
        print(f"\nShippers with {min_pre_volume}+ China shipments pre-tariff: {len(significant_shippers)}")
        
        if len(significant_shippers) == 0:
            return None
        
        migration_data = []
        for shipper in significant_shippers:
            shipper_data = df[df[shipper_col] == shipper]
            
            pre_china = shipper_data[(shipper_data['period'] == 'pre_tariff') & 
                                     (shipper_data['Origin Country'].isin(['CN', 'CHINA']))]
            post_china = shipper_data[(shipper_data['period'] == 'post_tariff') & 
                                      (shipper_data['Origin Country'].isin(['CN', 'CHINA']))]
            pre_se_asia = shipper_data[(shipper_data['period'] == 'pre_tariff') & 
                                       (shipper_data['Origin Country'].isin(SE_ASIA))]
            post_se_asia = shipper_data[(shipper_data['period'] == 'post_tariff') & 
                                        (shipper_data['Origin Country'].isin(SE_ASIA))]
            
            pre_china_rate = len(pre_china) / self.pre_days
            post_china_rate = len(post_china) / self.post_days
            post_se_asia_rate = len(post_se_asia) / self.post_days
            
            if len(post_se_asia) >= min_post_se_asia and post_se_asia_rate >= min_se_asia_rate:
                china_rate_change = ((post_china_rate - pre_china_rate) / pre_china_rate * 100) if pre_china_rate > 0 else 0
                
                migration_data.append({
                    'shipper': shipper,
                    'pre_china_volume': len(pre_china),
                    'post_china_volume': len(post_china),
                    'pre_china_rate': pre_china_rate,
                    'post_china_rate': post_china_rate,
                    'china_rate_change_pct': china_rate_change,
                    'pre_se_asia_volume': len(pre_se_asia),
                    'post_se_asia_volume': len(post_se_asia),
                    'post_se_asia_rate': post_se_asia_rate,
                    'new_countries': ', '.join(post_se_asia['Origin Country'].unique())
                })
        
        if not migration_data:
            print("No migrations meeting thresholds")
            return None
        
        migration_df = pd.DataFrame(migration_data)
        
        # Likely migrations: significant China decline + SE Asia increase
        likely = migration_df[migration_df['china_rate_change_pct'] < -30]
        
        print(f"\nShippers with SE Asia presence post-tariff: {len(migration_df)}")
        print(f"Likely migrations (>30% China decline): {len(likely)}")
        
        if len(likely) > 0:
            print(f"\nTop suspected migrations:")
            for _, row in likely.nlargest(5, 'post_se_asia_volume').iterrows():
                print(f"\n  {row['shipper'][:60]}")
                print(f"    China: {row['pre_china_volume']:,} → {row['post_china_volume']:,} ({row['china_rate_change_pct']:+.1f}%)")
                print(f"    SE Asia: {row['pre_se_asia_volume']:,} → {row['post_se_asia_volume']:,}")
                print(f"    New countries: {row['new_countries']}")
        
        return migration_df
    
    def analyze_chinese_supplier_routing(self, df: pd.DataFrame) -> Dict:
        """Analyze routing changes for Chinese suppliers."""
        print("\n=== CHINESE SUPPLIER ROUTING ANALYSIS ===")
        
        chinese = df[df['Supplier Country'].isin(['CHINA', 'CN'])].copy()
        if len(chinese) == 0:
            print("No Chinese suppliers found")
            return {}
        
        print(f"\nTotal Chinese supplier shipments: {len(chinese):,}")
        
        # Compare same months (Apr-Sep) for seasonality control
        post_months = [4, 5, 6, 7, 8, 9]
        
        pre_same = chinese[(chinese['period'] == 'pre_tariff') & (chinese['month'].isin(post_months))]
        post_data = chinese[chinese['period'] == 'post_tariff']
        
        from_china_pre = pre_same[pre_same['Origin Country'].isin(['CN', 'CHINA'])]
        from_china_post = post_data[post_data['Origin Country'].isin(['CN', 'CHINA'])]
        from_elsewhere_pre = pre_same[~pre_same['Origin Country'].isin(['CN', 'CHINA'])]
        from_elsewhere_post = post_data[~post_data['Origin Country'].isin(['CN', 'CHINA'])]
        
        # Calculate days for each period (only Apr-Sep months)
        if len(pre_same) > 0:
            pre_date_range = pd.date_range(pre_same['arrival_date'].min(), pre_same['arrival_date'].max(), freq='D')
            pre_same_days = len(pre_date_range[pre_date_range.month.isin(post_months)])
        else:
            pre_same_days = 1
        
        post_days = self.post_days
        
        print(f"\nSeasonal Comparison (Apr-Sep only):")
        print(f"  Pre-tariff: {pre_same_days} days")
        print(f"  Post-tariff: {post_days} days")
        
        china_pre_rate = len(from_china_pre) / pre_same_days
        china_post_rate = len(from_china_post) / post_days
        elsewhere_pre_rate = len(from_elsewhere_pre) / pre_same_days
        elsewhere_post_rate = len(from_elsewhere_post) / post_days
        
        china_change = ((china_post_rate - china_pre_rate) / china_pre_rate * 100) if china_pre_rate > 0 else 0
        elsewhere_change = ((elsewhere_post_rate - elsewhere_pre_rate) / elsewhere_pre_rate * 100) if elsewhere_pre_rate > 0 else 0
        
        print(f"\nChinese suppliers routing summary:")
        print(f"  FROM CHINA:    {china_pre_rate:.2f} → {china_post_rate:.2f}/day ({china_change:+.1f}%)")
        print(f"  FROM ELSEWHERE: {elsewhere_pre_rate:.2f} → {elsewhere_post_rate:.2f}/day ({elsewhere_change:+.1f}%)")
        
        # Origin breakdown
        post_origins = from_elsewhere_post.groupby('Origin Country').size().sort_values(ascending=False).head(10)
        
        print(f"\nTop non-China origins (post-tariff):")
        for origin, count in post_origins.items():
            print(f"  {origin}: {count:,} shipments ({count/post_days:.2f}/day)")
        
        return {
            'china_pre_rate': china_pre_rate,
            'china_post_rate': china_post_rate,
            'china_change_pct': china_change,
            'elsewhere_pre_rate': elsewhere_pre_rate,
            'elsewhere_post_rate': elsewhere_post_rate,
            'elsewhere_change_pct': elsewhere_change,
            'post_origins': post_origins.to_dict()
        }
    
    def run_comprehensive_tests(self, df: pd.DataFrame) -> Dict:
        """Run comprehensive statistical tests on routing changes."""
        print("\n=== COMPREHENSIVE STATISTICAL TESTS ===")
        
        results = {}
        
        chinese = df[df['Supplier Country'].isin(['CHINA', 'CN'])].copy()
        post_months = [4, 5, 6, 7, 8, 9]
        
        pre_same = chinese[(chinese['period'] == 'pre_tariff') & (chinese['month'].isin(post_months))]
        post_data = chinese[chinese['period'] == 'post_tariff']
        
        # Daily counts
        non_china_pre_daily = pre_same[~pre_same['Origin Country'].isin(['CN', 'CHINA'])].groupby('arrival_date').size()
        non_china_post_daily = post_data[~post_data['Origin Country'].isin(['CN', 'CHINA'])].groupby('arrival_date').size()
        china_pre_daily = pre_same[pre_same['Origin Country'].isin(['CN', 'CHINA'])].groupby('arrival_date').size()
        china_post_daily = post_data[post_data['Origin Country'].isin(['CN', 'CHINA'])].groupby('arrival_date').size()
        
        # Welch's t-test
        if len(non_china_pre_daily) > 0 and len(non_china_post_daily) > 0:
            t_nc, p_nc = ttest_ind(non_china_post_daily.values, non_china_pre_daily.values, equal_var=False)
            results['ttest_nc'] = {'t': t_nc, 'p': p_nc}
            print(f"\nNon-China routing (Welch's t-test):")
            print(f"  t = {t_nc:.3f}, p = {p_nc:.2e} {'***' if p_nc < 0.001 else '**' if p_nc < 0.01 else '*' if p_nc < 0.05 else ''}")
        
        if len(china_pre_daily) > 0 and len(china_post_daily) > 0:
            t_cn, p_cn = ttest_ind(china_post_daily.values, china_pre_daily.values, equal_var=False)
            results['ttest_cn'] = {'t': t_cn, 'p': p_cn}
            print(f"\nChina routing (Welch's t-test):")
            print(f"  t = {t_cn:.3f}, p = {p_cn:.2e} {'***' if p_cn < 0.001 else '**' if p_cn < 0.01 else '*' if p_cn < 0.05 else ''}")
        
        # Mann-Whitney U
        if len(non_china_pre_daily) > 0 and len(non_china_post_daily) > 0:
            u_nc, p_mw_nc = mannwhitneyu(non_china_post_daily.values, non_china_pre_daily.values, alternative='two-sided')
            results['mw_nc'] = {'u': u_nc, 'p': p_mw_nc}
            print(f"\nNon-China routing (Mann-Whitney U):")
            print(f"  U = {u_nc:.0f}, p = {p_mw_nc:.2e} {'***' if p_mw_nc < 0.001 else '**' if p_mw_nc < 0.01 else '*' if p_mw_nc < 0.05 else ''}")
        
        if len(china_pre_daily) > 0 and len(china_post_daily) > 0:
            u_cn, p_mw_cn = mannwhitneyu(china_post_daily.values, china_pre_daily.values, alternative='two-sided')
            results['mw_cn'] = {'u': u_cn, 'p': p_mw_cn}
            print(f"\nChina routing (Mann-Whitney U):")
            print(f"  U = {u_cn:.0f}, p = {p_mw_cn:.2e} {'***' if p_mw_cn < 0.001 else '**' if p_mw_cn < 0.01 else '*' if p_mw_cn < 0.05 else ''}")
        
        return results
    
    def generate_report(self, df: pd.DataFrame) -> Dict:
        """Run full analysis and generate summary report."""
        print("\n" + "=" * 80)
        print("ENHANCED TARIFF IMPACT ANALYSIS")
        print("=" * 80)
        
        results = {}
        
        # 1. DiD - Origin based
        results['did'] = self.difference_in_differences(df)
        
        # 2. DiD - Circumvention
        results['did_circumvention'] = self.difference_in_differences_circumvention(df)
        
        # 3. ITSA
        results['itsa'] = self.interrupted_time_series(df, use_seasonal_adjusted=False)
        
        # 4. Effect sizes
        results['effect_sizes'] = self.calculate_effect_sizes(df)
        
        # 5. Supplier migration
        results['migrations'] = self.track_supplier_migration(df)
        
        # 6. Chinese supplier routing
        results['routing'] = self.analyze_chinese_supplier_routing(df)
        
        # 7. Statistical tests
        results['tests'] = self.run_comprehensive_tests(df)
        
        # Summary
        print("\n" + "=" * 80)
        print("SUMMARY OF FINDINGS")
        print("=" * 80)
        
        if results['did']:
            print(f"\n1. CAUSAL EFFECT (DiD - Origin-Based)")
            print(f"   Treatment effect: {results['did']['did_estimate']:+.3f} shipments/day ({results['did']['did_pct']:+.1f}%)")
        
        if results['did_circumvention']:
            print(f"\n2. CIRCUMVENTION EFFECT (DiD - Chinese Suppliers)")
            print(f"   Effect: {results['did_circumvention']['did_estimate']:+.3f} shipments/day ({results['did_circumvention']['did_pct']:+.1f}%)")
        
        if results['itsa']:
            print(f"\n3. TEMPORAL DYNAMICS (ITSA)")
            print(f"   Immediate impact: {results['itsa']['level_change']:+.2f} shipments/day")
            print(f"   Trend change: {results['itsa']['slope_change']:+.4f} per day")
            print(f"   Model fit (R²): {results['itsa']['r2_full']:.3f}")
        
        if results['effect_sizes']:
            large_effects = sum(1 for v in results['effect_sizes'].values() if v['effect_size'] == 'large')
            medium_effects = sum(1 for v in results['effect_sizes'].values() if v['effect_size'] == 'medium')
            print(f"\n4. EFFECT SIZES")
            print(f"   Large effects: {large_effects} countries")
            print(f"   Medium effects: {medium_effects} countries")
        
        if results['migrations'] is not None:
            likely = len(results['migrations'][results['migrations']['china_rate_change_pct'] < -30])
            print(f"\n5. SUPPLIER MIGRATION")
            print(f"   Likely migrations: {likely} shippers")
        
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE")
        print("=" * 80)
        
        return results


# =============================================================================
# WEIGHT ANALYZER
# =============================================================================

class WeightAnalyzer:
    """Analyze weight patterns before/after tariffs."""
    
    def __init__(self, df: pd.DataFrame, tariff_date: str = '2025-04-02', start_date: str = '2022-04-01'):
        self.df = df.copy()
        self.df['arrival_date'] = pd.to_datetime(self.df['Arrival Date'])
        self.df = self.df[self.df['arrival_date'] >= start_date]
        
        self.tariff_date = pd.to_datetime(tariff_date)
        self.df['period'] = 'pre_tariff'
        self.df.loc[self.df['arrival_date'] >= self.tariff_date, 'period'] = 'post_tariff'
        self.df['month'] = self.df['arrival_date'].dt.month
        
        pre = self.df[self.df['period'] == 'pre_tariff']
        post = self.df[self.df['period'] == 'post_tariff']
        
        self.pre_days = (pre['arrival_date'].max() - pre['arrival_date'].min()).days + 1 if len(pre) > 0 else 1
        self.post_days = (post['arrival_date'].max() - post['arrival_date'].min()).days + 1 if len(post) > 0 else 1
        
        print(f"Data loaded: {len(self.df):,} shipments")
        print(f"Pre-tariff: {self.pre_days} days")
        print(f"Post-tariff: {self.post_days} days")
    
    def analyze_weight_per_shipment(self) -> Dict:
        """Analyze weight per shipment changes."""
        print("\n" + "=" * 80)
        print("WEIGHT PER SHIPMENT ANALYSIS")
        print("=" * 80)
        
        if 'Weight' not in self.df.columns:
            print("Weight column not found")
            return {}
        
        # Same-month comparison (Apr-Sep)
        post_months = [4, 5, 6, 7, 8, 9]
        pre_same = self.df[(self.df['period'] == 'pre_tariff') & (self.df['month'].isin(post_months))]
        post_data = self.df[self.df['period'] == 'post_tariff']
        
        pre_weights = pre_same['Weight'].dropna()
        post_weights = post_data['Weight'].dropna()
        
        if len(pre_weights) == 0 or len(post_weights) == 0:
            print("Insufficient weight data")
            return {}
        
        results = {
            'pre_mean': pre_weights.mean(),
            'post_mean': post_weights.mean(),
            'pre_median': pre_weights.median(),
            'post_median': post_weights.median(),
            'mean_change_pct': (post_weights.mean() - pre_weights.mean()) / pre_weights.mean() * 100,
        }
        
        print(f"\n{'Metric':<30} {'Pre-Tariff':>15} {'Post-Tariff':>15} {'Change':>12}")
        print("-" * 75)
        print(f"{'Mean weight (kg)':<30} {results['pre_mean']:>15,.0f} {results['post_mean']:>15,.0f} {results['mean_change_pct']:>+11.1f}%")
        print(f"{'Median weight (kg)':<30} {results['pre_median']:>15,.0f} {results['post_median']:>15,.0f}")
        
        # Statistical tests
        t_stat, p_ttest = ttest_ind(post_weights.values, pre_weights.values, equal_var=False)
        u_stat, p_mw = mannwhitneyu(post_weights.values, pre_weights.values, alternative='two-sided')
        
        print(f"\nStatistical Tests:")
        print(f"  Welch's t-test: t={t_stat:.3f}, p={p_ttest:.2e} {'***' if p_ttest < 0.001 else '**' if p_ttest < 0.01 else '*' if p_ttest < 0.05 else ''}")
        print(f"  Mann-Whitney U: U={u_stat:,.0f}, p={p_mw:.2e} {'***' if p_mw < 0.001 else '**' if p_mw < 0.01 else '*' if p_mw < 0.05 else ''}")
        
        d, effect = cohens_d(post_weights.values, pre_weights.values)
        print(f"  Cohen's d: {d:.3f} ({effect})")
        
        results['ttest'] = {'t': t_stat, 'p': p_ttest}
        results['mw'] = {'u': u_stat, 'p': p_mw}
        results['cohens_d'] = d
        results['effect_size'] = effect
        
        return results
    
    def analyze_weight_by_origin(self) -> pd.DataFrame:
        """Analyze weight changes by origin country."""
        print("\n" + "=" * 80)
        print("WEIGHT BY ORIGIN COUNTRY")
        print("=" * 80)
        
        if 'Weight' not in self.df.columns:
            print("Weight column not found")
            return pd.DataFrame()
        
        if 'dep_port_clean_COUNTRY' in self.df.columns:
            origin_col = 'dep_port_clean_COUNTRY'
        else:
            origin_col = 'Supplier Country' if 'Supplier Country' in self.df.columns else None
        
        if origin_col is None:
            print("No origin column found")
            return pd.DataFrame()
        
        post_months = [4, 5, 6, 7, 8, 9]
        pre_same = self.df[(self.df['period'] == 'pre_tariff') & (self.df['month'].isin(post_months))]
        post_data = self.df[self.df['period'] == 'post_tariff']
        
        # Days in pre period (only Apr-Sep months)
        if len(pre_same) > 0:
            pre_date_range = pd.date_range(pre_same['arrival_date'].min(), pre_same['arrival_date'].max(), freq='D')
            pre_days = len(pre_date_range[pre_date_range.month.isin(post_months)])
        else:
            pre_days = 1
        
        results = []
        for country in self.df[origin_col].value_counts().head(10).index:
            pre_c = pre_same[pre_same[origin_col] == country]
            post_c = post_data[post_data[origin_col] == country]
            
            if len(pre_c) > 0 and len(post_c) > 0:
                pre_daily = pre_c.groupby('arrival_date')['Weight'].sum()
                post_daily = post_c.groupby('arrival_date')['Weight'].sum()
                
                pre_rate = pre_c['Weight'].sum() / pre_days
                post_rate = post_c['Weight'].sum() / self.post_days
                
                u_stat, p_val = mannwhitneyu(post_daily.values, pre_daily.values, alternative='two-sided')
                
                # Rank-biserial correlation (effect size)
                n1, n2 = len(post_daily), len(pre_daily)
                r = 1 - (2 * u_stat) / (n1 * n2)
                
                results.append({
                    'country': country,
                    'pre_daily_kg': pre_rate,
                    'post_daily_kg': post_rate,
                    'change_pct': (post_rate - pre_rate) / pre_rate * 100 if pre_rate > 0 else 0,
                    'p_value': p_val,
                    'effect_size_r': r
                })
        
        results_df = pd.DataFrame(results)
        
        if len(results_df) > 0:
            print(f"\n{'Country':<10} {'Pre kg/day':>15} {'Post kg/day':>15} {'Change':>10} {'p-value':>12}")
            print("-" * 65)
            for _, row in results_df.iterrows():
                sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else ''
                print(f"{row['country']:<10} {row['pre_daily_kg']:>15,.0f} {row['post_daily_kg']:>15,.0f} {row['change_pct']:>+9.1f}% {row['p_value']:>10.2e} {sig}")
        
        return results_df
    
    def analyze_chinese_supplier_weights(self) -> Dict:
        """Analyze weight changes for Chinese suppliers."""
        print("\n" + "=" * 80)
        print("CHINESE SUPPLIER WEIGHT ANALYSIS")
        print("=" * 80)
        
        if 'Weight' not in self.df.columns:
            print("Weight column not found")
            return {}
        
        # Identify supplier country column
        if 'Supplier Country Code' in self.df.columns:
            supp_col = 'Supplier Country Code'
        elif 'Supplier Country' in self.df.columns:
            supp_col = 'Supplier Country'
        else:
            print("No supplier country column found")
            return {}
        
        # Identify origin column
        if 'dep_port_clean_COUNTRY' in self.df.columns:
            origin_col = 'dep_port_clean_COUNTRY'
        else:
            origin_col = supp_col
        
        # Filter to Chinese suppliers
        chinese = self.df[self.df[supp_col].astype(str).str.upper().isin(['CHINA', 'CN'])].copy()
        if len(chinese) == 0:
            print("No Chinese suppliers found")
            return {}
        
        chinese['Origin'] = chinese[origin_col].astype(str).str.upper()
        
        post_months = [4, 5, 6, 7, 8, 9]
        pre_same = chinese[(chinese['period'] == 'pre_tariff') & (chinese['month'].isin(post_months))]
        post_data = chinese[chinese['period'] == 'post_tariff']
        
        results = {}
        
        # From China (faces tariff)
        from_china_pre = pre_same[pre_same['Origin'].isin(['CN', 'CHINA'])]['Weight'].dropna()
        from_china_post = post_data[post_data['Origin'].isin(['CN', 'CHINA'])]['Weight'].dropna()
        
        print(f"\n--- From China (faces tariff) ---")
        if len(from_china_pre) > 0 and len(from_china_post) > 0:
            print(f"  Mean weight: {from_china_pre.mean():,.0f} → {from_china_post.mean():,.0f} kg ({(from_china_post.mean()-from_china_pre.mean())/from_china_pre.mean()*100:+.1f}%)")
            print(f"  Median weight: {from_china_pre.median():,.0f} → {from_china_post.median():,.0f} kg")
            
            _, p = mannwhitneyu(from_china_post.values, from_china_pre.values, alternative='two-sided')
            print(f"  Mann-Whitney p-value: {p:.4f} {'***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''}")
            results['from_china'] = {'pre_mean': from_china_pre.mean(), 'post_mean': from_china_post.mean(), 'p': p}
        
        # From elsewhere (avoids tariff)
        from_elsewhere_pre = pre_same[~pre_same['Origin'].isin(['CN', 'CHINA'])]['Weight'].dropna()
        from_elsewhere_post = post_data[~post_data['Origin'].isin(['CN', 'CHINA'])]['Weight'].dropna()
        
        print(f"\n--- From Elsewhere (avoids tariff) ---")
        if len(from_elsewhere_pre) > 0 and len(from_elsewhere_post) > 0:
            print(f"  Mean weight: {from_elsewhere_pre.mean():,.0f} → {from_elsewhere_post.mean():,.0f} kg ({(from_elsewhere_post.mean()-from_elsewhere_pre.mean())/from_elsewhere_pre.mean()*100:+.1f}%)")
            print(f"  Median weight: {from_elsewhere_pre.median():,.0f} → {from_elsewhere_post.median():,.0f} kg")
            
            _, p = mannwhitneyu(from_elsewhere_post.values, from_elsewhere_pre.values, alternative='two-sided')
            print(f"  Mann-Whitney p-value: {p:.4f} {'***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''}")
            results['from_elsewhere'] = {'pre_mean': from_elsewhere_pre.mean(), 'post_mean': from_elsewhere_post.mean(), 'p': p}
        
        # Non-China origins breakdown
        print(f"\n--- Non-China Origins for Chinese Suppliers (Post-Tariff) ---")
        non_china_post = post_data[~post_data['Origin'].isin(['CN', 'CHINA'])]
        if len(non_china_post) > 0:
            origin_stats = non_china_post.groupby('Origin').agg({
                'Weight': ['count', 'mean', 'median', 'sum']
            }).round(0)
            origin_stats.columns = ['Count', 'Mean', 'Median', 'Total']
            origin_stats['Daily_Total'] = origin_stats['Total'] / self.post_days
            origin_stats = origin_stats.sort_values('Count', ascending=False).head(10)
            
            print(f"\n{'Origin':<15} {'Count':>8} {'Mean (kg)':>12} {'Median':>10} {'Daily Total':>15}")
            print("-" * 65)
            for origin, row in origin_stats.iterrows():
                print(f"{origin:<15} {row['Count']:>8,.0f} {row['Mean']:>12,.0f} {row['Median']:>10,.0f} {row['Daily_Total']:>15,.0f}")
        
        return results


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

class OutputCapture:
    """Capture printed output to both console and string buffer."""
    def __init__(self):
        import sys
        from io import StringIO
        self.terminal = sys.stdout
        self.buffer = StringIO()
        
    def write(self, message):
        self.terminal.write(message)
        self.buffer.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.buffer.flush()
    
    def getvalue(self):
        return self.buffer.getvalue()


def run_full_statistical_analysis(
    df: pd.DataFrame,
    tariff_date: str = '2025-04-02',
    start_date: str = '2022-04-01',
    verbose: bool = True,
    save_report: Optional[str] = None
) -> Dict:
    """
    Run comprehensive tariff impact analysis.
    
    Args:
        df: Input DataFrame with shipment data
        tariff_date: Date tariffs went into effect
        start_date: Start date for analysis (to exclude COVID period)
        verbose: Print detailed output
        save_report: Path to save text report (e.g., 'outputs/tariff_report.txt')
        
    Returns:
        Dict with all analysis results
    """
    import sys
    from datetime import datetime
    
    # Capture output if saving report
    if save_report:
        capture = OutputCapture()
        sys.stdout = capture
    
    try:
        results = {}
        
        print("=" * 80)
        print(f"TARIFF IMPACT ANALYSIS - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        # Enhanced analysis
        analyzer = EnhancedTariffRouteAnalyzer(tariff_date=tariff_date)
        analysis_df = analyzer.prepare_data(df, start_date=start_date)
        results['enhanced'] = analyzer.generate_report(analysis_df)
        
        # Weight analysis
        if 'Weight' in df.columns:
            weight_analyzer = WeightAnalyzer(df, tariff_date=tariff_date, start_date=start_date)
            results['weight'] = weight_analyzer.analyze_weight_per_shipment()
            results['weight_by_origin'] = weight_analyzer.analyze_weight_by_origin()
            results['chinese_weights'] = weight_analyzer.analyze_chinese_supplier_weights()
        
        return results
    
    finally:
        # Save report and restore stdout
        if save_report:
            sys.stdout = capture.terminal
            
            # Ensure directory exists
            from pathlib import Path
            Path(save_report).parent.mkdir(parents=True, exist_ok=True)
            
            with open(save_report, 'w') as f:
                f.write(capture.getvalue())
            
            print(f"\n✓ Report saved to: {save_report}")
