"""
Data cleaning module for U.S. footwear import analysis.

This module handles:
- Raw CSV loading and combining
- Date parsing (multiple formats)
- Product filtering for footwear
- Port name standardization and geocoding
- Company/supplier name deduplication
- Country code mapping
- Embeddings generation (SentenceTransformers + OpenAI)
- Product categorization via cosine similarity
"""

import pandas as pd
import numpy as np
import re
import glob
import os
from typing import Optional, Dict, List, Tuple
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================

# Words that indicate non-footwear products (false positives from "shoes" keyword)
EXCLUDE_WORDS = [
    # Furniture/home items
    "rack", "furniture", "cabinet", "storage", "house", "furnishing", 
    "organizer", "bench", "tree", "cover", "stand", "bed", "calendar", "display",
    # Industrial/mechanical
    "brake", "screw", "machine", "pallet", "mold", "mould", "block", "die", 
    "drive", "crawler", "spare", "insert", "friction", "coupling", "roller", 
    "wheel", "pipe", "motor", "assy",
    # Materials
    "wood", "metal", "horn", "plastic", "granite", "concrete", "aluminum", 
    "aluminium", "iron", "crude", "raw", "styrene", "yarn",
    # Vehicles/animals
    "bicycle", "truck", "car", "civic", "horse", "plow",
    # Other
    "binder", "plates", "services", "break", "industrial", "cream", 
    "lined", "sealed", "wipes", "toys",
]

# Footwear keywords for extracting clean descriptions
FOOTWEAR_KEYWORDS = [
    "shoes", "footwear", "sandals", "boots", "sneakers", 
    "athletic", "loafers", "flats", "heels"
]

# Country name to ISO code mapping
COUNTRY_NAME_TO_CODE = {
    'China': 'CN',
    'Vietnam': 'VN',
    'Korea, South': 'KR',
    'South Korea': 'KR',
    'Korea': 'KR',
    'Hong Kong': 'HK',
    'Taiwan': 'TW',
    'Singapore': 'SG',
    'Indonesia': 'ID',
    'India': 'IN',
    'Thailand': 'TH',
    'Malaysia': 'MY',
    'Cambodia': 'KH',
    'Bangladesh': 'BD',
    'Philippines': 'PH',
    'Japan': 'JP',
    'Italy': 'IT',
    'Germany': 'DE',
    'France': 'FR',
    'Spain': 'ES',
    'Portugal': 'PT',
    'Brazil': 'BR',
    'Mexico': 'MX',
    'Canada': 'CA',
    'United States': 'US',
    'Netherlands': 'NL',
    'Belgium': 'BE',
    'United Kingdom': 'GB',
    'Myanmar': 'MM',
    'Pakistan': 'PK',
    'Sri Lanka': 'LK',
    'Norway': 'NO',
}

# Manual port mappings for ports not matched by fuzzy matching
MANUAL_PORTS_DEPARTURE = {
    # China
    "DA CHAN BAY": {"PORT_NAME": "DA CHAN BAY", "LAT": 22.65, "LONG": 113.83, "COUNTRY": "CN"},
    "XINGANG": {"PORT_NAME": "XINGANG", "LAT": 39.0, "LONG": 117.72, "COUNTRY": "CN"},
    "YANGSHAN": {"PORT_NAME": "YANGSHAN", "LAT": 30.07, "LONG": 120.77, "COUNTRY": "CN"},
    "NANSHA": {"PORT_NAME": "NANSHA", "LAT": 22.67, "LONG": 113.67, "COUNTRY": "CN"},
    "HULUTAO": {"PORT_NAME": "HULUTAO", "LAT": 40.716, "LONG": 121.0065, "COUNTRY": "CN"},
    # Vietnam
    "TAN CANG": {"PORT_NAME": "TAN CANG", "LAT": 10.75, "LONG": 106.72, "COUNTRY": "VN"},
    "PORT REDON": {"PORT_NAME": "PORT REDON", "LAT": 20.983, "LONG": 106.77, "COUNTRY": "VN"},
    # Taiwan
    "CHI LUNG": {"PORT_NAME": "KEELUNG", "LAT": 25.133, "LONG": 121.74, "COUNTRY": "TW"},
    "KAO HSIUNG": {"PORT_NAME": "KAOHSIUNG", "LAT": 22.6133, "LONG": 120.2792, "COUNTRY": "TW"},
    "TAIPEI": {"PORT_NAME": "TAIPEI", "LAT": 25.16, "LONG": 121.39, "COUNTRY": "TW"},
    # Korea
    "PYUNGTAEK": {"PORT_NAME": "PYUNGTAEK", "LAT": 36.97, "LONG": 126.84, "COUNTRY": "KR"},
    "KWANGYANG": {"PORT_NAME": "KWANGYANG", "LAT": 34.9748, "LONG": 127.5891, "COUNTRY": "KR"},
    # Japan
    "HIGASHI HARIMA": {"PORT_NAME": "HIGASHI_HARIMA", "LAT": 34.70, "LONG": 134.86, "COUNTRY": "JP"},
    "KIMITSU": {"PORT_NAME": "KIMITSU", "LAT": 35.367, "LONG": 139.867, "COUNTRY": "JP"},
    "IRAGO ZAKI": {"PORT_NAME": "IRAGO_ZAKI", "LAT": 34.583, "LONG": 137.017, "COUNTRY": "JP"},
    # Southeast Asia
    "SINGAPORE": {"PORT_NAME": "SINGAPORE", "LAT": 1.264, "LONG": 103.840, "COUNTRY": "SG"},
    "SIHANOUKVILLE": {"PORT_NAME": "SIHANOUKVILLE", "LAT": 10.6427, "LONG": 103.5014, "COUNTRY": "KH"},
    "YANGON": {"PORT_NAME": "YANGON", "LAT": 16.79, "LONG": 96.17, "COUNTRY": "MM"},
    "KAJANG": {"PORT_NAME": "PORT KLANG", "LAT": 3.0, "LONG": 101.4, "COUNTRY": "MY"},
    # Middle East
    "JEBEL ALI": {"PORT_NAME": "JEBEL ALI", "LAT": 25.0, "LONG": 55.06, "COUNTRY": "AE"},
    "SALALAH": {"PORT_NAME": "SALALAH", "LAT": 16.9514, "LONG": 53.9954, "COUNTRY": "OM"},
    "PORT QASIM": {"PORT_NAME": "PORT QASIM", "LAT": 24.7664, "LONG": 67.3263, "COUNTRY": "PK"},
    # Europe
    "LISBON": {"PORT_NAME": "LISBON", "LAT": 38.71, "LONG": -9.14, "COUNTRY": "PT"},
    "ANVERS": {"PORT_NAME": "ANTWERPEN", "LAT": 51.217, "LONG": 4.4, "COUNTRY": "BE"},
    "GENOA": {"PORT_NAME": "GENOA", "LAT": 44.404, "LONG": 8.91, "COUNTRY": "IT"},
    "STADERSAND": {"PORT_NAME": "STADERSAND", "LAT": 53.62, "LONG": 9.53, "COUNTRY": "DE"},
    "HAMBLE": {"PORT_NAME": "HAMBLE", "LAT": 50.85, "LONG": -1.333, "COUNTRY": "GB"},
    "HAY DARPASA": {"PORT_NAME": "HAY DARPASA", "LAT": 41.0054, "LONG": 29.0115, "COUNTRY": "TR"},
    # Africa
    "MINA DUMYAT": {"PORT_NAME": "DAMIETTA", "LAT": 31.417, "LONG": 31.8, "COUNTRY": "EG"},
    # Central America / Caribbean
    "PANAMA CITY": {"PORT_NAME": "PANAMA", "LAT": 8.956, "LONG": -79.58, "COUNTRY": "PA"},
    "PANAMA CANAL C CARIBBEAN": {"PORT_NAME": "PANAMA_CANAL", "LAT": 9.101, "LONG": -79.857, "COUNTRY": "PA"},
    "ARCHIPEL DE LAS PERLAS": {"PORT_NAME": "PEARL_ISLANDS", "LAT": 8.333, "LONG": -79.1167, "COUNTRY": "PA"},
    "SANTO TOMAS": {"PORT_NAME": "SANTO TOMAS", "LAT": 15.7, "LONG": -88.62, "COUNTRY": "GT"},
    "PORT BUSTAMANTE": {"PORT_NAME": "PORT BUSTAMANTE", "LAT": 17.9833, "LONG": -76.8333, "COUNTRY": "JM"},
    "CAUCEDO": {"PORT_NAME": "CAUCEDO", "LAT": 18.4244, "LONG": -69.6323, "COUNTRY": "DO"},
    "RIO HAINA": {"PORT_NAME": "PUERTO DE HAINA", "LAT": 18.42, "LONG": -70.02, "COUNTRY": "DO"},
    # South America
    "SAO PAULO": {"PORT_NAME": "SAO PAULO", "LAT": 23.9660, "LONG": 46.3019, "COUNTRY": "BR"},
    # US Territories
    "ST THOMAS": {"PORT_NAME": "ST THOMAS", "LAT": 18.33, "LONG": -64.93, "COUNTRY": "VI"},
}

MANUAL_PORTS_ARRIVAL = {
    "PORT CANAVERAL FL": {"PORT_NAME": "CANAVERAL HARBOR", "LAT": 28.7, "LONG": -80.616667, "COUNTRY": "US"},
    "FORT LAUDERDALE INTERNATIONAL AIRPORT FORT LAUDERDALE FL": {"PORT_NAME": "FORT_LAUDERDALE", "LAT": 28.0816, "LONG": -80.1206, "COUNTRY": "US"},
    "BEAUFORTMOREHEAD CITY NC": {"PORT_NAME": "BEUFORT_MOREHEAD", "LAT": 34.7176, "LONG": -76.70, "COUNTRY": "US"},
    "GRAMERCY LA": {"PORT_NAME": "GRAMERCY", "LAT": 30.05, "LONG": -90.67, "COUNTRY": "US"},
    "NEW YORK NY": {"PORT_NAME": "NEW YORK", "LAT": 40.67, "LONG": -74.02, "COUNTRY": "US"},
}

# Category examples for prototype-based classification
CATEGORY_EXAMPLES = {
    "Shoes": [
        "shoes",
        "kids shoes",
        "mens shoes",
        "womens shoes",
        "everyday shoes",
        "Shoes Shoes",
        "sneakers",
        "casual shoes"
    ],
    "Athletic Shoes": [
        "athletic shoes",
        "lightweight running shoes",
        "trail running sneakers",
        "marathon training shoes",
        "training shoes",
        "tennis shoes",
        "high-top basketball sneakers",
        "court performance basketball shoes",
        "cleats",
        "soccer cleats",
        "Balance",
        "Sport shoes"
    ],
    "Casual Sneakers": [
        "casual canvas sneakers",
        "everyday lifestyle shoes",
        "streetwear sneaker",
        "textile shoes",
        "indoor shoes"
    ],
    "Hiking Boots": [
        "hiking boots",
        "hiking shoes",
    ],
    "Boots": [
        "Womens boots",
        "Leather boots",
        "Boots"
    ],
    "Dress Shoes": [
        "Heels",
        "Dress Shoes",
        "Fancy",
        "Leather",
        "Leather Shoes"
    ],
    "Work Shoes": [
        "Work shoes",
        "Steel toe",
        "Safety shoes",
        "Medical"
    ],
    "Sandals": [
        "Sandals"
    ]
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_and_combine_csvs(data_dir: str, output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load and combine all CSV files from a directory.
    
    Args:
        data_dir: Path to directory containing CSV files
        output_path: Optional path to save combined CSV
        
    Returns:
        Combined DataFrame
    """
    all_files = glob.glob(os.path.join(data_dir, "*.csv"))
    if not all_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    df_list = [pd.read_csv(f) for f in all_files]
    combined = pd.concat(df_list, ignore_index=True)
    
    if output_path:
        combined.to_csv(output_path, index=False)
        
    return combined


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse date columns with multiple format support.
    
    Handles formats: ISO, MM/DD/YY, YYYYMMDD
    """
    df = df.copy()
    
    for col in ["Arrival Date", "Estimated Arrival Date"]:
        if col not in df.columns:
            continue
            
        s = df[col].astype(str).str.strip()
        
        # Try multiple formats
        parsed_iso = pd.to_datetime(s, errors="coerce")
        parsed_mdy = pd.to_datetime(s, format="%m/%d/%y", errors="coerce")
        parsed_ymd = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
        
        df[col] = parsed_iso.fillna(parsed_mdy).fillna(parsed_ymd)
    
    return df


# =============================================================================
# PRODUCT FILTERING
# =============================================================================

def filter_footwear(
    df: pd.DataFrame, 
    min_company_shipments: int = 100,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Filter DataFrame to only footwear-related shipments.
    
    Args:
        df: Input DataFrame with 'Product Description' column
        min_company_shipments: Minimum shipments for company to be included
        verbose: Print filtering statistics
        
    Returns:
        Filtered DataFrame with 'clean_description' column added
    """
    df = df.copy()
    
    if verbose:
        print(f"Original records: {len(df):,}")
    
    # Filter by company volume
    df = df[df["Company Total Shipments"] > min_company_shipments]
    if verbose:
        print(f"After company volume filter: {len(df):,}")
    
    # Sort by date
    df["Arrival Date"] = pd.to_datetime(df["Arrival Date"], errors="coerce")
    df = df.sort_values(by=["Arrival Date"], ascending=False).reset_index(drop=True)
    
    # Filter for "shoes" keyword
    df = df[df["Product Description"].str.lower().str.contains(r"\bshoes\b", regex=True, na=False)]
    if verbose:
        print(f"After 'shoes' filter: {len(df):,}")
    
    # Remove non-footwear products
    pattern = "|".join(EXCLUDE_WORDS)
    df = df[~df["Product Description"].str.contains(pattern, case=False, na=False)]
    if verbose:
        print(f"After excluding non-footwear: {len(df):,}")
    
    # Extract clean description (context around footwear keywords)
    keyword_pattern = r"(?:\w+\s+){0,2}(" + "|".join(FOOTWEAR_KEYWORDS) + r")(?:\s+\w+){0,2}"
    
    def extract_context(text):
        match = re.search(keyword_pattern, text, flags=re.IGNORECASE)
        return match.group(0) if match else None
    
    df["clean_description"] = df["Product Description"].apply(extract_context)
    df = df.dropna(subset=["clean_description"])
    
    if verbose:
        print(f"Final footwear records: {len(df):,}")
    
    return df


# =============================================================================
# PORT CLEANING
# =============================================================================

def standardize_port_name(port_name: str) -> str:
    """Clean and standardize a port name for matching."""
    if pd.isna(port_name):
        return ""
    name = str(port_name).upper()
    # Remove common suffixes and noise
    name = re.sub(r'[,\.\-/]', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name


def fuzzy_match_ports(
    df: pd.DataFrame, 
    df_ports: pd.DataFrame, 
    col_name: str, 
    threshold: int = 91
) -> pd.DataFrame:
    """
    Match port names using fuzzy string matching.
    
    Args:
        df: DataFrame with port column to match
        df_ports: Reference DataFrame with PORT_NAME, LATITUDE, LONGITUDE, COUNTRY
        col_name: Name of column containing port names
        threshold: Minimum similarity score (0-100)
        
    Returns:
        DataFrame with matched port info columns
    """
    from rapidfuzz import process, fuzz
    
    shoes_ports = df[col_name].tolist()
    ports = df_ports["PORT_NAME"].tolist()
    
    # Compute similarity matrix
    similarity = process.cdist(shoes_ports, ports, scorer=fuzz.token_set_ratio)
    
    best_match_index = np.argmax(similarity, axis=1)
    best_match_score = np.max(similarity, axis=1)
    
    # Apply threshold
    best_match_index = [
        idx if score >= threshold else None 
        for idx, score in zip(best_match_index, best_match_score)
    ]
    
    # Build result DataFrame
    matches = []
    for idx in best_match_index:
        if idx is not None:
            row = df_ports.iloc[idx]
            matches.append((row["PORT_NAME"], row["LATITUDE"], row["LONGITUDE"], row["COUNTRY"]))
        else:
            matches.append((None, None, None, None))
    
    return pd.DataFrame(
        matches, 
        columns=[f"{col_name}_Matched", f"{col_name}_LAT", f"{col_name}_LONG", f"{col_name}_COUNTRY"],
        index=df.index
    )


def apply_manual_port_mappings(
    df: pd.DataFrame, 
    col_prefix: str, 
    manual_ports: Dict
) -> pd.DataFrame:
    """Apply manual port mappings for unmatched ports."""
    df = df.copy()
    
    for port, info in manual_ports.items():
        mask = df[f"{col_prefix}_clean"] == port
        df.loc[mask, f"{col_prefix}_clean_Matched"] = info["PORT_NAME"]
        df.loc[mask, f"{col_prefix}_clean_LAT"] = info["LAT"]
        df.loc[mask, f"{col_prefix}_clean_LONG"] = info["LONG"]
        df.loc[mask, f"{col_prefix}_clean_COUNTRY"] = info["COUNTRY"]
    
    return df


def geocode_ports(
    df: pd.DataFrame, 
    df_ports: pd.DataFrame,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Add geocoded port information to shipment data.
    
    Args:
        df: Shipment DataFrame with dep_port_clean and arr_port_clean columns
        df_ports: Reference port DataFrame
        verbose: Print progress
        
    Returns:
        DataFrame with port coordinates and country codes
    """
    df = df.copy()
    
    # Create clean port name columns if they don't exist
    if "dep_port_clean" not in df.columns:
        df["dep_port_clean"] = df["Departure Port"].apply(standardize_port_name)
    if "arr_port_clean" not in df.columns:
        df["arr_port_clean"] = df["Destination Port"].apply(standardize_port_name)
    
    if verbose:
        print("Fuzzy matching departure ports...")
    df_dep = fuzzy_match_ports(df, df_ports, "dep_port_clean")
    
    if verbose:
        print("Fuzzy matching arrival ports...")
    df_arr = fuzzy_match_ports(df, df_ports, "arr_port_clean")
    
    # Merge results
    for col in df_dep.columns:
        df[col] = df_dep[col]
    for col in df_arr.columns:
        df[col] = df_arr[col]
    
    # Apply manual mappings
    df = apply_manual_port_mappings(df, "dep_port", MANUAL_PORTS_DEPARTURE)
    df = apply_manual_port_mappings(df, "arr_port", MANUAL_PORTS_ARRIVAL)
    
    # Report unmatched
    if verbose:
        dep_na = df["dep_port_clean_Matched"].isna().sum()
        arr_na = df["arr_port_clean_Matched"].isna().sum()
        print(f"Unmatched departure ports: {dep_na:,}")
        print(f"Unmatched arrival ports: {arr_na:,}")
    
    return df


# =============================================================================
# COMPANY/SUPPLIER NAME CLEANING
# =============================================================================

def clean_entity_name(name: str) -> str:
    """
    Clean a company or supplier name for matching.
    
    Removes suffixes (Inc, LLC, etc.), noise words, and normalizes whitespace.
    """
    name = str(name).lower()
    
    # Remove "for delivery to" patterns
    name = re.sub(r'\b(for\s+(delivery|deliv(e?ry)?)\s+to)\b', '', name)
    
    # Remove corporate suffixes
    suffixes = r'\b(inc|llc|corp|corporation|ltd|limited|lp|co|ag|plc|company|international|intl|group|gmbh)\b\.?'
    name = re.sub(suffixes, '', name)
    
    # Remove noise words
    noise = r'\b(the|store|shop|outlet|warehouse|distribution|center|centre|dept|department|address)\b'
    name = re.sub(noise, '', name)
    
    # Separate letters from numbers
    name = re.sub(r'([a-z])([0-9])', r'\1 \2', name)
    
    # Keep only alphanumeric and spaces
    name = re.sub(r'[^a-z0-9\s]', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip()
    
    return name


def get_meaningful_tokens(name: str) -> List[str]:
    """Extract meaningful tokens from a cleaned name."""
    tokens = name.split()
    return [t for t in tokens if len(t) > 1 and not t.isdigit()]


def cluster_entity_names(
    names: pd.Series, 
    threshold: int = 92,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Cluster similar entity names using fuzzy matching and graph clustering.
    
    Args:
        names: Series of entity names to cluster
        threshold: Minimum similarity score for clustering (0-100)
        verbose: Print cluster examples
        
    Returns:
        DataFrame with columns: original name, cleaned, canonical
    """
    from rapidfuzz import fuzz
    import networkx as nx
    
    # Create working DataFrame
    df = pd.DataFrame({"name": names.unique()}).reset_index(drop=True)
    df["cleaned"] = df["name"].apply(clean_entity_name)
    df["tokens"] = df["cleaned"].apply(get_meaningful_tokens)
    df["core_brand"] = df["tokens"].apply(lambda x: x[0] if x else "")
    
    # Build similarity graph (only compare same core brand for efficiency)
    G = nx.Graph()
    for i in range(len(df)):
        G.add_node(i)
    
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            # Only compare same brand
            if df.loc[i, "core_brand"] != df.loc[j, "core_brand"]:
                continue
            
            score = fuzz.token_set_ratio(df.loc[i, "cleaned"], df.loc[j, "cleaned"])
            
            if score >= threshold:
                G.add_edge(i, j)
    
    # Get connected components as clusters
    clusters = list(nx.connected_components(G))
    
    cluster_map = {}
    for cluster_id, nodes in enumerate(clusters):
        for node in nodes:
            cluster_map[node] = cluster_id
    
    df["cluster"] = df.index.map(cluster_map)
    
    # Assign unique IDs to singletons
    max_cluster = df["cluster"].max() if df["cluster"].notna().any() else -1
    singleton_mask = df["cluster"].isna()
    df.loc[singleton_mask, "cluster"] = range(
        int(max_cluster) + 1,
        int(max_cluster) + 1 + singleton_mask.sum()
    )
    df["cluster"] = df["cluster"].astype(int)
    
    # Select canonical name for each cluster (most common cleaned form)
    def get_canonical(group):
        clean_counts = group["cleaned"].value_counts()
        most_common = clean_counts.index[0]
        candidates = group[group["cleaned"] == most_common]["name"]
        return candidates.iloc[0] if len(candidates) > 0 else group["name"].iloc[0]
    
    canonical_map = df.groupby("cluster").apply(get_canonical).to_dict()
    df["canonical"] = df["cluster"].map(canonical_map)
    
    if verbose:
        multi_clusters = df.groupby("cluster").filter(lambda x: len(x) > 1)
        for cid, grp in multi_clusters.groupby("cluster"):
            print(f"\nCluster {cid} → {grp['canonical'].iloc[0]}:")
            print(f"  {grp['name'].tolist()}")
    
    return df[["name", "cleaned", "canonical"]]


def add_clean_entity_names(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Add deduplicated company and supplier name columns.
    
    Args:
        df: DataFrame with 'Company Name' and 'Supplier Name' columns
        
    Returns:
        DataFrame with 'company_name_clean' and 'supplier_name_clean' columns
    """
    df = df.copy()
    
    if verbose:
        print("Clustering company names...")
    company_clusters = cluster_entity_names(df["Company Name"])
    company_map = dict(zip(company_clusters["name"], company_clusters["canonical"]))
    df["company_name_clean"] = df["Company Name"].map(company_map)
    
    if verbose:
        print("Clustering supplier names...")
    supplier_clusters = cluster_entity_names(df["Supplier Name"])
    supplier_map = dict(zip(supplier_clusters["name"], supplier_clusters["canonical"]))
    df["supplier_name_clean"] = df["Supplier Name"].map(supplier_map)
    
    return df


# =============================================================================
# COUNTRY CODE MAPPING
# =============================================================================

def fix_supplier_country_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing supplier country codes using country name mapping.
    """
    df = df.copy()
    
    mask = df["Supplier Country Code"].isna()
    df.loc[mask, "Supplier Country Code"] = df.loc[mask, "Supplier Country"].map(COUNTRY_NAME_TO_CODE)
    
    # Fill remaining with "Unknown"
    df["Supplier Country Code"].fillna("Unknown", inplace=True)
    
    return df


# =============================================================================
# DERIVED FEATURES
# =============================================================================

def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add date-derived features."""
    df = df.copy()
    
    df["Arrival Date"] = pd.to_datetime(df["Arrival Date"])
    df["arrival_year"] = df["Arrival Date"].dt.year
    df["arrival_month"] = df["Arrival Date"].dt.month
    df["arrival_day"] = df["Arrival Date"].dt.day
    df["arrival_weekday"] = df["Arrival Date"].dt.weekday
    df["day_of_year"] = df["Arrival Date"].dt.dayofyear
    
    return df


def add_shipping_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add shipping-related derived features."""
    df = df.copy()
    
    # Haversine distance
    R = 6371  # Earth radius in km
    lat1 = np.radians(df["dep_port_clean_LAT"].values)
    lon1 = np.radians(df["dep_port_clean_LONG"].values)
    lat2 = np.radians(df["arr_port_clean_LAT"].values)
    lon2 = np.radians(df["arr_port_clean_LONG"].values)
    
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    df["shipping_distance"] = R * c
    
    # Delay
    df["delay_days"] = (
        pd.to_datetime(df["Arrival Date"]) - 
        pd.to_datetime(df["Estimated Arrival Date"])
    ).dt.days
    
    # Cost per kg
    df["cost_per_kg"] = (df["Value in USD (CIF)"] / df["Weight"]).fillna(0)
    
    # Risk indicators
    df["country_risk"] = (df["Company China Concentration"] > 0.70).astype(int)
    df["carrier_risk"] = (df["Company Scac Codes Diversity"] > 0.3).astype(int)
    
    # Volume features
    df["supplier_count"] = df.groupby("Company Name")["Supplier Name"].transform("nunique")
    
    dept_port_volume = df["Departure Port"].value_counts()
    df["dept_port_volume"] = df["Departure Port"].map(dept_port_volume)
    
    arr_port_volume = df["Destination Port"].value_counts()
    df["arr_port_volume"] = df["Destination Port"].map(arr_port_volume)
    
    # Route frequency
    route_counts = df.groupby(["Departure Port", "Destination Port"]).size()
    df["route_freq"] = df.apply(
        lambda x: route_counts.get((x["Departure Port"], x["Destination Port"]), 0), 
        axis=1
    )
    
    return df


# =============================================================================
# EMBEDDINGS AND CATEGORIZATION
# =============================================================================

def generate_local_embeddings(
    descriptions: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 128,
    save_path: Optional[str] = None,
    verbose: bool = True
) -> np.ndarray:
    """
    Generate embeddings using SentenceTransformers (local, free).
    
    Args:
        descriptions: List of text descriptions to embed
        model_name: HuggingFace model name
        batch_size: Batch size for encoding
        save_path: Optional path to save embeddings as .npy
        verbose: Show progress bar
        
    Returns:
        Numpy array of embeddings (n_samples, embedding_dim)
    """
    from sentence_transformers import SentenceTransformer
    
    if verbose:
        print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    if verbose:
        print(f"Encoding {len(descriptions):,} descriptions...")
    embeddings = model.encode(descriptions, batch_size=batch_size, show_progress_bar=verbose)
    
    if save_path:
        np.save(save_path, embeddings)
        if verbose:
            print(f"Saved embeddings to {save_path}")
    
    return embeddings


def generate_openai_embeddings(
    texts: List[str],
    model: str = "text-embedding-3-small",
    batch_size: int = 512,
    save_path: Optional[str] = None,
    verbose: bool = True
) -> np.ndarray:
    """
    Generate embeddings using OpenAI API.
    
    Requires OPENAI_API_KEY environment variable.
    
    Args:
        texts: List of texts to embed
        model: OpenAI embedding model name
        batch_size: Batch size for API calls
        save_path: Optional path to save embeddings as .npy
        verbose: Print progress
        
    Returns:
        Numpy array of embeddings (n_samples, embedding_dim)
    """
    from openai import OpenAI
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set. Check your .env file.")
    
    client = OpenAI(api_key=api_key)
    
    all_embeddings = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        if verbose:
            batch_num = i // batch_size + 1
            print(f"Processing batch {batch_num}/{n_batches}...")
        
        response = client.embeddings.create(model=model, input=batch)
        all_embeddings.extend([d.embedding for d in response.data])
    
    embeddings = np.array(all_embeddings)
    
    if save_path:
        np.save(save_path, embeddings)
        if verbose:
            print(f"Saved embeddings to {save_path}")
    
    return embeddings


def compute_category_prototypes(
    category_examples: Dict[str, List[str]],
    embed_func,
    save_path: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, np.ndarray]:
    """
    Compute category prototype vectors from example descriptions.
    
    Args:
        category_examples: Dict mapping category names to example descriptions
        embed_func: Function to generate embeddings (local or OpenAI)
        save_path: Optional path to save prototypes as .npz
        verbose: Print progress
        
    Returns:
        Dict mapping category names to prototype vectors
    """
    prototypes = {}
    
    for cat, examples in category_examples.items():
        if verbose:
            print(f"Computing prototype for '{cat}'...")
        embs = embed_func(examples, verbose=False)
        prototypes[cat] = np.mean(embs, axis=0)
    
    if save_path:
        np.savez(save_path, **prototypes)
        if verbose:
            print(f"Saved prototypes to {save_path}")
    
    return prototypes


def classify_by_prototypes(
    embeddings: np.ndarray,
    prototypes: Dict[str, np.ndarray],
    threshold: Optional[float] = None,
    default_category: str = "Shoes"
) -> Tuple[List[str], np.ndarray]:
    """
    Classify items by cosine similarity to category prototypes.
    
    Args:
        embeddings: Item embeddings (n_samples, embedding_dim)
        prototypes: Dict of category name -> prototype vector
        threshold: Optional minimum similarity threshold
        default_category: Category to assign if below threshold
        
    Returns:
        Tuple of (predicted labels list, similarity scores array)
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    cats = list(prototypes.keys())
    cat_matrix = np.vstack([prototypes[c] for c in cats])
    
    # Compute similarities
    sims = cosine_similarity(embeddings, cat_matrix)
    
    best_idx = sims.argmax(axis=1)
    best_score = sims.max(axis=1)
    
    if threshold is not None:
        labels = [
            cats[i] if score > threshold else default_category
            for i, score in zip(best_idx, best_score)
        ]
    else:
        labels = [cats[i] for i in best_idx]
    
    return labels, sims


def cluster_with_kmeans(
    embeddings: np.ndarray,
    n_clusters: int = 25,
    batch_size: int = 1000,
    random_state: int = 42
) -> np.ndarray:
    """
    Cluster embeddings using MiniBatchKMeans.
    
    Args:
        embeddings: Item embeddings
        n_clusters: Number of clusters
        batch_size: Batch size for MiniBatchKMeans
        random_state: Random seed
        
    Returns:
        Array of cluster labels
    """
    from sklearn.cluster import MiniBatchKMeans
    
    # Suppress tokenizers warning
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state, batch_size=batch_size)
    labels = kmeans.fit_predict(embeddings)
    
    return labels


def extract_cluster_keywords(
    df: pd.DataFrame,
    text_column: str,
    cluster_column: str,
    n_keywords: int = 10,
    verbose: bool = True
) -> Dict[int, List[str]]:
    """
    Extract top keywords per cluster using TF-IDF.
    
    Args:
        df: DataFrame with text and cluster columns
        text_column: Name of text column
        cluster_column: Name of cluster label column
        n_keywords: Number of keywords to extract per cluster
        verbose: Print results
        
    Returns:
        Dict mapping cluster ID to list of keywords
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    keywords = {}
    n_clusters = df[cluster_column].nunique()
    
    for cluster_id in range(n_clusters):
        cluster_texts = df[df[cluster_column] == cluster_id][text_column].tolist()
        
        if not cluster_texts:
            keywords[cluster_id] = []
            continue
        
        vectorizer = TfidfVectorizer(stop_words="english")
        X = vectorizer.fit_transform(cluster_texts)
        
        # Average TF-IDF score per word
        scores = np.asarray(X.mean(axis=0)).ravel()
        top_idx = scores.argsort()[::-1][:n_keywords]
        top_words = [vectorizer.get_feature_names_out()[i] for i in top_idx]
        
        keywords[cluster_id] = top_words
        
        if verbose:
            print(f"Cluster {cluster_id}: {', '.join(top_words)}")
    
    return keywords


def add_categories(
    df: pd.DataFrame,
    use_openai: bool = True,
    use_local: bool = True,
    save_embeddings: bool = True,
    load_if_exists: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Add category columns using embedding-based classification.
    
    Args:
        df: DataFrame with 'clean_description' column
        use_openai: Generate OpenAI embeddings and categories
        use_local: Generate local (SentenceTransformers) embeddings and categories
        save_embeddings: Save embeddings to .npy files
        load_if_exists: Load embeddings from .npy if they exist (skip regeneration)
        verbose: Print progress
        
    Returns:
        DataFrame with added category columns
    """
    import os
    
    df = df.copy()
    descriptions = df["clean_description"].astype(str).tolist()
    
    # Local embeddings
    if use_local:
        if verbose:
            print("\n=== Local Embeddings (SentenceTransformers) ===")
        
        local_path = "embeddings_local.npy"
        
        # Try to load existing embeddings
        if load_if_exists and os.path.exists(local_path):
            if verbose:
                print(f"Loading existing embeddings from {local_path}")
            local_emb = np.load(local_path)
            
            # Verify length matches
            if len(local_emb) != len(df):
                if verbose:
                    print(f"Warning: Saved embeddings ({len(local_emb)}) don't match data ({len(df)}). Regenerating...")
                local_emb = generate_local_embeddings(
                    descriptions,
                    save_path=local_path if save_embeddings else None,
                    verbose=verbose
                )
        else:
            local_emb = generate_local_embeddings(
                descriptions,
                save_path=local_path if save_embeddings else None,
                verbose=verbose
            )
        
        # Category prototypes
        local_prototypes = compute_category_prototypes(
            CATEGORY_EXAMPLES,
            lambda texts, verbose=True: generate_local_embeddings(texts, verbose=verbose),
            verbose=verbose
        )
        
        # Classify
        labels, _ = classify_by_prototypes(
            local_emb, local_prototypes, threshold=0.3, default_category="Shoes"
        )
        df["Category_local"] = labels
        
        # KMeans clustering
        if verbose:
            print("Running KMeans clustering...")
        df["Cluster"] = cluster_with_kmeans(local_emb)
    
    # OpenAI embeddings
    if use_openai:
        if verbose:
            print("\n=== OpenAI Embeddings ===")
        
        openai_path = "embeddings_openai.npy"
        prototypes_path = "category_prototypes_openai.npz"
        
        # Try to load existing embeddings
        if load_if_exists and os.path.exists(openai_path):
            if verbose:
                print(f"Loading existing embeddings from {openai_path}")
            openai_emb = np.load(openai_path)
            
            # Verify length matches
            if len(openai_emb) != len(df):
                if verbose:
                    print(f"Warning: Saved embeddings ({len(openai_emb)}) don't match data ({len(df)}). Regenerating...")
                openai_emb = generate_openai_embeddings(
                    descriptions,
                    save_path=openai_path if save_embeddings else None,
                    verbose=verbose
                )
        else:
            openai_emb = generate_openai_embeddings(
                descriptions,
                save_path=openai_path if save_embeddings else None,
                verbose=verbose
            )
        
        # Category prototypes - also check for saved
        if load_if_exists and os.path.exists(prototypes_path):
            if verbose:
                print(f"Loading existing prototypes from {prototypes_path}")
            data = np.load(prototypes_path)
            openai_prototypes = {key: data[key] for key in data.files}
        else:
            openai_prototypes = compute_category_prototypes(
                CATEGORY_EXAMPLES,
                lambda texts, verbose=True: generate_openai_embeddings(texts, verbose=verbose),
                save_path=prototypes_path if save_embeddings else None,
                verbose=verbose
            )
        
        # Classify (no threshold for OpenAI)
        labels, _ = classify_by_prototypes(openai_emb, openai_prototypes)
        df["Category_openAI"] = labels
    
    # Add embedding index for reference
    df["embedding_index"] = np.arange(len(df))
    
    return df


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_full_cleaning_pipeline(
    raw_data_dir: str,
    ports_csv_path: str,
    output_path: Optional[str] = None,
    add_embeddings: bool = False,
    use_openai: bool = True,
    use_local: bool = True,
    load_embeddings_if_exist: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Run the complete data cleaning pipeline.
    
    Args:
        raw_data_dir: Directory containing raw CSV files
        ports_csv_path: Path to ports reference CSV
        output_path: Optional path to save cleaned data
        add_embeddings: Whether to generate embeddings and categories
        use_openai: Use OpenAI embeddings (requires API key)
        use_local: Use local SentenceTransformer embeddings
        load_embeddings_if_exist: Load saved .npy files instead of regenerating
        verbose: Print progress
        
    Returns:
        Cleaned DataFrame
    """
    # Load data
    if verbose:
        print("Loading raw data...")
    df = load_and_combine_csvs(raw_data_dir)
    
    # Parse dates
    if verbose:
        print("Parsing dates...")
    df = parse_dates(df)
    
    # Filter footwear
    if verbose:
        print("Filtering for footwear...")
    df = filter_footwear(df, verbose=verbose)
    
    # Load ports reference
    df_ports = pd.read_csv(ports_csv_path)
    
    # Geocode ports
    if verbose:
        print("Geocoding ports...")
    df = geocode_ports(df, df_ports, verbose=verbose)
    
    # Remove records with unmatched ports
    df = df[df["dep_port_clean_Matched"].notna()]
    df = df[df["arr_port_clean_Matched"].notna()]
    
    # Add date features
    if verbose:
        print("Adding date features...")
    df = add_date_features(df)
    
    # Add shipping features
    if verbose:
        print("Adding shipping features...")
    df = add_shipping_features(df)
    
    # Clean entity names
    if verbose:
        print("Cleaning entity names...")
    df = add_clean_entity_names(df, verbose=verbose)
    
    # Fix country codes
    if verbose:
        print("Fixing country codes...")
    df = fix_supplier_country_codes(df)
    
    # Add embeddings and categories
    if add_embeddings:
        if verbose:
            print("\nGenerating embeddings and categories...")
        df = add_categories(
            df, 
            use_openai=use_openai, 
            use_local=use_local, 
            load_if_exists=load_embeddings_if_exist,
            verbose=verbose
        )
    
    if output_path:
        df.to_csv(output_path, index=False)
        if verbose:
            print(f"Saved cleaned data to {output_path}")
    
    if verbose:
        print(f"\nFinal dataset: {len(df):,} records")
    
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Clean footwear import data")
    parser.add_argument("--raw-dir", required=True, help="Directory with raw CSV files")
    parser.add_argument("--ports-csv", required=True, help="Path to ports reference CSV")
    parser.add_argument("--output", required=True, help="Output path for cleaned CSV")
    parser.add_argument("--add-embeddings", action="store_true", help="Generate embeddings and categories")
    parser.add_argument("--no-openai", action="store_true", help="Skip OpenAI embeddings (use local only)")
    
    args = parser.parse_args()
    
    run_full_cleaning_pipeline(
        raw_data_dir=args.raw_dir,
        ports_csv_path=args.ports_csv,
        output_path=args.output,
        add_embeddings=args.add_embeddings,
        use_openai=not args.no_openai
    )
