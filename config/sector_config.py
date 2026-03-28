#!/usr/bin/env python3
"""
Sector Configuration: Dynamic Regime-Adaptive Volatility Filter
Loads macro regime from macro_status.json and applies sector-specific volatility thresholds.
"""

import json
import os

# Default fallback if macro data is missing
DEFAULT_REGIME = "Regime_1_Goldilocks"

# The Dynamic Threshold Matrix - Regime-Adaptive Volatility Limits
REGIME_THRESHOLDS = {
    # Technology (XLK)
    "Technology": { 
        "Regime_1_Goldilocks": 0.36, 
        "Regime_2_Reflation": 0.24, 
        "Regime_3_Stagflation": 0.18, 
        "Regime_4_Recession": 0.21 
    },
    # Healthcare (XLV)
    "Healthcare": { 
        "Regime_1_Goldilocks": 0.22, 
        "Regime_2_Reflation": 0.20, 
        "Regime_3_Stagflation": 0.22, 
        "Regime_4_Recession": 0.20 
    },
    # Energy (XLE)
    "Energy": { 
        "Regime_1_Goldilocks": 0.30, 
        "Regime_2_Reflation": 0.39, 
        "Regime_3_Stagflation": 0.45, 
        "Regime_4_Recession": 0.18 
    },
    # Industrials (XLI)
    "Industrials": { 
        "Regime_1_Goldilocks": 0.30, 
        "Regime_2_Reflation": 0.275, 
        "Regime_3_Stagflation": 0.20, 
        "Regime_4_Recession": 0.175 
    },
    # Consumer Defensive (XLP)
    "Consumer Defensive": { 
        "Regime_1_Goldilocks": 0.20, 
        "Regime_2_Reflation": 0.18, 
        "Regime_3_Stagflation": 0.24, 
        "Regime_4_Recession": 0.20 
    },
    # Financial Services (XLF)
    "Financial Services": { 
        "Regime_1_Goldilocks": 0.36, 
        "Regime_2_Reflation": 0.36, 
        "Regime_3_Stagflation": 0.24, 
        "Regime_4_Recession": 0.15 
    }
}

# Legacy static sector parameters (kept for backward compatibility)
SECTOR_PARAMS = {
    "Technology": {
        "max_pe": 40,
        "max_beta": 1.5,
        "risk_metric": "Rule of 40",
        "focus": "Unit Economics",
        "alpha_driver": "Structural Alpha",
        "logic": "Revenue growth was the primary proxy... now unit economics.",
        "key_metrics": ["Revenue Growth %", "EBITDA Margin %", "Rule of 40 Score"]
    },
    "Communication Services": {
        "max_pe": 30,
        "max_volatility": 0.55,
        "max_beta": 1.4,
        "risk_metric": "Churn Rate",
        "focus": "Growth"
    },
    "Consumer Cyclical": {
        "max_pe": 35,
        "max_volatility": 0.60,
        "max_beta": 1.6,
        "risk_metric": "Inventory Turnover",
        "focus": "Efficiency"
    },
    "Consumer Defensive": {
        "max_pe": 20,
        "max_beta": 0.8,
        "risk_metric": "Gross Margin Stability",
        "focus": "Pricing Power",
        "alpha_driver": "Foundational Darwinism",
        "logic": "The rising tide no longer lifts all boats. Bifurcation between Compounders and Value Traps.",
        "key_metrics": ["Gross Margin Stability", "Pricing Power", "Market Share"]
    },
    "Energy": {
        "target_volatility": 0.35,
        "min_dividend_yield": 0.025,
        "max_pe_ratio": 15.0,
        "min_fcf_yield": 0.08,
        "valuation_method": "conservative_dcf",
        "beta_limit": 1.4,
        "max_downside_beta": 1.0,
        "max_iv_hv_ratio": 1.3,
        "alpha_driver": "Energy Quadrilemma & Computational Density",
        "logic": "Disconnection of pricing from geopolitical premiums.",
        "focus": "Free Cash Flow Yield & Buybacks",
        "key_metrics": ["Free Cash Flow Yield", "Buyback Yield", "FCF Conversion"]
    },
    "Financial Services": {
        "max_pe": 18,
        "max_beta": 1.1,
        "risk_metric": "Tangible Book Value",
        "focus": "ROE vs Cost of Equity",
        "alpha_driver": "Forensic Alpha",
        "logic": "Manufacturing leverage, not widgets. Growth without balance sheet fortification is insolvency.",
        "key_metrics": ["Tangible Book Value", "ROE", "Cost of Equity", "Tier 1 Capital Ratio"]
    },
    "Healthcare": {
        "max_pe": 30,
        "max_beta": 1.3,
        "risk_metric": "Cash Flow Durability",
        "focus": "Solvency Constraints",
        "alpha_driver": "Solvency Constraints",
        "logic": "End of the Growth at Any Cost era. Medicare Trust depletion risk.",
        "key_metrics": ["Operating Cash Flow", "FCF Durability", "Debt/Equity"]
    },
    "Industrials": {
        "max_pe": 25,
        "max_beta": 1.2,
        "risk_metric": "ROIC",
        "focus": "Aftermarket Moats",
        "alpha_driver": "Tangible Value Renaissance",
        "logic": "Capital expenditure supercycle driven by electrification.",
        "key_metrics": ["ROIC", "Aftermarket Revenue %", "Capex Efficiency"]
    },
    "Basic Materials": {
        "max_pe": 20,
        "max_volatility": 0.50,
        "max_beta": 1.3,
        "risk_metric": "Net Debt/EBITDA",
        "focus": "Cyclical"
    },
    "Real Estate": {
        "max_pe": 50,
        "max_volatility": 0.30,
        "max_beta": 0.9,
        "risk_metric": "FFO Yield vs 10Y Treasury",
        "focus": "FFO Yield Spread",
        "alpha_driver": "Great Bifurcation",
        "logic": "Yield compression era is obsolete. Require >200bps spread over 10Y Treasury.",
        "key_metrics": ["FFO Yield", "10Y Treasury Spread", "Occupancy Rate"]
    },
    "Utilities": {
        "max_pe": 20,
        "max_volatility": 0.20,
        "max_beta": 0.6,
        "risk_metric": "ROE vs Authorized Return",
        "focus": "Regulatory Arbitrage",
        "alpha_driver": "Regulatory Arbitrage",
        "logic": "Not a standard corporate enterprise... government-sanctioned monopoly. Avoid Bond Proxy Fallacy. Avoid Stranded Assets.",
        "key_metrics": ["ROE", "Authorized Return", "Regulatory Rate Base"]
    }
}

# Default 'Generalist' configuration for unknown sectors
GENERALIST_PARAMS = {
    "max_pe": 20, 
    "max_volatility": 0.40, 
    "max_beta": 1.2,
    "risk_metric": "ROIC", 
    "focus": "Value"
}

# Sector-Specific DCF Parameters for PROMETHEUS v3.0
# Maps tickers to their fundamental assumptions for 3-Stage DCF
PROMETHEUS_DCF_PARAMS = {
    "NVDA": {
        "growth_rate_high": 0.18,  # 18% high growth
        "years_high_growth": 7,    # 7 years high growth period
        "beta": 1.6,               # High beta
        "sector": "Technology"
    },
    "APA": {
        "growth_rate_high": 0.06,  # 6% moderate growth
        "years_high_growth": 4,    # 4 years growth period
        "beta": 1.2,               # Mean reversion beta
        "sector": "Energy",
        "focus": "High Dividend/FCF"
    },
    "EOG": {
        "growth_rate_high": 0.06,  # 6% moderate growth
        "years_high_growth": 4,    # 4 years growth period
        "beta": 1.2,               # Mean reversion beta
        "sector": "Energy",
        "focus": "High Dividend/FCF"
    },
    "VUAA.L": {
        "skip_dcf": True,          # Benchmark/ETF - skip DCF and Forensic
        "skip_forensic": True,
        "sector": "ETF"
    }
}

# Sector name normalization mappings
SECTOR_ALIASES = {
    "tech": "Technology",
    "information technology": "Technology",
    "it": "Technology",
    "software": "Technology",
    "semiconductors": "Technology",
    "financials": "Financial Services",
    "financial": "Financial Services",
    "banks": "Financial Services",
    "banking": "Financial Services",
    "health care": "Healthcare",
    "healthcare": "Healthcare",
    "pharmaceuticals": "Healthcare",
    "biotech": "Healthcare",
    "biotechnology": "Healthcare",
    "consumer staples": "Consumer Defensive",
    "staples": "Consumer Defensive",
    "consumer defensive": "Consumer Defensive",
    "consumer discretionary": "Consumer Cyclical",
    "discretionary": "Consumer Cyclical",
    "consumer cyclical": "Consumer Cyclical",
    "telecommunications": "Communication Services",
    "telecom": "Communication Services",
    "communication services": "Communication Services",
    "communications": "Communication Services",
    "materials": "Basic Materials",
    "basic materials": "Basic Materials",
    "reit": "Real Estate",
    "real estate": "Real Estate",
    "reits": "Real Estate",
    "energy": "Energy",
    "industrials": "Industrials",
    "industrial": "Industrials",
    "utilities": "Utilities",
    "utility": "Utilities"
}


def get_sector_params(sector_name: str) -> dict:
    """
    Loads macro regime and returns specific volatility limits.
    
    This is the NEW dynamic function that uses regime-adaptive thresholds.
    
    Args:
        sector_name: Sector name (e.g., "Technology", "Energy")
    
    Returns:
        Dictionary with max_volatility and regime_used
    """
    regime = DEFAULT_REGIME
    try:
        if os.path.exists("macro_status.json"):
            with open("macro_status.json", "r") as f:
                data = json.load(f)
                # Handle both old and new JSON structure
                regime = data.get("regime_name", DEFAULT_REGIME)
                if not regime or regime == "UNKNOWN":
                    regime = DEFAULT_REGIME
                print(f"[CONFIG] Loading Regime: {regime}")
    except Exception as e:
        print(f"[WARN] Could not load macro data: {e}. Using Default.")

    # Normalize sector name
    normalized_sector = normalize_sector_name(sector_name)
    
    # Get thresholds for the sector
    thresholds = REGIME_THRESHOLDS.get(normalized_sector, {})
    max_vol = thresholds.get(regime, 0.25)  # Default 25% if fails
    
    return {
        "max_volatility": max_vol,
        "regime_used": regime
    }


def normalize_sector_name(sector_name: str) -> str:
    """
    Normalize sector name to match REGIME_THRESHOLDS keys.
    
    Args:
        sector_name: Input sector name
    
    Returns:
        Normalized sector name
    """
    if not sector_name:
        return ""
    
    normalized = sector_name.strip()
    
    # Check exact match first
    if normalized in REGIME_THRESHOLDS:
        return normalized
    
    # Check aliases
    normalized_lower = normalized.lower()
    if normalized_lower in SECTOR_ALIASES:
        mapped = SECTOR_ALIASES[normalized_lower]
        if mapped in REGIME_THRESHOLDS:
            return mapped
    
    # Try case-insensitive match
    for key in REGIME_THRESHOLDS.keys():
        if normalized_lower == key.lower():
            return key
    
    return normalized


def get_sector_rules(sector_name: str) -> dict:
    """
    Get sector-specific valuation and quality rules.
    
    This is the LEGACY function kept for backward compatibility.
    It now includes dynamic max_volatility from regime detection.
    
    Args:
        sector_name: Sector name
    
    Returns:
        Dictionary containing sector-specific parameters
    """
    if not sector_name:
        return GENERALIST_PARAMS
    
    # Normalize input
    normalized = sector_name.strip().lower()
    
    # Check if it's already an exact match (case-insensitive)
    for sector_key in SECTOR_PARAMS.keys():
        if normalized == sector_key.lower():
            rules = SECTOR_PARAMS[sector_key].copy()
            # Override max_volatility with dynamic regime-based value
            dynamic_params = get_sector_params(sector_key)
            rules["max_volatility"] = dynamic_params["max_volatility"]
            rules["regime_used"] = dynamic_params["regime_used"]
            return rules
    
    # Check aliases
    if normalized in SECTOR_ALIASES:
        mapped_sector = SECTOR_ALIASES[normalized]
        if mapped_sector in SECTOR_PARAMS:
            rules = SECTOR_PARAMS[mapped_sector].copy()
            dynamic_params = get_sector_params(mapped_sector)
            rules["max_volatility"] = dynamic_params["max_volatility"]
            rules["regime_used"] = dynamic_params["regime_used"]
            return rules
    
    # Try partial matching
    for sector_key in SECTOR_PARAMS.keys():
        sector_lower = sector_key.lower()
        if normalized in sector_lower or sector_lower in normalized:
            rules = SECTOR_PARAMS[sector_key].copy()
            dynamic_params = get_sector_params(sector_key)
            rules["max_volatility"] = dynamic_params["max_volatility"]
            rules["regime_used"] = dynamic_params["regime_used"]
            return rules
    
    # Default to Generalist with dynamic volatility
    rules = GENERALIST_PARAMS.copy()
    dynamic_params = get_sector_params("Technology")  # Use Tech as fallback for regime
    rules["max_volatility"] = dynamic_params["max_volatility"]
    rules["regime_used"] = dynamic_params["regime_used"]
    return rules


def list_available_sectors() -> list:
    """Get a list of all available sector names."""
    return list(SECTOR_PARAMS.keys())


def get_sector_focus(sector_name: str) -> str:
    """Get the focus type for a given sector."""
    rules = get_sector_rules(sector_name)
    return rules.get("focus", "Value")


def get_risk_tolerance(sector_name: str) -> str:
    """Get the risk tolerance level for a given sector."""
    rules = get_sector_rules(sector_name)
    max_vol = rules.get("max_volatility", 0.40)
    
    if max_vol <= 0.25:
        return "low"
    elif max_vol <= 0.40:
        return "medium"
    else:
        return "high"


def get_risk_metric(sector_name: str) -> str:
    """Get the primary risk metric for a given sector."""
    rules = get_sector_rules(sector_name)
    return rules.get("risk_metric", "ROIC")


if __name__ == "__main__":
    # Test the function with various inputs
    test_cases = [
        "Technology",
        "Energy",
        "Healthcare",
        "Consumer Defensive",
        "Financial Services",
        "Industrials"
    ]
    
    print("=" * 70)
    print("REGIME-ADAPTIVE SECTOR CONFIGURATION TEST")
    print("=" * 70)
    print()
    
    for test_input in test_cases:
        params = get_sector_params(test_input)
        rules = get_sector_rules(test_input)
        
        print(f"Sector: {test_input}")
        print(f"  Regime: {params['regime_used']}")
        print(f"  Max Volatility: {params['max_volatility']:.2%}")
        print(f"  Focus: {rules.get('focus', 'N/A')}")
        print()
