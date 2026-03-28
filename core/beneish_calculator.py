#!/usr/bin/env python3
"""
Beneish M-Score Calculator
Earnings Manipulation Detection Model
"""

import sys
import os

# --- PROMETHEUS v4 PATH SETUP ---
# Allow importing from sibling directories (config, core, data)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)  # PROMETHEUS_v4 root
sys.path.append(os.path.join(parent_dir, 'config'))
sys.path.append(os.path.join(parent_dir, 'data'))
sys.path.append(os.path.join(parent_dir, 'core'))
# --------------------------------

from typing import Dict, Optional, Tuple, Any
import warnings


REQUIRED_FIELDS = [
    "receivables",
    "sales_revenue",
    "cost_of_goods_sold",
    "sga_expense",
    "depreciation",
    "total_assets",
    "current_assets",
    "property_plant_equipment",
    "current_liabilities",
    "long_term_debt",
    "net_income",
    "operating_cash_flow",
]


def validate_forensic_data(manual_data: Optional[Dict]) -> Dict[str, Any]:
    """
    Validate that required Beneish forensic inputs are present.

    Distinguishes strictly between 0.0 (valid reported value) and None/missing.

    Returns a dictionary:
        {
          "valid": bool,
          "missing_current": [...],
          "missing_previous": [...],
          "missing_fields": [...],
          "tata_critical": bool
        }
    """
    result = {
        "valid": False,
        "missing_current": [],
        "missing_previous": [],
        "missing_fields": [],
        "tata_critical": False,
    }

    if manual_data is None:
        # Complete data vacuum
        result["missing_fields"] = REQUIRED_FIELDS.copy()
        return result

    curr = manual_data.get("current_year", {}) or {}
    prev = manual_data.get("previous_year", {}) or {}

    for field in REQUIRED_FIELDS:
        curr_missing = field not in curr or curr.get(field) is None
        prev_missing = field not in prev or prev.get(field) is None

        if curr_missing:
            result["missing_current"].append(field)
        if prev_missing:
            result["missing_previous"].append(field)
        if curr_missing or prev_missing:
            result["missing_fields"].append(field)

    # TATA (Total Accruals to Total Assets) priority:
    # If operating_cash_flow (netCashProvidedByOperatingActivities) or total_assets are missing,
    # we consider this a critical data vacuum.
    if (
        "operating_cash_flow" in result["missing_fields"]
        or "total_assets" in result["missing_fields"]
    ):
        result["tata_critical"] = True

    result["valid"] = len(result["missing_fields"]) == 0
    return result


def calculate_m_score(
    ticker: str, year: str, manual_data: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Calculate Beneish M-Score for earnings manipulation detection
    with HARD_REJECT semantics for data vacuums.

    Returns a structured dictionary instead of (None, {}), e.g.:
        {
          "m_score": float | None,
          "verdict": "CLEAR" | "FRAUD_ALERT" | "HARD_REJECT",
          "reason": str or None,
          "indices": {...},
          "details": {...validation meta...}
        }
    """
    # Pre-validation
    validation = validate_forensic_data(manual_data)

    # Immediate HARD REJECT on data vacuum
    if not validation["valid"]:
        reason = "DATA_VACUUM_RISK"
        if validation["tata_critical"]:
            reason = "DATA_VACUUM_RISK_TATA"
        
        # Log diagnostic information
        missing_current = validation.get("missing_current", [])
        missing_previous = validation.get("missing_previous", [])
        missing_fields = validation.get("missing_fields", [])
        
        # PHASE 3: Enhanced diagnostic reporting
        diagnostic_message = f"DATA_VACUUM_RISK"
        if missing_fields:
            # Build detailed message with attempted keys
            critical_fields = []
            for field in missing_fields:
                # Get attempted keys from FINANCIAL_MAPPING if available
                from unified_data_provider import FINANCIAL_MAPPING
                attempted = FINANCIAL_MAPPING.get(field, [])
                attempted_str = ', '.join(attempted[:3])  # Show first 3 attempted keys
                if len(attempted) > 3:
                    attempted_str += f" (+{len(attempted)-3} more)"
                critical_fields.append(f"{field} (Attempted keys: {attempted_str})")
            
            diagnostic_message = f"Missing critical field(s): {', '.join(missing_fields[:3])}"
            if len(missing_fields) > 3:
                diagnostic_message += f" (+{len(missing_fields)-3} more)"
            
            print(f"[BENEISH] {ticker}: DATA_VACUUM detected. Missing fields: {', '.join(missing_fields)}")
            if missing_current:
                print(f"[BENEISH] {ticker}: Missing in current_year: {', '.join(missing_current)}")
            if missing_previous:
                print(f"[BENEISH] {ticker}: Missing in previous_year: {', '.join(missing_previous)}")
            if validation["tata_critical"]:
                print(f"[BENEISH] {ticker}: CRITICAL - TATA calculation impossible (operating_cash_flow or total_assets missing)")
        
        # Enhanced details with attempted keys
        enhanced_details = validation.copy()
        enhanced_details["diagnostic_message"] = diagnostic_message
        enhanced_details["attempted_keys"] = {}
        
        # Add attempted keys for each missing field
        try:
            from unified_data_provider import FINANCIAL_MAPPING
            for field in missing_fields:
                enhanced_details["attempted_keys"][field] = FINANCIAL_MAPPING.get(field, [])
        except ImportError:
            pass  # Fallback if import fails
        
        return {
            "m_score": None,
            "verdict": "HARD_REJECT",
            "reason": reason,
            "indices": {},
            "details": enhanced_details,
        }

    curr = manual_data.get("current_year", {}) or {}
    prev = manual_data.get("previous_year", {}) or {}

    indices: Dict[str, Optional[float]] = {}

    def hard_reject(reason: str) -> Dict[str, Any]:
        """Helper to return a HARD_REJECT payload with current indices."""
        return {
            "m_score": None,
            "verdict": "HARD_REJECT",
            "reason": reason,
            "indices": indices,
            "details": validation,
        }

    # 1. DSRI (Days Sales in Receivables Index)
    # DSRI = (Receivables_t / Sales_t) / (Receivables_{t-1} / Sales_{t-1})
    try:
        dsri_num = (
            curr["receivables"] / curr["sales_revenue"]
            if curr["sales_revenue"] != 0
            else 0.0
        )
        dsri_den = (
            prev["receivables"] / prev["sales_revenue"]
            if prev["sales_revenue"] != 0
            else 0.0
        )
        indices["DSRI"] = dsri_num / dsri_den if dsri_den != 0 else None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_DSRI")
    except (KeyError, TypeError):
        indices["DSRI"] = None

    # 2. GMI (Gross Margin Index)
    # GMI = [(Sales_{t-1} - COGS_{t-1}) / Sales_{t-1}] / [(Sales_t - COGS_t) / Sales_t]
    try:
        gmi_num = (
            (prev["sales_revenue"] - prev["cost_of_goods_sold"])
            / prev["sales_revenue"]
            if prev["sales_revenue"] != 0
            else 0.0
        )
        gmi_den = (
            (curr["sales_revenue"] - curr["cost_of_goods_sold"])
            / curr["sales_revenue"]
            if curr["sales_revenue"] != 0
            else 0.0
        )
        indices["GMI"] = gmi_num / gmi_den if gmi_den != 0 else None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_GMI")
    except (KeyError, TypeError):
        indices["GMI"] = None

    # 3. AQI (Asset Quality Index)
    # AQI = [1 - (Current Assets_t + PPE_t) / Total Assets_t] /
    #       [1 - (Current Assets_{t-1} + PPE_{t-1}) / Total Assets_{t-1}]
    try:
        aqi_num = (
            1
            - (
                curr["current_assets"] + curr["property_plant_equipment"]
            )
            / curr["total_assets"]
            if curr["total_assets"] != 0
            else 0.0
        )
        aqi_den = (
            1
            - (
                prev["current_assets"] + prev["property_plant_equipment"]
            )
            / prev["total_assets"]
            if prev["total_assets"] != 0
            else 0.0
        )
        indices["AQI"] = aqi_num / aqi_den if aqi_den != 0 else None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_AQI")
    except (KeyError, TypeError):
        indices["AQI"] = None

    # 4. SGI (Sales Growth Index)
    # SGI = Sales_t / Sales_{t-1}
    try:
        indices["SGI"] = (
            curr["sales_revenue"] / prev["sales_revenue"]
            if prev["sales_revenue"] != 0
            else None
        )
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_SGI")
    except (KeyError, TypeError):
        indices["SGI"] = None

    # 5. DEPI (Depreciation Index)
    # DEPI = [Depreciation_{t-1} / (Depreciation_{t-1} + PPE_{t-1})] /
    #        [Depreciation_t / (Depreciation_t + PPE_t)]
    try:
        depi_num_den = prev["depreciation"] + prev["property_plant_equipment"]
        depi_num = prev["depreciation"] / depi_num_den if depi_num_den != 0 else 0.0

        depi_den_den = curr["depreciation"] + curr["property_plant_equipment"]
        depi_den = curr["depreciation"] / depi_den_den if depi_den_den != 0 else 0.0

        indices["DEPI"] = depi_num / depi_den if depi_den != 0 else None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_DEPI")
    except (KeyError, TypeError):
        indices["DEPI"] = None

    # 6. SGAI (Sales, General and Administrative Expenses Index)
    # SGAI = (SG&A_t / Sales_t) / (SG&A_{t-1} / Sales_{t-1})
    try:
        sgai_num = (
            curr["sga_expense"] / curr["sales_revenue"]
            if curr["sales_revenue"] != 0
            else 0.0
        )
        sgai_den = (
            prev["sga_expense"] / prev["sales_revenue"]
            if prev["sales_revenue"] != 0
            else 0.0
        )
        indices["SGAI"] = sgai_num / sgai_den if sgai_den != 0 else None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_SGAI")
    except (KeyError, TypeError):
        indices["SGAI"] = None

    # 7. LVGI (Leverage Index)
    # LVGI = [(Current Liabilities_t + Long Term Debt_t) / Total Assets_t] /
    #        [(Current Liabilities_{t-1} + Long Term Debt_{t-1}) / Total Assets_{t-1}]
    try:
        lvgi_num = (
            (curr["current_liabilities"] + curr["long_term_debt"])
            / curr["total_assets"]
            if curr["total_assets"] != 0
            else 0.0
        )
        lvgi_den = (
            (prev["current_liabilities"] + prev["long_term_debt"])
            / prev["total_assets"]
            if prev["total_assets"] != 0
            else 0.0
        )
        indices["LVGI"] = lvgi_num / lvgi_den if lvgi_den != 0 else None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_LVGI")
    except (KeyError, TypeError):
        indices["LVGI"] = None

    # 8. TATA (Total Accruals to Total Assets)
    # TATA = (Net Income_t - Operating Cash Flow_t) / Total Assets_t
    try:
        if curr["total_assets"] != 0:
            indices["TATA"] = (
                curr["net_income"] - curr["operating_cash_flow"]
            ) / curr["total_assets"]
        else:
            indices["TATA"] = None
    except ZeroDivisionError:
        return hard_reject("DATA_VACUUM_RISK_ZERO_DIVISION_TATA")
    except (KeyError, TypeError):
        indices["TATA"] = None

    # Reject if any index is None (incomplete forensic profile)
    if any(v is None for v in indices.values()):
        return {
            "m_score": None,
            "verdict": "HARD_REJECT",
            "reason": "DATA_VACUUM_RISK_INCOMPLETE_INDICES",
            "indices": indices,
            "details": validation,
        }

    # Calculate M-Score
    # M = -4.84 + 0.92*DSRI + 0.528*GMI + 0.404*AQI + 0.892*SGI
    #     + 0.115*DEPI - 0.172*SGAI + 4.679*TATA - 0.327*LVGI
    try:
        m_score = (
            -4.84
            + 0.92 * indices["DSRI"]
            + 0.528 * indices["GMI"]
            + 0.404 * indices["AQI"]
            + 0.892 * indices["SGI"]
            + 0.115 * indices["DEPI"]
            - 0.172 * indices["SGAI"]
            + 4.679 * indices["TATA"]
            - 0.327 * indices["LVGI"]
        )
    except (KeyError, TypeError, ZeroDivisionError):
        return hard_reject("DATA_VACUUM_RISK_M_SCORE_CALC")

    verdict = "CLEAR"
    reason: Optional[str] = None
    if m_score > -1.78:
        verdict = "FRAUD_ALERT"
        reason = "BENEISH_FLAG"

    return {
        "m_score": float(m_score),
        "verdict": verdict,
        "reason": reason,
        "indices": indices,
        "details": validation,
    }


def interpret_m_score(m_score: Optional[float]) -> str:
    """
    Interpret the Beneish M-Score.
    
    Args:
        m_score: Calculated M-Score value
    
    Returns:
        Interpretation string
    """
    if m_score is None:
        return "N/A (Missing Data)"
    
    if m_score > -1.78:
        return f"{m_score:.2f} (Manipulator - Earnings manipulation risk detected)"
    else:
        return f"{m_score:.2f} (Non-Manipulator - No manipulation risk)"


if __name__ == "__main__":
    # Test with dummy data
    test_data = {
        "current_year": {
            "receivables": 1000000,
            "sales_revenue": 10000000,
            "cost_of_goods_sold": 6000000,
            "sga_expense": 2000000,
            "depreciation": 500000,
            "total_assets": 50000000,
            "current_assets": 15000000,
            "property_plant_equipment": 30000000,
            "current_liabilities": 5000000,
            "long_term_debt": 10000000,
            "net_income": 1500000,
            "operating_cash_flow": 2000000
        },
        "previous_year": {
            "receivables": 800000,
            "sales_revenue": 9000000,
            "cost_of_goods_sold": 5400000,
            "sga_expense": 1800000,
            "depreciation": 450000,
            "total_assets": 45000000,
            "current_assets": 13000000,
            "property_plant_equipment": 28000000,
            "current_liabilities": 4500000,
            "long_term_debt": 9500000,
            "net_income": 1350000,
            "operating_cash_flow": 1800000
        }
    }
    
    score, indices = calculate_m_score("TEST", "2024", test_data)
    print(f"M-Score: {score}")
    print(f"Interpretation: {interpret_m_score(score)}")
    print(f"Indices: {indices}")















