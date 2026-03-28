#!/usr/bin/env python3
"""
Unified Data Provider - Single Source of Truth for Financial Data
Replaces fragmented fetchers with a robust, elastic data layer.

Architectural Principles:
- Semantic Normalization: Elastic key matching for API resilience
- Hybrid Fetching: yahooquery for bulk data, yfinance for real-time price
- Graceful Degradation: Handles NaN/None without crashing
- Standardized Output: Clean dictionary ready for beneish_calculator
"""

import sys
import os

# --- PROMETHEUS v4 PATH SETUP ---
# Allow importing from sibling directories (config, core, data)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)  # PROMETHEUS_v4 root

try:
    from dotenv import load_dotenv
    env_path = os.path.join(parent_dir, '.env')
    load_dotenv(dotenv_path=env_path)
except ImportError:
    print("[WARN] python-dotenv not found. Continuing without .env auto-load.")

sys.path.append(os.path.join(parent_dir, 'config'))
sys.path.append(os.path.join(parent_dir, 'data'))
sys.path.append(os.path.join(parent_dir, 'core'))
# --------------------------------

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any, List
from yahooquery import Ticker
from database_manager import DatabaseManager
import sector_config
import beneish_calculator
try:
    from ib_insync import IB
    HAS_IBKR_SUPPORT = True
except ImportError:
    HAS_IBKR_SUPPORT = False

# Optional imports for Wikipedia scraping (Tier 2 fallback)
try:
    import requests
    from bs4 import BeautifulSoup
    HAS_WIKIPEDIA_SUPPORT = True
except ImportError:
    HAS_WIKIPEDIA_SUPPORT = False

# --- SEMANTIC MAPPING LAYER ---
# Maps our system's internal keys to Yahoo's API columns (with all variations)
FINANCIAL_MAPPING = {
    "receivables": [
        "NetReceivables", "AccountsReceivable", "TradeReceivables", 
        "Receivables", "OtherReceivables", "Accounts Receivable"
    ],
    "sales_revenue": [
        "TotalRevenue", "OperatingRevenue", "Revenue", "GrossSales",
        "Total Revenue", "Operating Revenue"
    ],
    "cost_of_goods_sold": [
        "CostOfRevenue", "CostOfGoodsSold", "CostOfSales",
        "Cost Of Revenue", "Cost Of Goods Sold"
    ],
    # Strict SG&A mapping (exclude generic operating expenses – handled separately)
    "sga_expense": [
        "SellingGeneralAndAdministration", "SellingGeneralAdministrative", 
        "GeneralAndAdministrativeExpense",
        "SellingGeneralAndAdmin", "SGAndA", "SGA",
        "Selling General And Administration", "Selling General & Administrative",
        "Selling General Administrative",
        "Selling, General & Administrative"
    ],
    # Separate operating expenses bucket used for imputation when SG&A is missing
    "operating_expenses": [
        "OperatingExpense", "OperatingExpenses", "TotalOperatingExpenses",
        "OperatingCosts", "Operating Costs", "Total Operating Expenses"
    ],
    "depreciation": [
        "DepreciationAndAmortization", "Depreciation", "Amortization",
        "DepreciationAmortizationDepletion",
        "Depreciation And Amortization", "Depreciation Amortization Depletion"
    ],
    "total_assets": [
        "TotalAssets", "Total Assets"
    ],
    "current_assets": [
        "CurrentAssets", "TotalCurrentAssets",
        "Current Assets", "Total Current Assets"
    ],
    "property_plant_equipment": [
        "NetPPE", "GrossPPE", "PropertyPlantAndEquipment", 
        "NetPropertyPlantAndEquipment",
        "Net PPE", "Gross PPE", "Property Plant And Equipment",
        "Property, Plant And Equipment"
    ],
    "current_liabilities": [
        "CurrentLiabilities", "TotalCurrentLiabilities",
        "Current Liabilities", "Total Current Liabilities"
    ],
    "long_term_debt": [
        "LongTermDebt", "LongTermDebtAndCapitalLeaseObligation", 
        "TotalNonCurrentLiabilitiesNetMinorityInterest",
        "Long Term Debt", "Long Term Debt And Capital Lease Obligation"
    ],
    "net_income": [
        "NetIncome", "NetIncomeCommonStockholders",
        "Net Income", "Net Income Common Stockholders"
    ],
    "operating_cash_flow": [
        "OperatingCashFlow", "CashFlowFromContinuingOperatingActivities",
        "Operating Cash Flow", "Cash Flow From Continuing Operating Activities",
        "Total Cash From Operating Activities"
    ],
    "shares_outstanding": [
        "ShareIssued", "OrdinarySharesNumber", "CommonStock",
        "Shares Outstanding"
    ],
    "retained_earnings": [
        "RetainedEarnings", "AccumulatedRetainedEarningsDeficit",
        "Retained Earnings", "Accumulated Retained Earnings Deficit",
        "RetainedEarningsAccumulatedDeficit", "Retained Earnings Accumulated Deficit"
    ],
    "ebit": [
        "EarningsBeforeInterestTaxes", "EBIT", "OperatingIncome",
        "Earnings Before Interest Taxes", "Operating Income",
        "IncomeBeforeTax", "Income Before Tax"  # Fallback if EBIT not available
    ],
    "capital_expenditure": [
        "CapitalExpenditure", "CapitalExpenditures", "CapEx", "Capex",
        "Capital Expenditure", "Capital Expenditures", "Cap Ex",
        "PurchaseOfFixedAssets", "Purchase Of Fixed Assets",
        "InvestmentsInPropertyPlantAndEquipment", "Investments In Property Plant And Equipment",
        "NetCapitalExpenditure", "Net Capital Expenditure",
        "CapitalExpenditureNet", "Capital Expenditure Net"
    ],
    "free_cash_flow": [
        "FreeCashFlow", "FreeCashFlowToFirm", "FCF",
        "Free Cash Flow", "Free Cash Flow To Firm",
        "OperatingCashFlowMinusCapitalExpenditure", "Operating Cash Flow Minus Capital Expenditure"
    ],
    "stock_based_compensation": [
        "StockBasedCompensation", "StockBasedCompensationExpense", "SBC",
        "Stock Based Compensation", "Stock Based Compensation Expense",
        "ShareBasedCompensation", "Share Based Compensation",
        "StockOptionExpense", "Stock Option Expense"
    ],
    "research_development": [
        "ResearchAndDevelopment", "ResearchAndDevelopmentExpense", "R&D", "RAndD",
        "Research And Development", "Research And Development Expense",
        "ResearchDevelopment", "Research Development"
    ],
    "goodwill_and_intangibles": [
        "GoodwillAndOtherIntangibleAssets", "Goodwill", "IntangibleAssets",
        "Goodwill And Other Intangible Assets", "Goodwill and Intangible Assets",
        "Total Goodwill And Intangible Assets", "OtherIntangibleAssets",
        "Other Intangible Assets"
    ]
}


class UnifiedDataProvider:
    """
    Unified Data Provider - Single Source of Truth for Financial Data
    
    Features:
    - Semantic normalization for elastic key matching
    - Hybrid fetching (yahooquery + yfinance)
    - Graceful handling of missing data
    - Standardized output format
    """
    
    def __init__(self):
        """Initialize the unified data provider."""
        self.db = DatabaseManager()
        self._z_score_warnings = set()  # Track warnings per ticker to avoid spam
    
    def pre_flight_gate(self, ticker: str, host: str = '127.0.0.1', port: int = 7497) -> tuple[bool, bool]:
        """
        Layer 0 Gate: Pre-flight validation before graph instantiation.
        
        Integrates IBKR connectivity check with Beneish Auditor constraints.
        Only assets that pass both checks are allowed to proceed.
        
        Args:
            ticker: Stock ticker to validate
            host: IBKR TWS/Gateway host
            port: IBKR TWS/Gateway port
            
        Returns:
            Tuple of (passed_gate, growth_anomaly_flag)
        """
        print(f"[LAYER 0] Executing Pre-flight Gate for {ticker}...")
        growth_anomaly_flag = False
        
        # 1. IBKR Connectivity Check
        if HAS_IBKR_SUPPORT:
            ib = IB()
            try:
                print(f"[ACTION] Validating IBKR Connectivity ({host}:{port})...")
                ib.connect(host, port, clientId=999) # Use transient ID
                print("[SUCCESS] IBKR Layer 0 Link Active.")
            except Exception as e:
                print(f"[WARNING] IBKR Offline: {e}. Defaulting to Paper Simulator Mode.")
            finally:
                if ib.isConnected():
                    ib.disconnect()
        else:
            print("[WARNING] ib-insync not installed. IBKR Layer 0 Check skipped.")

        # 2. Beneish Auditor Constraint Check
        try:
            print(f"[ACTION] Running Layer 0 Beneish Constraint for {ticker}...")
            financials = self.get_financials(ticker)
            if not financials or financials.get('price') is None:
                print(f"[REJECT] Layer 0: Data Vacuum for {ticker}. Aborting.")
                return False, False
            
            # Step 2 & 3: Sector Retrieval and Dynamic Threshold Logic
            sector = financials.get('sector') or self._get_sector(ticker)
            m_score_limit = -1.78
            if sector in ['Technology', 'Healthcare']:
                m_score_limit = -0.85
                print(f"[LAYER 0] Tech/Healthcare sector detected. Adjusting M-Score threshold to {m_score_limit}.")
                
            beneish_inputs = financials.get('beneish_m_score')
            result = beneish_calculator.calculate_m_score(ticker, "current", beneish_inputs)
            
            m_score = result.get('m_score')
            verdict = result.get('verdict')
            
            if verdict == 'HARD_REJECT':
                print(f"[REJECT] Layer 0: Forensic Information Asymmetry (HARD_REJECT) for {ticker}.")
                return False, False
                
            if m_score is not None and m_score > m_score_limit:
                # Step 4: The Growth Bypass Mechanism
                print(f"[LAYER 0] M-Score {m_score:.2f} breaches threshold {m_score_limit}. Checking Growth Bypass...")
                
                revenue_growth = financials.get('revenue_growth')
                op_margin = financials.get('operating_margin')
                
                # Default to strict if data missing
                if revenue_growth is not None and op_margin is not None:
                    if revenue_growth > 0.40 and op_margin > 0.0:
                        print(f"[BYPASS] High Growth Detected ({revenue_growth*100:.1f}% Growth, {op_margin*100:.1f}% Margin). Allowing {ticker}.")
                        growth_anomaly_flag = True
                        return True, True
                    else:
                        print(f"[REJECT] Layer 0: Beneish Manipulation Alert for {ticker}. Growth/Margin failed bypass.")
                        return False, False
                else:
                    print(f"[REJECT] Layer 0: Beneish Manipulation Alert for {ticker}. Bypass data missing.")
                    return False, False
            
            print(f"[SUCCESS] {ticker} passed Layer 0 Pre-flight Gate.")
            return True, False
            
        except Exception as e:
            print(f"[ERROR] Layer 0 Gate Execution Failure: {e}")
            return False, False
    
    @staticmethod
    def _normalize_key(key_str: str) -> str:
        """
        Normalize a key string for elastic matching.
        
        Converts to lowercase, removes all whitespace, and removes special characters.
        Example: "Selling, General & Admin" -> "sellinggeneraladmin"
        
        Args:
            key_str: Input key string (e.g., "Total Revenue", "SellingGeneralAndAdministration")
        
        Returns:
            Normalized string for comparison
        """
        if not key_str:
            return ""
        # Convert to lowercase
        normalized = str(key_str).lower()
        # Remove all whitespace
        normalized = normalized.replace(' ', '').replace('\t', '').replace('\n', '')
        # Remove special characters: &, -, _, (, ), etc.
        special_chars = ['&', '-', '_', '(', ')', ',', '.', '/']
        for char in special_chars:
            normalized = normalized.replace(char, '')
        return normalized
    
    def _get_real_time_price(self, ticker: str) -> Optional[float]:
        """
        Fetch real-time price using yfinance (primary source for price).
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Current price or None if fetch fails
        """
        try:
            import yfinance as yf
            yf_ticker = yf.Ticker(ticker)
            
            # Try fast_info first (most real-time)
            try:
                fast_info = yf_ticker.fast_info
                price = fast_info.get('lastPrice')
                if price:
                    return float(price)
            except:
                pass
            
            # Fallback to info if fast_info fails
            try:
                info = yf_ticker.info
                price = info.get('currentPrice') or info.get('regularMarketPrice')
                if price:
                    return float(price)
            except:
                pass
        except Exception as e:
            print(f"    [WARN] YFinance price fetch failed for {ticker}: {e}")
        
        return None

    # ------------------------------------------------------------------
    # Forensic Waterfall (Stage 2: yfinance enrichment)
    # ------------------------------------------------------------------

    def _enrich_beneish_with_yfinance(
        self, ticker: str, beneish_data: Dict[str, Dict[str, Optional[float]]]
    ) -> bool:
        """
        Enrich Beneish forensic inputs using yfinance statements as a
        secondary waterfall stage when yahooquery data is incomplete.

        This function mutates `beneish_data` in-place and returns True
        if at least one missing field was successfully filled.
        """
        try:
            import yfinance as yf
            # YFinance Ticker Formatting Fix
            if ticker in ['BRK.B', 'BF.B']:
                yf_ticker_name = ticker.replace('.', '-')
            else:
                yf_ticker_name = ticker # Preserve .AT, .L, .DE, etc.
            
            yf_ticker = yf.Ticker(yf_ticker_name)
            income = yf_ticker.financials
            balance = yf_ticker.balance_sheet
            cashflow = yf_ticker.cashflow
        except Exception as e:
            print(f"    [WARN] yfinance forensic enrichment failed for {ticker}: {e}")
            return False

        import pandas as pd  # Local import to avoid circular issues in some environments

        if (income is None or income.empty) and (balance is None or balance.empty) and (cashflow is None or cashflow.empty):
            return False

        # Mapping from our internal Beneish keys to yfinance row labels
        income_map = {
            "sales_revenue": ["Total Revenue", "Revenue", "Operating Revenue"],
            "cost_of_goods_sold": ["Cost Of Revenue", "Cost of Goods Sold", "Cost of Revenue"],
            "sga_expense": [
                "Selling General And Administrative", "Selling, General & Administrative",
                "Selling General Administrative", "SellingGeneralAndAdministrative",
            ],
            "depreciation": [
                "Depreciation & Amortization", "Depreciation", "Amortization",
                "Depreciation And Amortization",
            ],
            "net_income": ["Net Income", "Net Income Common Stockholders"],
        }

        balance_map = {
            "receivables": ["Net Receivables", "Accounts Receivable", "Receivables"],
            "total_assets": ["Total Assets"],
            "current_assets": ["Total Current Assets", "Current Assets"],
            "property_plant_equipment": ["Property, Plant And Equipment", "Property Plant And Equipment"],
            "current_liabilities": ["Total Current Liabilities", "Current Liabilities"],
            "long_term_debt": ["Long Term Debt"],
        }

        cashflow_map = {
            "operating_cash_flow": ["Total Cash From Operating Activities", "Operating Cash Flow"],
        }

        def _get_from_df(df: Optional[pd.DataFrame], row_names: List[str], col_idx: int) -> Optional[float]:
            if df is None or df.empty:
                return None
            for row_name in row_names:
                if row_name in df.index:
                    series = df.loc[row_name]
                    # Defensive: ensure we have enough columns
                    try:
                        if len(series) > col_idx:
                            val = series.iloc[col_idx]
                            if pd.notnull(val):
                                return float(val)
                    except Exception:
                        continue
            return None

        filled_any = False

        for year_label, year_dict in beneish_data.items():
            if not isinstance(year_dict, dict):
                continue

            # Column index: 0 = most recent, 1 = previous year
            col_idx = 0 if year_label == "current_year" else 1

            # Income-statement based fields
            for field, rows in income_map.items():
                if year_dict.get(field) is None:
                    val = _get_from_df(income, rows, col_idx)
                    if val is not None:
                        year_dict[field] = val
                        filled_any = True

            # Balance-sheet based fields
            for field, rows in balance_map.items():
                if year_dict.get(field) is None:
                    val = _get_from_df(balance, rows, col_idx)
                    if val is not None:
                        year_dict[field] = val
                        filled_any = True

            # Cashflow-based fields
            for field, rows in cashflow_map.items():
                if year_dict.get(field) is None:
                    val = _get_from_df(cashflow, rows, col_idx)
                    if val is not None:
                        year_dict[field] = val
                        filled_any = True

            # SG&A imputation rule (tech stocks often report only operating expenses)
            if year_dict.get("sga_expense") is None and year_dict.get("operating_expenses") is not None:
                year_dict["sga_expense"] = 0.0
                filled_any = True

        return filled_any
    
    def _extract_value_elastic(self, row: pd.Series, field_key: str, synonyms: List[str]) -> Optional[float]:
        """
        Extract value from a DataFrame row using elastic key matching.
        
        Uses normalized keys to match against available columns, handling
        variations in naming conventions (spaces, special chars, case).
        
        Args:
            row: Pandas Series (row from financial statement DataFrame)
            field_key: Internal field key (e.g., "sga_expense")
            synonyms: List of possible API column names
        
        Returns:
            Extracted value as float, or None if not found
        """
        if row.empty:
            return None
        
        # Get available column names
        available_cols = list(row.index) if hasattr(row, 'index') else list(row.keys())
        
        # Pre-normalize all available columns for fast lookup
        normalized_cols_map = {}
        for col in available_cols:
            normalized_key = self._normalize_key(col)
            if normalized_key not in normalized_cols_map:
                normalized_cols_map[normalized_key] = []
            normalized_cols_map[normalized_key].append(col)
        
        # Try exact match first (fast path)
        for syn in synonyms:
            if syn in available_cols:
                val = row[syn] if hasattr(row, '__getitem__') else row.get(syn)
                if pd.notnull(val):
                    try:
                        return float(val)
                    except (ValueError, TypeError):
                        continue
        
        # Elastic matching using normalized keys
        normalized_synonyms = [self._normalize_key(syn) for syn in synonyms]
        for norm_syn in normalized_synonyms:
            if norm_syn in normalized_cols_map:
                matching_cols = normalized_cols_map[norm_syn]
                for col in matching_cols:
                    val = row[col] if hasattr(row, '__getitem__') else row.get(col)
                    if pd.notnull(val):
                        try:
                            return float(val)
                        except (ValueError, TypeError):
                            continue
        
        return None
    
    def _build_year_data(self, row: pd.Series, ticker: str, year_label: str = "current") -> Dict[str, Optional[float]]:
        """
        Build a standardized year data dictionary from a DataFrame row.
        
        Uses elastic key matching to extract all required fields from the row,
        handling variations in column naming.
        
        Args:
            row: Pandas Series (row from financial statement DataFrame)
            ticker: Stock ticker symbol (for logging)
            year_label: Label for the year (for logging)
        
        Returns:
            Dictionary with standardized keys and values (None for missing fields)
        """
        if row.empty:
            return {key: None for key in FINANCIAL_MAPPING.keys()}
        
        data = {}
        missing_fields = []
        found_fields = []
        
        for field_key, synonyms in FINANCIAL_MAPPING.items():
            val = self._extract_value_elastic(row, field_key, synonyms)
            
            if val is None:
                missing_fields.append(field_key)
                data[field_key] = None
            else:
                found_fields.append(field_key)
                data[field_key] = val

        # --- Forensic Imputation Logic --------------------------------------
        # If SG&A is missing but we have operating expenses, default SG&A to 0.0
        # instead of leaving it as None. This prevents a full DATA_VACUUM failure
        # while still being conservative for Beneish SGAI.
        if data.get("sga_expense") is None and data.get("operating_expenses") is not None:
            data["sga_expense"] = 0.0
            # Adjust diagnostic bookkeeping
            if "sga_expense" in missing_fields:
                missing_fields.remove("sga_expense")
            if "sga_expense" not in found_fields:
                found_fields.append("sga_expense")
        
        # Diagnostic logging
        if missing_fields:
            print(f"    [DIAGNOSTIC] {year_label}_year missing fields for {ticker}: {', '.join(missing_fields)}")
        if found_fields:
            print(f"    [DIAGNOSTIC] {year_label}_year found {len(found_fields)}/{len(FINANCIAL_MAPPING)} fields")
        
        return data
    
    def get_financials(self, ticker: str) -> Dict[str, Any]:
        """
        Fetches financials with a Waterfall approach:
        1. YahooQuery (Fast, Async) - Targets assetProfile/fundProfile
        2. YFinance (Slow, Scraping) - Fallback if Sector/Industry missing
        
        Returns a clean dictionary with standardized keys ready for beneish_calculator.
        """
        print(f"[UnifiedDataProvider] Fetching {ticker}...")
        financial_data: Dict[str, Any] = {}
        source = "yahooquery"
        used_yf_metadata = False
        used_yf_financials = False
        
        # --- PHASE 1: YahooQuery ---
        try:
            t = Ticker(ticker)
            # Fetch essential modules
            modules = t.get_modules("assetProfile fundProfile quoteType financialData defaultKeyStatistics")
            
            # Extract basic data
            if isinstance(modules, dict) and ticker in modules:
                data = modules[ticker]
                if isinstance(data, dict):
                    # 1. Quote Type
                    q_type = 'EQUITY'
                    if 'quoteType' in data and isinstance(data['quoteType'], dict) and 'quoteType' in data['quoteType']:
                        q_type = data['quoteType']['quoteType']
                    financial_data['quoteType'] = q_type
                    financial_data['quote_type'] = q_type  # Also set lowercase version

                    # 2. Sector/Industry (from assetProfile)
                    if 'assetProfile' in data and isinstance(data['assetProfile'], dict):
                        financial_data['sector'] = data['assetProfile'].get('sector')
                        financial_data['industry'] = data['assetProfile'].get('industry')
                    
                    # 3. ETF Handling (from fundProfile)
                    if q_type in ['ETF', 'MUTUALFUND']:
                        financial_data['sector'] = 'ETF'  # Override
                        if 'fundProfile' in data and isinstance(data['fundProfile'], dict):
                            financial_data['industry'] = data['fundProfile'].get('categoryName') or data['fundProfile'].get('category')
                    
                    # 4. Market metrics from defaultKeyStatistics
                    if 'defaultKeyStatistics' in data and isinstance(data['defaultKeyStatistics'], dict):
                        stats = data['defaultKeyStatistics']
                        financial_data['market_cap'] = self._get_clean_val(stats, 'marketCap')
                        financial_data['pe'] = self._get_clean_val(stats, 'trailingPE')
                        financial_data['beta'] = self._get_clean_val(stats, 'beta')
                        financial_data['shares_outstanding'] = self._get_clean_val(stats, 'sharesOutstanding')

                    # 4b. Growth and Margin metrics from financialData
                    if 'financialData' in data and isinstance(data['financialData'], dict):
                        fin_data = data['financialData']
                        financial_data['revenue_growth'] = self._get_clean_val(fin_data, 'revenueGrowth')
                        financial_data['operating_margin'] = self._get_clean_val(fin_data, 'operatingMargins')
                    
                    # 5. Get summary_detail for additional metrics
                    summary = t.summary_detail.get(ticker, {})
                    if isinstance(summary, dict):
                        if not financial_data.get('market_cap'):
                            financial_data['market_cap'] = self._get_clean_val(summary, 'marketCap')
                        if not financial_data.get('pe'):
                            financial_data['pe'] = self._get_clean_val(summary, 'trailingPE')
                        if not financial_data.get('beta'):
                            financial_data['beta'] = self._get_clean_val(summary, 'beta')
        except Exception as e:
            print(f"    [WARN] YahooQuery failed for {ticker}: {e}")

        # --- PHASE 2: YFinance Fallback (metadata) ---
        # Trigger if Sector is missing OR it's 'Unknown'
        if not financial_data.get('sector') or financial_data.get('sector') == 'Unknown':
            try:
                print(f"    [INFO] Triggering YFinance Fallback for {ticker} metadata...")
                import yfinance as yf
                info = yf.Ticker(ticker).info
                
                if isinstance(info, dict):
                    financial_data['sector'] = info.get('sector', 'Unknown')
                    financial_data['industry'] = info.get('industry', 'Unknown')
                    financial_data['quoteType'] = info.get('quoteType', 'EQUITY')
                    financial_data['quote_type'] = financial_data['quoteType']
                    
                    # ETF Check in YFinance
                    if financial_data['quoteType'] == 'ETF':
                        financial_data['sector'] = 'ETF'
                        if not financial_data.get('industry') or financial_data['industry'] == 'Unknown':
                            financial_data['industry'] = info.get('category', 'Unknown')
                    used_yf_metadata = True
                        
            except Exception as e:
                print(f"    [WARN] YFinance Fallback failed for {ticker}: {e}")
                financial_data['sector'] = 'Unknown'
        
        # Set defaults
        if not financial_data.get('sector'):
            financial_data['sector'] = 'Unknown'
        if not financial_data.get('industry'):
            financial_data['industry'] = 'Unknown'
        if not financial_data.get('quoteType'):
            financial_data['quoteType'] = 'EQUITY'
            financial_data['quote_type'] = 'EQUITY'
        
        # --- PHASE 3: Price Fetching ---
        price = self._get_real_time_price(ticker)
        if price:
            print(f"    [PRICE] Using YFinance real-time price: ${price:.2f}")
        else:
            # Fallback to YahooQuery
            try:
                summary = t.summary_detail.get(ticker, {})
                if isinstance(summary, dict):
                    price = self._get_clean_val(summary, 'regularMarketPrice') or self._get_clean_val(summary, 'previousClose')
            except:
                pass
        
        if not price:
                print(f"    [ERROR] No price found for {ticker}")
                return self._build_empty_result(ticker, None)
            
        financial_data['price'] = price
        financial_data['ticker'] = ticker
        
        # --- PHASE 4: Raw Financials Injection (Financial Statements) ---
        try:
            t = Ticker(ticker)
            fin_df = t.all_financial_data(frequency='a')
            
            beneish_data = {}
            piotroski_data = {}
            
            if not isinstance(fin_df, str) and not fin_df.empty:
                # Reset index to handle MultiIndex
                fin_df = fin_df.reset_index()
                
                # Filter for this specific ticker
                fin_df = fin_df[fin_df['symbol'] == ticker].copy()
                
                # Sort by date descending (latest first)
                if 'asOfDate' in fin_df.columns:
                    fin_df = fin_df.sort_values(by='asOfDate', ascending=False)
                
                # Check for at least 2 years of data
                if len(fin_df) < 2:
                    print(f"    [WARN] Insufficient financial history for {ticker}: {len(fin_df)} year(s) found (need 2+ for M-Score)")
                
                if not fin_df.empty:
                    # Extract current year (row 0) and previous year (row 1)
                    current_row = fin_df.iloc[0]
                    prev_row = fin_df.iloc[1] if len(fin_df) > 1 else pd.Series()
                    
                    # Build standardized data dictionaries (Stage 1: yahooquery)
                    print(f"    [INFO] Building forensic data for {ticker}...")
                    beneish_data["current_year"] = self._build_year_data(current_row, ticker, "current")
                    beneish_data["previous_year"] = self._build_year_data(prev_row, ticker, "previous")
                    
                    # Check if previous year is empty
                    if prev_row.empty or len(beneish_data["previous_year"]) == 0:
                        print(f"    [ERROR] Previous year data is missing for {ticker}. M-Score cannot be calculated.")
                    
                    # Piotroski uses same data structure
                    piotroski_data["current_year"] = beneish_data["current_year"]
                    piotroski_data["previous_year"] = beneish_data["previous_year"]
                    
                    # Fallback for shares outstanding if missing
                    if not financial_data.get('shares_outstanding'):
                        financial_data['shares_outstanding'] = beneish_data["current_year"].get("shares_outstanding", 0.0)
                    
                    # PHASE 3: Manual FCF Fallback Calculation
                    # If free_cash_flow is missing, calculate as: OCF - CapEx (accounting for CapEx sign)
                    current_year_data = beneish_data["current_year"]
                    if not current_year_data.get("free_cash_flow"):
                        ocf = current_year_data.get("operating_cash_flow")
                        capex = current_year_data.get("capital_expenditure")
                        
                        if ocf is not None and capex is not None:
                            # CapEx is typically negative in cash flow statements, so we subtract it
                            # FCF = OCF - |CapEx| (if CapEx is negative) or OCF - CapEx (if CapEx is positive)
                            if capex < 0:
                                # CapEx is negative (cash outflow), so subtract absolute value
                                calculated_fcf = ocf - abs(capex)
                            else:
                                # CapEx is positive (unusual), subtract as-is
                                calculated_fcf = ocf - capex
                            
                            current_year_data["free_cash_flow"] = calculated_fcf
                            print(f"    [FCF] Calculated FCF for {ticker}: OCF={ocf:.0f}, CapEx={capex:.0f}, FCF={calculated_fcf:.0f}")
                        elif ocf is not None:
                            # Only OCF available, use as proxy for FCF (conservative)
                            current_year_data["free_cash_flow"] = ocf
                            print(f"    [FCF] Using OCF as FCF proxy for {ticker}: {ocf:.0f}")
            
            # Stage 2: Forensic Waterfall enrichment via yfinance
            if beneish_data:
                enriched = self._enrich_beneish_with_yfinance(ticker, beneish_data)
                if enriched:
                    used_yf_financials = True

            financial_data['beneish_m_score'] = beneish_data
            financial_data['piotroski_f_score'] = piotroski_data
        except Exception as e:
            print(f"    [WARN] Financial statements fetch failed for {ticker}: {e}")
            financial_data['beneish_m_score'] = {"current_year": {}, "previous_year": {}}
            financial_data['piotroski_f_score'] = {"current_year": {}, "previous_year": {}}
        
        # --- PHASE 5: Calculate EV/EBITDA, Z-Scores and Quality Flags ---
        try:
            market_cap = financial_data.get('market_cap')
            if market_cap and financial_data.get('beneish_m_score', {}).get("current_year"):
                # EV = Market Cap + Debt - Cash
                current_year = financial_data['beneish_m_score']["current_year"]
                debt = current_year.get("long_term_debt", 0.0) or 0.0
                cash_estimate = current_year.get("current_assets", 0.0) or 0.0
                ev = market_cap + debt - cash_estimate
                
                # EBITDA approximation
                net_income = current_year.get("net_income", 0.0) or 0.0
                depreciation = current_year.get("depreciation", 0.0) or 0.0
                ebitda_estimate = net_income + depreciation
                
                if ebitda_estimate > 0:
                    financial_data['ev_ebitda'] = ev / ebitda_estimate
            
            # Store sector metrics and calculate Z-Scores
            sector = financial_data.get('sector')
            pe = financial_data.get('pe')
            ev_ebitda = financial_data.get('ev_ebitda')
            
            if sector and pe is not None:
                from datetime import datetime
                report_date = datetime.now().strftime('%Y-%m-%d')
                self.db.store_sector_metric(ticker, sector, 'pe', pe, report_date)
            
            if sector and ev_ebitda is not None:
                from datetime import datetime
                report_date = datetime.now().strftime('%Y-%m-%d')
                self.db.store_sector_metric(ticker, sector, 'ev_ebitda', ev_ebitda, report_date)
            
            # Calculate Z-Scores for PE and EV/EBITDA
            financial_data['pe_z_score'] = self.calculate_sector_z_score(ticker, 'pe', pe)
            financial_data['ev_ebitda_z_score'] = self.calculate_sector_z_score(ticker, 'ev_ebitda', ev_ebitda)
            
            # Log Z-Scores if calculated
            if financial_data.get('pe_z_score') is not None:
                print(f"    [Z-SCORE] PE Z-Score: {financial_data['pe_z_score']:.2f} (sector: {sector})")
            if financial_data.get('ev_ebitda_z_score') is not None:
                print(f"    [Z-SCORE] EV/EBITDA Z-Score: {financial_data['ev_ebitda_z_score']:.2f} (sector: {sector})")
            
            # --- Calculate Altman Z-Score ---
            altman_z_score = None
            quote_type = financial_data.get('quote_type') or financial_data.get('quoteType', 'EQUITY')
            
            # Check if ETF - set safe value
            if quote_type.upper() in ['ETF', 'MUTUALFUND', 'MUTUAL_FUND'] or sector == 'ETF':
                altman_z_score = 5.0  # Safe value for ETFs (Z-Score not applicable)
                print(f"    [ALTMAN] ETF detected for {ticker}, setting Z-Score to 5.0 (safe value)")
            else:
                # Extract values from current_year data
                current_year = financial_data.get('beneish_m_score', {}).get("current_year", {})
                
                if current_year:
                    # Helper function to safely get float values
                    def _get_value(key: str, default: float = 0.0) -> float:
                        val = current_year.get(key)
                        if val is None:
                            return default
                        try:
                            return float(val)
                        except (ValueError, TypeError):
                            return default
                    
                    # Extract required values
                    total_assets = _get_value("total_assets", 0.0)
                    current_assets = _get_value("current_assets", 0.0)
                    current_liabilities = _get_value("current_liabilities", 0.0)
                    retained_earnings = _get_value("retained_earnings", 0.0)
                    ebit = _get_value("ebit", 0.0)
                    long_term_debt = _get_value("long_term_debt", 0.0)
                    sales_revenue = _get_value("sales_revenue", 0.0)
                    
                    # Calculate Total Liabilities
                    total_liabilities = current_liabilities + long_term_debt
                    
                    # Get Market Value of Equity
                    market_value_equity = financial_data.get('market_cap')
                    if not market_value_equity:
                        # Calculate from price * shares_outstanding
                        price = financial_data.get('price', 0.0)
                        shares_out = financial_data.get('shares_outstanding', 0.0)
                        if price and shares_out:
                            market_value_equity = price * shares_out
                    
                    # Edge case handling: Zero assets or liabilities
                    if total_assets == 0 or total_liabilities == 0:
                        altman_z_score = None
                        print(f"    [ALTMAN] Cannot calculate Z-Score for {ticker}: Total Assets={total_assets}, Total Liabilities={total_liabilities}")
                    else:
                        # Calculate Altman Z-Score components
                        X1 = (current_assets - current_liabilities) / total_assets  # Working Capital / Total Assets
                        X2 = retained_earnings / total_assets  # Retained Earnings / Total Assets
                        X3 = ebit / total_assets  # EBIT / Total Assets
                        X4 = market_value_equity / total_liabilities if market_value_equity else 0.0  # Market Value of Equity / Total Liabilities
                        X5 = sales_revenue / total_assets  # Sales / Total Assets
                        
                        # Altman Z-Score formula (Manufacturing formula)
                        Z = 1.2 * X1 + 1.4 * X2 + 3.3 * X3 + 0.6 * X4 + 1.0 * X5
                        altman_z_score = float(Z)
                        
                        print(f"    [ALTMAN] Z-Score for {ticker}: {altman_z_score:.2f} (X1={X1:.3f}, X2={X2:.3f}, X3={X3:.3f}, X4={X4:.3f}, X5={X5:.3f})")
                else:
                    print(f"    [ALTMAN] Cannot calculate Z-Score for {ticker}: No current year financial data available")
            
            financial_data['altman_z_score'] = altman_z_score
            
        except Exception as e:
            print(f"    [WARN] EV/EBITDA or Z-Score calculation failed for {ticker}: {e}")
            financial_data['altman_z_score'] = None
        
        # -------------------- DATA QUALITY FLAGS ------------------------
        # Compute a simple quality score for Beneish forensic inputs.
        # Score starts at 1.0 and decays as required fields are missing.
        quality_score = 1.0
        beneish = financial_data.get("beneish_m_score", {})
        curr_year = beneish.get("current_year", {}) or {}
        prev_year = beneish.get("previous_year", {}) or {}

        critical_fields = ["sales_revenue", "net_income", "total_assets"]
        secondary_fields = [
            "receivables",
            "cost_of_goods_sold",
            "sga_expense",
            "depreciation",
            "current_assets",
            "property_plant_equipment",
            "current_liabilities",
            "long_term_debt",
            "operating_cash_flow",
        ]

        # Penalize for missing critical fields
        for field in critical_fields:
            if curr_year.get(field) is None or prev_year.get(field) is None:
                quality_score -= 0.2

        # Penalize for missing secondary fields
        for field in secondary_fields:
            if curr_year.get(field) is None or prev_year.get(field) is None:
                quality_score -= 0.05

        # Clamp between 0.0 and 1.0
        quality_score = max(0.0, min(1.0, quality_score))

        # Determine effective source string
        if used_yf_financials and used_yf_metadata:
            source = "yahooquery+yfinance"
        elif used_yf_financials:
            source = "yahooquery+yfinance_fin"
        elif used_yf_metadata:
            source = "yahooquery+yfinance_meta"
        else:
            source = "yahooquery"

        # Add metadata
        financial_data['_quality_score'] = quality_score
        financial_data['_source'] = source
        financial_data['metadata'] = {"source": "unified_data_provider", "quality_score": quality_score}
        
        return financial_data
    
    def _build_empty_result(self, ticker: str, price: Optional[float]) -> Dict[str, Any]:
        """Build an empty result structure for error cases."""
        return {
            "ticker": ticker,
            "price": price,
            "market_cap": None,
            "pe": None,
            "pe_z_score": None,
            "ev_ebitda": None,
            "ev_ebitda_z_score": None,
            "altman_z_score": None,
            "beta": None,
            "sector": "Unknown",
            "industry": "Unknown",
            "quote_type": "EQUITY",
            "shares_outstanding": None,
            "beneish_m_score": {
                "current_year": {},
                "previous_year": {}
            },
            "piotroski_f_score": {
                "current_year": {},
                "previous_year": {}
            },
            "metadata": {"source": "unified_data_provider", "error": True}
        }
    
    def _get_clean_val(self, data_dict: Dict, key: str) -> Optional[float]:
        """Helper to safely extract float values from dictionaries."""
        if not isinstance(data_dict, dict):
            return None
        val = data_dict.get(key)
        if val is None:
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None
    
    def _get_sector(self, ticker: str) -> str:
        """
        Get sector for a ticker with robust fallback mechanism.
        
        Fallback order:
        1. Try from database (portfolio or fundamentals)
        2. Try yahooquery (assetProfile)
        3. Try yfinance (info.get('sector'))
        4. Try sector_config.SECTOR_PARAMS (if ticker is a key)
        5. Default to 'Unknown'
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Sector name (str), never None
        """
        sector = None
        
        # Step 1: Try from database (portfolio or fundamentals)
        try:
            portfolio = self.db.get_portfolio()
            for pos in portfolio:
                if pos.get('ticker') == ticker:
                    sector = pos.get('sector')
                    if sector and sector != 'Unknown':
                        return sector
                    break
            
            # Try from fundamentals
            if not sector or sector == 'Unknown':
                fundamentals = self.db.get_fundamentals(ticker)
                if fundamentals:
                    sector = fundamentals.get('sector')
                    if sector and sector != 'Unknown':
                        return sector
        except Exception as e:
            pass  # Continue to next fallback
        
        # Step 2: Try yahooquery
        if not sector or sector == 'Unknown':
            try:
                t = Ticker(ticker)
                modules = t.get_modules("assetProfile quoteType")
                if isinstance(modules, dict) and ticker in modules:
                    data = modules[ticker]
                    if isinstance(data, dict):
                        # Check quoteType first (ETF handling)
                        q_type = 'EQUITY'
                        if 'quoteType' in data and isinstance(data['quoteType'], dict):
                            q_type = data['quoteType'].get('quoteType', 'EQUITY')
                        
                        if q_type in ['ETF', 'MUTUALFUND']:
                            return 'ETF'
                        
                        # Get from assetProfile
                        if 'assetProfile' in data and isinstance(data['assetProfile'], dict):
                            sector = data['assetProfile'].get('sector')
                            if sector and sector != 'Unknown':
                                return sector
            except Exception as e:
                pass  # Continue to next fallback
        
        # Step 3: Try yfinance
        if not sector or sector == 'Unknown':
            try:
                import yfinance as yf
                info = yf.Ticker(ticker).info
                if isinstance(info, dict):
                    sector = info.get('sector')
                    if sector and sector != 'Unknown':
                        return sector
            except Exception as e:
                pass  # Continue to next fallback
        
        # Step 4: Try Wikipedia scraping (Tier 2)
        if not sector or sector == 'Unknown':
            sector = self._get_sector_from_wikipedia(ticker)
            if sector and sector != 'Unknown':
                return sector
        
        # Step 5: Try sector_config hardcoded map (Tier 3)
        if not sector or sector == 'Unknown':
            try:
                # Check if ticker exists in PROMETHEUS_DCF_PARAMS first
                if ticker in sector_config.PROMETHEUS_DCF_PARAMS:
                    sector = sector_config.PROMETHEUS_DCF_PARAMS[ticker].get('sector')
                    if sector and sector != 'Unknown':
                        return self._normalize_sector_name(sector)
                
                # Try hardcoded ticker-to-sector map (common large caps)
                hardcoded_map = self._get_hardcoded_sector_map()
                if ticker in hardcoded_map:
                    sector = hardcoded_map[ticker]
                    if sector and sector != 'Unknown':
                        return self._normalize_sector_name(sector)
            except Exception as e:
                pass  # Continue to default
        
        # Step 6: Default to 'Unknown'
        return self._normalize_sector_name(sector) if sector else 'Unknown'
    
    def _normalize_sector_name(self, sector: str) -> str:
        """
        Normalize sector name to match internal config.
        Maps 'Information Technology' -> 'Technology', etc.
        """
        if not sector:
            return 'Unknown'
        
        sector_lower = sector.lower().strip()
        
        # Map common variations to our internal names
        sector_mapping = {
            'information technology': 'Technology',
            'it': 'Technology',
            'tech': 'Technology',
            'technology': 'Technology',
            'financial services': 'Financial Services',
            'financials': 'Financial Services',
            'health care': 'Healthcare',
            'healthcare': 'Healthcare',
            'consumer staples': 'Consumer Defensive',
            'consumer defensive': 'Consumer Defensive',
            'consumer discretionary': 'Consumer Cyclical',
            'consumer cyclical': 'Consumer Cyclical',
            'communication services': 'Communication Services',
            'real estate': 'Real Estate',
            'reit': 'Real Estate',
            'utilities': 'Utilities',
            'energy': 'Energy',
            'materials': 'Basic Materials',
            'basic materials': 'Basic Materials',
            'industrials': 'Industrials',
        }
        
        # Check exact match
        if sector_lower in sector_mapping:
            return sector_mapping[sector_lower]
        
        # Check if contains key
        for key, value in sector_mapping.items():
            if key in sector_lower:
                return value
        
        # Return original if no mapping found
        return sector
    
    def _get_sector_from_wikipedia(self, ticker: str) -> Optional[str]:
        """
        Scrape Wikipedia for S&P 500 or NASDAQ-100 constituents to get GICS Sector.
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Sector name or None if not found
        """
        if not HAS_WIKIPEDIA_SUPPORT:
            return None  # Skip if dependencies not available
        
        try:
            # Try S&P 500 first
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                table = soup.find('table', {'id': 'constituents'})
                if table:
                    rows = table.find_all('tr')[1:]  # Skip header
                    for row in rows:
                        cols = row.find_all('td')
                        if len(cols) >= 4:
                            symbol = cols[0].get_text(strip=True)
                            if symbol == ticker:
                                # GICS Sector is typically in column 3 (index 3)
                                sector = cols[3].get_text(strip=True)
                                if sector:
                                    return sector
            
            # Try NASDAQ-100 if S&P 500 didn't work
            url = "https://en.wikipedia.org/wiki/NASDAQ-100"
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                # Look for tables with ticker symbols
                tables = soup.find_all('table', class_='wikitable')
                for table in tables:
                    rows = table.find_all('tr')[1:]  # Skip header
                    for row in rows:
                        cols = row.find_all('td')
                        if len(cols) >= 2:
                            symbol = cols[0].get_text(strip=True)
                            if symbol == ticker:
                                # Try to find sector in the row
                                for col in cols:
                                    text = col.get_text(strip=True)
                                    # Common sector names
                                    if any(s in text.lower() for s in ['technology', 'healthcare', 'financial', 'energy', 'consumer', 'industrial', 'materials', 'utilities', 'real estate', 'communication']):
                                        return text
        except Exception as e:
            # Silently fail - Wikipedia scraping is optional
            pass
        
        return None
    
    def _get_hardcoded_sector_map(self) -> Dict[str, str]:
        """
        Hardcoded ticker-to-sector map for common large caps.
        This serves as the final safety net.
        """
        return {
            # Technology
            'NVDA': 'Technology',
            'AAPL': 'Technology',
            'MSFT': 'Technology',
            'GOOGL': 'Technology',
            'GOOG': 'Technology',
            'META': 'Technology',
            'AMD': 'Technology',
            'INTC': 'Technology',
            'TSM': 'Technology',
            'AVGO': 'Technology',
            'CRM': 'Technology',
            'ORCL': 'Technology',
            'ADBE': 'Technology',
            'NFLX': 'Communication Services',
            'AMZN': 'Consumer Cyclical',
            'TSLA': 'Consumer Cyclical',
            # Energy
            'APA': 'Energy',
            'EOG': 'Energy',
            'XOM': 'Energy',
            'CVX': 'Energy',
            'COP': 'Energy',
            'SLB': 'Energy',
            # Financial Services
            'JPM': 'Financial Services',
            'BAC': 'Financial Services',
            'WFC': 'Financial Services',
            'GS': 'Financial Services',
            'MS': 'Financial Services',
            # Healthcare
            'JNJ': 'Healthcare',
            'PFE': 'Healthcare',
            'UNH': 'Healthcare',
            'ABBV': 'Healthcare',
            'TMO': 'Healthcare',
            # Consumer Defensive
            'KO': 'Consumer Defensive',
            'PEP': 'Consumer Defensive',
            'WMT': 'Consumer Defensive',
            'COST': 'Consumer Defensive',
            # Industrials
            'BA': 'Industrials',
            'CAT': 'Industrials',
            'GE': 'Industrials',
            'HON': 'Industrials',
            # ETFs
            'VUAA.L': 'ETF',
            'SPY': 'ETF',
            'QQQ': 'ETF',
        }
    
    def _calculate_mad(self, series: List[float]) -> float:
        """
        Calculate Median Absolute Deviation (MAD) for robust Z-Score calculations.
        
        MAD is more robust to outliers than standard deviation, making it ideal
        for fat-tailed distributions common in financial metrics.
        
        Formula: MAD = median(|x_i - median(x)|)
        Scaled MAD (for Z-Score): MAD_scaled = MAD * 1.4826 (makes it comparable to std dev)
        
        Args:
            series: List of numeric values
        
        Returns:
            Scaled MAD (multiplied by 1.4826 for Z-Score compatibility)
        """
        if not series or len(series) < 2:
            return 1.0  # Default fallback
        
        # Convert to numpy array and remove NaN/None values
        arr = np.array([x for x in series if x is not None and not np.isnan(x)])
        
        if len(arr) < 2:
            return 1.0
        
        # Calculate median
        median = np.median(arr)
        
        # Calculate absolute deviations from median
        abs_deviations = np.abs(arr - median)
        
        # Calculate MAD
        mad = np.median(abs_deviations)
        
        # Scale by 1.4826 to make it comparable to standard deviation
        # (for normal distributions, MAD * 1.4826 ≈ std dev)
        scaled_mad = mad * 1.4826
        
        # Prevent division by zero (minimum MAD of 0.1)
        return max(scaled_mad, 0.1)
    
    def calculate_sector_z_score(self, ticker: str, metric: str, metric_value: Optional[float]) -> float:
        """
        Calculate sector-relative Z-Score for a metric using Median and MAD.
        
        Formula: Z = (Value - Sector_Median) / (MAD * 1.4826)
        
        This replaces absolute thresholds (e.g., PE < 15) with relative thresholds
        (e.g., Z-Score < 0, meaning below sector median).
        
        Args:
            ticker: Stock ticker symbol
            metric: Metric name (e.g., 'pe', 'ev_ebitda')
            metric_value: Current metric value for the ticker
        
        Returns:
            Z-Score (positive = above sector median, negative = below sector median)
            Returns 0.0 (Neutral) if insufficient data or metric_value is None (never returns None)
        """
        if metric_value is None or np.isnan(metric_value):
            return 0.0  # Return neutral Z-Score instead of None
        
        # Get sector for the ticker using robust fallback method
        sector = self._get_sector(ticker)
        
        if not sector or sector == 'Unknown':
            # Use a class-level set to track warnings per ticker (avoid spam)
            if not hasattr(self, '_z_score_warnings'):
                self._z_score_warnings = set()
            
            if ticker not in self._z_score_warnings:
                print(f"    [WARN] Defaulting Sector Z-Score to 0.0 for {ticker} (Missing Data: Sector not found)")
                self._z_score_warnings.add(ticker)
            
            return 0.0  # Return neutral Z-Score instead of None
        
        # Get historical metric values for the sector
        # Use last 2 years of data (approximately 8 quarters or 2 annual reports)
        from datetime import datetime, timedelta
        max_date = datetime.now().strftime('%Y-%m-%d')
        min_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
        
        sector_values = self.db.get_sector_metrics(
            sector=sector,
            metric_name=metric,
            min_date=min_date,
            max_date=max_date
        )
        
        # Need at least 5 observations for robust statistics
        if len(sector_values) < 5:
            print(f"    [WARN] Insufficient sector data for {sector} {metric}: {len(sector_values)} observations (need 5+)")
            
            # Fallback mechanism: Use hardcoded "Safe Range" check from sector_config
            if metric == 'pe':
                # Get reference PE from sector_config
                sector_rules = sector_config.get_sector_rules(sector)
                reference_pe = sector_rules.get('max_pe') or sector_rules.get('max_pe_ratio')
                
                if reference_pe is not None:
                    # Check if stock's PE is within 0.5x to 2.0x of reference PE
                    lower_bound = reference_pe * 0.5
                    upper_bound = reference_pe * 2.0
                    
                    if lower_bound <= metric_value <= upper_bound:
                        print(f"    [WARN] Using fallback Sector Z-Score due to insufficient DB history. PE {metric_value:.2f} is within safe range ({lower_bound:.2f} - {upper_bound:.2f}) for {sector}. Returning Z-Score = 0 (Neutral).")
                        return 0.0  # Neutral Z-Score
                    else:
                        # Outside safe range - calculate relative Z-Score based on reference
                        # If below lower bound, negative Z-Score (cheap)
                        # If above upper bound, positive Z-Score (expensive)
                        if metric_value < lower_bound:
                            z_score = -1.0  # Below safe range (cheap)
                        else:
                            z_score = 1.0   # Above safe range (expensive)
                        print(f"    [WARN] Using fallback Sector Z-Score due to insufficient DB history. PE {metric_value:.2f} is outside safe range ({lower_bound:.2f} - {upper_bound:.2f}) for {sector}. Returning Z-Score = {z_score:.2f}.")
                        return float(z_score)
                else:
                    # No reference PE found in config - return neutral
                    print(f"    [WARN] Using fallback Sector Z-Score due to insufficient DB history. No reference PE found for {sector}. Returning Z-Score = 0 (Neutral).")
                    return 0.0
            else:
                # For non-PE metrics, return neutral Z-Score
                print(f"    [WARN] Using fallback Sector Z-Score due to insufficient DB history for {metric}. Returning Z-Score = 0 (Neutral).")
                return 0.0
        
        # Calculate sector median
        sector_median = np.median(sector_values)
        
        # Calculate scaled MAD
        scaled_mad = self._calculate_mad(sector_values)
        
        # Calculate Z-Score
        z_score = (metric_value - sector_median) / scaled_mad
        
        return float(z_score)
    
    def fetch_ticker_data(self, ticker: str) -> Tuple[Optional[Dict], bool]:
        """
        Fetch ticker data (compatibility method for existing code).
        
        This method maintains compatibility with existing code that expects
        the (data, success) tuple format.
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Tuple of (data_dict, success_bool)
        """
        data = self.get_financials(ticker)
        success = data.get("price") is not None and not data.get("metadata", {}).get("error", False)
        return data, success
    
    def fetch_macro_data(self) -> Dict[str, float]:
        """
        Fetch macro data (risk-free rate and equity risk premium).
        
        Returns:
            Dictionary with risk_free_rate and equity_risk_premium (if available)
        """
        result = {"risk_free_rate": 0.04, "equity_risk_premium": None}
        
        # Fetch Risk-Free Rate from ^TNX
        try:
            print("[UnifiedDataProvider] Fetching Risk-Free Rate (^TNX)...")
            t = Ticker("^TNX")
            
            summary = t.summary_detail.get("^TNX", {})

            if isinstance(summary, str):
                print(f"    [WARN] Macro fetch failed: {summary}. Using default 4.0%")
            else:
                yield_val = self._get_clean_val(summary, 'regularMarketPrice') or self._get_clean_val(summary, 'previousClose')

                if yield_val:
                    rfr = yield_val / 100.0
                    result["risk_free_rate"] = rfr
                    print(f"    [OK] Risk-Free Rate: {rfr * 100:.2f}%")
        except Exception as e:
            print(f"    [WARN] Failed to fetch Risk-Free Rate: {e}. Using default 4.0%")
        
        # Try to load Equity Risk Premium from macro_status.json (if available)
        try:
            import os
            import json
            if os.path.exists('macro_status.json'):
                with open('macro_status.json', 'r') as f:
                    macro_status = json.load(f)
                    metrics = macro_status.get('metrics', {})
                    erp = metrics.get('equity_risk_premium')
                    if erp is not None:
                        result["equity_risk_premium"] = float(erp)
                        result["market_risk_premium"] = float(erp)  # Alias for compatibility
                        print(f"    [OK] Equity Risk Premium: {erp * 100:.2f}% (from macro_status.json)")
        except Exception as e:
            print(f"    [WARN] Could not load ERP from macro_status.json: {e}")
        
        return result
    
    def get_price_history(
        self, 
        ticker: str, 
        start: str, 
        end: str, 
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch historical price data (OHLCV) for a ticker or batch of tickers.
        
        This method utilizes vectorized batching for Alpaca Market Data v2 REST API 
        End-of-Day (EOD) adjusted prices to minimize network I/O block-time.
        
        Args:
            ticker: Stock ticker symbol(s), can be comma-separated string
            start: Start date (can be str, datetime, date, or pd.Timestamp)
            end: End date (can be str, datetime, date, or pd.Timestamp)
            interval: Data interval (default: "1d" for daily)
        
        Returns:
            DataFrame with columns: symbol, open, high, low, close, volume, adj_close
            Index is date (pd.DatetimeIndex)
        """
        import os
        import json
        import requests
        
        try:
            # Format dates handling datetime formats
            if isinstance(start, pd.Timestamp):
                start = start.strftime('%Y-%m-%d')
            elif hasattr(start, 'strftime'):
                start = start.strftime('%Y-%m-%d')
            elif not isinstance(start, str):
                start = str(start)
            
            if isinstance(end, pd.Timestamp):
                end = end.strftime('%Y-%m-%d')
            elif hasattr(end, 'strftime'):
                end = end.strftime('%Y-%m-%d')
            elif not isinstance(end, str):
                end = str(end)
            
            # Alpaca v2 requires RFC-3339 constraints, e.g., 2021-01-01T00:00:00Z
            if 'T' not in start:
                start = f"{start}T00:00:00Z"
            if 'T' not in end:
                end = f"{end}T23:59:59Z"
            
            timeframe_map = {"1d": "1Day", "1h": "1Hour", "1m": "1Min"}
            alpaca_timeframe = timeframe_map.get(interval.lower(), "1Day")
            
            # Dynamically fetch API keys securely
            key_id = os.environ.get("APCA_API_KEY_ID")
            secret_key = os.environ.get("APCA_API_SECRET_KEY")
            
            if not key_id or not secret_key:
                print(f"    [ERROR] Environment variables APCA_API_KEY_ID or APCA_API_SECRET_KEY are missing.")
                return pd.DataFrame()
            
            url = "https://data.alpaca.markets/v2/stocks/bars"
            headers = {
                "APCA-API-KEY-ID": key_id,
                "APCA-API-SECRET-KEY": secret_key,
                "accept": "application/json"
            }
            params = {
                "symbols": ticker,
                "start": start,
                "end": end,
                "timeframe": alpaca_timeframe,
                "adjustment": "all",
                "feed": "iex",
                "limit": 10000
            }
            
            # Execute vectorized extraction
            print(f"    [INFO] Fetching Alpaca v2 history for symbols: {ticker}")
            resp = requests.get(url, headers=headers, params=params)
            
            if resp.status_code != 200:
                print(f"    [ERROR] Alpaca REST API failed with status {resp.status_code}: {resp.text}")
                return pd.DataFrame()
            
            payload = resp.json()
            bars = payload.get("bars", {})
            
            if not bars:
                print(f"    [WARN] No vectors found in Alpaca response for {ticker}")
                return pd.DataFrame()
            
            # JSON Deserialization matrix mapping
            df_list = []
            for sym, sym_bars in bars.items():
                if sym_bars:
                    temp_df = pd.DataFrame(sym_bars)
                    temp_df['symbol'] = sym
                    df_list.append(temp_df)
            
            if not df_list:
                return pd.DataFrame()
                
            hist = pd.concat(df_list, ignore_index=True)
            
            # Map Alpaca response schema (t, o, h, l, c, v) to internal system schema
            column_mapping = {
                't': 'date',
                'o': 'open',
                'h': 'high',
                'l': 'low',
                'c': 'close',
                'v': 'volume'
            }
            hist = hist.rename(columns=column_mapping)
            
            # 'adjustment'="all" guarantees close price matches split/div normalization
            if 'close' in hist.columns:
                hist['adj_close'] = hist['close']
            
            if 'date' in hist.columns:
                hist['date'] = pd.to_datetime(hist['date'])
                hist = hist.set_index('date')
            
            # Single ticker fallback check. If the caller used a single ticker, dropping the symbol 
            # maintains compatibility with the existing internal matrix processing system
            if ',' not in ticker and 'symbol' in hist.columns:
                hist = hist[hist['symbol'] == ticker].copy()
                hist = hist.drop(columns=['symbol'])
                standard_cols = ['open', 'high', 'low', 'close', 'volume', 'adj_close']
            else:
                standard_cols = ['symbol', 'open', 'high', 'low', 'close', 'volume', 'adj_close']

            available_cols = [col for col in standard_cols if col in hist.columns]
            
            result = hist[available_cols].copy()
            result = result.sort_index()
            
            return result
            
        except Exception as e:
            print(f"    [ERROR] Failed to fetch price history for {ticker}: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()

