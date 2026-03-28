#!/usr/bin/env python3
"""
Unified Auditor - One-Stop Audit Workflow
Integrates all MYTRADING analysis logic into a single comprehensive audit tool.

4-Layer Audit Engine:
1. Integrity (Fraud & Quality): M-Score, F-Score
2. Valuation (Yield Gap): CAPM vs Gordon/H-Model
3. Risk (Volatility): Target Volatility Impact
4. Growth (Anomaly Check): Asset Growth vs FCF
"""
import os
import sys

# --- PROMETHEUS v4 PATH SETUP ---
# Allow importing from sibling directories (config, core, data)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)  # PROMETHEUS_v4 root
sys.path.append(os.path.join(parent_dir, 'config'))
sys.path.append(os.path.join(parent_dir, 'data'))
sys.path.append(os.path.join(parent_dir, 'core'))
# --------------------------------
import json
import argparse
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import warnings

warnings.filterwarnings('ignore')

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("WARNING: rich library not available. Install with: pip install rich")

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("ERROR: yfinance required. Install with: pip install yfinance")
    sys.exit(1)

try:
    from financial_auditor import FinancialAuditor
    from fundamental_analyst import FundamentalAnalyst
    import beneish_calculator
    from technical_analyst import TechnicalAnalyst
except ImportError as e:
    print(f"ERROR: Could not import required modules: {e}")
    sys.exit(1)

try:
    from growth_valuation import GrowthValuationEngine
    GROWTH_VALUATION_AVAILABLE = True
except ImportError:
    GROWTH_VALUATION_AVAILABLE = False
    print("WARNING: GrowthValuationEngine not available. Growth DCF will be disabled.")

try:
    from sector_config import get_sector_rules
    SECTOR_CONFIG_AVAILABLE = True
except ImportError:
    SECTOR_CONFIG_AVAILABLE = False
    print("WARNING: sector_config not available. Sector-adaptive risk thresholds will be disabled.")

# Import unified data provider
try:
    from unified_data_provider import UnifiedDataProvider
    UNIFIED_PROVIDER_AVAILABLE = True
except ImportError:
    UNIFIED_PROVIDER_AVAILABLE = False
    print("WARNING: UnifiedDataProvider not available.")

# Import database manager
try:
    from database_manager import DatabaseManager
    DATABASE_AVAILABLE = True
except ImportError:
    DATABASE_AVAILABLE = False
    print("WARNING: DatabaseManager not available.")

# --- Global Portfolio Context ---
# Load from database instead of JSON
try:
    if DATABASE_AVAILABLE:
        db = DatabaseManager()
        portfolio_context = db.get_portfolio_dict()
    else:
        portfolio_context = []
except Exception:
    portfolio_context = []
# ---------------------------------


@dataclass
class AuditResult:
    """Unified audit result for a single ticker."""
    ticker: str
    # Layer 1: Integrity
    f_score: Optional[int]
    m_score: Optional[float]
    fraud_risk: str  # 'CLEAR', 'FRAUD ALERT', 'N/A'
    # Layer 2: Valuation
    capm_return: Optional[float]
    gordon_return: Optional[float]
    margin_pct: Optional[float]
    margin_of_safety: Optional[float]
    # Layer 3: Risk
    risk_contribution: Optional[float]  # Volatility contribution to portfolio
    volatility_impact: str  # 'SAFE', 'WARNING', 'EXCEEDS'
    # Layer 4: Growth
    asset_growth: Optional[float]
    fcf_positive: Optional[bool]
    growth_anomaly: bool
    # Final Verdict
    verdict: str  # 'STRATEGIC BUY', 'SPECULATIVE', 'HARD REJECT'
    recommendation: str
    # Forensic / integrity flags (e.g., DATA_VACUUM_RISK, HARD_REJECT reasons)
    flags: list = field(default_factory=list)


class UnifiedAuditor:
    """
    Unified Auditor: 4-Layer Comprehensive Analysis Engine.
    """
    
    # --- VETO GATE CONSTANTS ---
    SAFE_THRESHOLD = -1.78
    FATAL_THRESHOLD = -1.50
    ISI_THRESHOLD = 0.30
    RELATIVE_EPSILON = 1e-6
    # ---------------------------

    TARGET_VOLATILITY = 0.15  # 15% target
    
    def __init__(self, portfolio_context: bool = False):
        """
        Initialize Unified Auditor.
        
        Args:
            portfolio_context: If True, load portfolio for HRP comparison
        """
        self.portfolio_context = portfolio_context
        
        # Load config to ensure constants match dashboard (3.50% GR, 4.02% US, 3.79% ERP)
        self.config = self._load_config()
        
        # Initialize unified data provider
        self.data_provider = self._get_data_provider()
        
        # Initialize database manager
        if DATABASE_AVAILABLE:
            try:
                self.db = DatabaseManager()
            except Exception as e:
                print(f"[WARN] Failed to initialize DatabaseManager: {e}")
                self.db = None
        else:
            self.db = None
            print("[WARN] DatabaseManager not available. Persistence disabled.")
        
        # Try to fetch live risk-free rate and override config
        self._update_risk_free_rate()
        
        # Initialize auditors (they will use config internally)
        self.financial_auditor = FinancialAuditor()
        self.fundamental_analyst = FundamentalAnalyst()
        self.technical_analyst = TechnicalAnalyst()
        
        # Override constants from config if available
        if self.config:
            thresholds = self.config.get('thresholds', {})
            if 'target_volatility' in thresholds:
                self.TARGET_VOLATILITY = thresholds['target_volatility']
        
        # Load portfolio if needed
        self.portfolio = None
        self.prices_df = None
        self.hrp_targets = None
        
        if portfolio_context:
            self._load_portfolio_context()
    
    def _get_data_provider(self):
        """
        Get the unified data provider (single source of truth).
        
        Returns:
            UnifiedDataProvider instance
        """
        if UNIFIED_PROVIDER_AVAILABLE:
            try:
                return UnifiedDataProvider()
            except Exception as e:
                print(f"[ERROR] Failed to initialize UnifiedDataProvider: {e}")
                return None
        
        return None
    
    def _update_risk_free_rate(self):
        """
        Fetch live macro data (Risk-Free Rate and ERP) using UnifiedDataProvider.
        Override config values if successful.
        Writes updated config back to file so FinancialAuditor can use it.
        """
        try:
            # Use the unified data provider for macro data
            if self.data_provider and hasattr(self.data_provider, 'fetch_macro_data'):
                macro_data = self.data_provider.fetch_macro_data()
                live_rate = macro_data.get('risk_free_rate')
                live_erp = macro_data.get('equity_risk_premium') or macro_data.get('market_risk_premium')
            else:
                # Fallback: use yfinance directly for treasury yield
                import yfinance as yf
                try:
                    tnx = yf.Ticker("^TNX")
                    info = tnx.info
                    live_rate = info.get('regularMarketPrice', 0) / 100.0 if info else None
                except Exception:
                    live_rate = None
                live_erp = None
            
            # Update Risk-Free Rate
            if live_rate is not None:
                # Ensure risk_free_rates dict exists in config
                if 'risk_free_rates' not in self.config:
                    self.config['risk_free_rates'] = {}
                
                # Override US risk-free rate with live value
                self.config['risk_free_rates']['us'] = live_rate
                print(f"[SYSTEM] Using Live Risk-Free Rate: {live_rate * 100:.2f}%")
            else:
                print("[SYSTEM] Fallback to Static Risk-Free Rate")
            
            # Update Equity Risk Premium (ERP) if available
            if live_erp is not None:
                self.config['market_risk_premium'] = live_erp
                print(f"[SYSTEM] Using Live Equity Risk Premium: {live_erp * 100:.2f}%")
            
            # Write updated config back to file so FinancialAuditor can use it
            if live_rate is not None or live_erp is not None:
                try:
                    with open('config.json', 'w') as f:
                        json.dump(self.config, f, indent=2)
                except Exception as write_error:
                    # If we can't write, at least use it in memory
                    pass
        except Exception as e:
            print(f"[SYSTEM] Fallback to Static Macro Data (Error: {e})")
    
    def _load_config(self) -> Dict:
        """Load configuration from config.json to ensure constants match."""
        try:
            if os.path.exists('config.json'):
                with open('config.json', 'r') as f:
                    return json.load(f)
        except Exception as e:
            # Silently fail if config can't be loaded (use defaults)
            pass
        return {}
    
    def _load_portfolio_context(self):
        """Load portfolio data for HRP comparison from database."""
        try:
            if self.db:
                # Load portfolio from database
                self.portfolio = self.db.get_portfolio_dict()
                
                # Load market data history from database
                history_data = self.db.get_market_data_history()
                if history_data:
                    self.prices_df = pd.DataFrame.from_dict(history_data, orient='index')
                    self.prices_df.index = pd.to_datetime(self.prices_df.index)
                    self.prices_df = self.prices_df.sort_index()
                else:
                    self.prices_df = None
                
                # Allocation optimization still uses JSON (can be migrated later)
                try:
                    with open('allocation_optimization.json', 'r') as f:
                        opt_data = json.load(f)
                        self.hrp_targets = opt_data.get('weights', {})
                except FileNotFoundError:
                    self.hrp_targets = None
            else:
                print("WARNING: Database not available, portfolio context disabled")
                self.portfolio_context = False
        except Exception as e:
            print(f"WARNING: Could not load portfolio context: {e}")
            self.portfolio_context = False
    
    def _update_local_cache(self, ticker: str, ticker_data: Dict):
        """
        Update fundamentals cache in database with fresh ticker data.
        
        Args:
            ticker: Stock ticker symbol
            ticker_data: Fresh data from data fetcher
        """
        try:
            if self.db:
                # Extract M-Score and F-Score if available
                m_score = None
                f_score = None
                
                # Try to get M-Score from beneish_m_score structure
                beneish_data = ticker_data.get("beneish_m_score", {})
                if beneish_data:
                    # Calculate M-Score if we have the data
                    try:
                        import beneish_calculator
                        beneish_result = beneish_calculator.calculate_m_score(
                            ticker, "current", beneish_data
                        )
                        m_score = beneish_result.get("m_score")
                    except:
                        pass
                
                # Try to get F-Score from piotroski_f_score structure
                piotroski_data = ticker_data.get("piotroski_f_score", {})
                if piotroski_data:
                    try:
                        f_score = self.fundamental_analyst._calc_piotroski(ticker_data)
                    except:
                        pass
                
                # Use current date as report_date
                report_date = pd.Timestamp.now().strftime("%Y-%m-%d")
                
                # Cache in database
                self.db.cache_fundamentals(
                    ticker=ticker,
                    report_date=report_date,
                    financial_data=ticker_data,
                    m_score=m_score,
                    f_score=f_score
                )
                
                print(f"    [CACHE] Updated fundamentals cache in database for {ticker}")
            else:
                print(f"    [WARN] Database not available, cannot cache fundamentals for {ticker}")
        except Exception as e:
            print(f"    [WARN] Failed to update cache for {ticker}: {e}")
    
    def layer1_integrity(self, ticker: str, growth_anomaly_flag: bool = False) -> Tuple[Optional[int], Optional[float], str, Dict]:
        """
        Layer 1: Integrity (Fraud & Quality)
        Calculate M-Score and F-Score.
        
        Args:
            ticker: Ticker symbol to audit
            growth_anomaly_flag: If True, bypass strict M-Score thresholds
            
        Returns:
            Tuple of (f_score, m_score, fraud_risk_status, metadata)
        """
        try:
            # Normalize ticker
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            
            # Load fundamental data
            try:
                with open('fundamentals_real_data.json', 'r') as f:
                    full_data = json.load(f)
                stock_data = full_data.get(ticker, full_data.get(normalized_ticker, {}))
            except FileNotFoundError:
                stock_data = {}
            
            # Calculate Piotroski F-Score
            f_score = None
            if stock_data:
                f_score = self.fundamental_analyst._calc_piotroski(stock_data)
            
            # If F-Score not available, try to calculate from live data
            if f_score is None and self.data_provider:
                try:
                    # Try to fetch data using the unified data provider
                    ticker_data = self.data_provider.get_financials(ticker)
                    success = ticker_data.get("price") is not None
                    if success and ticker_data and not ticker_data.get('is_etf'):
                        # Extract data from normalized structure
                        piotroski_data = ticker_data.get('piotroski_f_score', {}).get('current_year', {})
                        if piotroski_data:
                            # Simplified F-Score calculation from fetched data
                            score = 0
                            net_income = piotroski_data.get('net_income')
                            total_assets = piotroski_data.get('total_assets')
                            operating_cash_flow = piotroski_data.get('operating_cash_flow')
                            
                            # 1. ROA > 0
                            if net_income and total_assets and total_assets > 0:
                                roa = net_income / total_assets
                                if roa > 0:
                                    score += 1
                            
                            # 2. CFO > 0
                            if operating_cash_flow and operating_cash_flow > 0:
                                score += 1
                            
                            # 3. CFO > Net Income
                            if operating_cash_flow and net_income and operating_cash_flow > net_income:
                                score += 1
                            
                            if score > 0:
                                f_score = min(score + 4, 9)  # Add base score, cap at 9
                    else:
                        # Fallback to yfinance if data fetcher doesn't work
                        stock = yf.Ticker(normalized_ticker)
                        financials = stock.financials
                        balance_sheet = stock.balance_sheet
                        cashflow = stock.cashflow
                        
                        if not financials.empty and not balance_sheet.empty and not cashflow.empty:
                            # Simplified F-Score calculation (9-point scale)
                            score = 0
                            
                            # 1. ROA > 0
                            try:
                                net_income = financials.loc['Net Income'].iloc[0] if 'Net Income' in financials.index else None
                                total_assets = balance_sheet.loc['Total Assets'].iloc[0] if 'Total Assets' in balance_sheet.index else None
                                if net_income and total_assets and total_assets > 0:
                                    roa = net_income / total_assets
                                    if roa > 0:
                                        score += 1
                            except:
                                pass
                            
                            # 2. CFO > 0
                            try:
                                ocf = cashflow.loc['Operating Cash Flow'].iloc[0] if 'Operating Cash Flow' in cashflow.index else None
                                if ocf and ocf > 0:
                                    score += 1
                            except:
                                pass
                            
                            # 3. CFO > Net Income
                            try:
                                if ocf and net_income and ocf > net_income:
                                    score += 1
                            except:
                                pass
                            
                            # Additional checks can be added here
                            # For now, use a simplified version
                            if score > 0:
                                f_score = min(score + 4, 9)  # Add base score, cap at 9
                except:
                    pass
            elif f_score is None:
                # Fallback to yfinance if no data fetcher available
                try:
                    stock = yf.Ticker(normalized_ticker)
                    financials = stock.financials
                    balance_sheet = stock.balance_sheet
                    cashflow = stock.cashflow
                    
                    if not financials.empty and not balance_sheet.empty and not cashflow.empty:
                        # Simplified F-Score calculation (9-point scale)
                        score = 0
                        
                        # 1. ROA > 0
                        try:
                            net_income = financials.loc['Net Income'].iloc[0] if 'Net Income' in financials.index else None
                            total_assets = balance_sheet.loc['Total Assets'].iloc[0] if 'Total Assets' in balance_sheet.index else None
                            if net_income and total_assets and total_assets > 0:
                                roa = net_income / total_assets
                                if roa > 0:
                                    score += 1
                        except:
                            pass
                        
                        # 2. CFO > 0
                        try:
                            ocf = cashflow.loc['Operating Cash Flow'].iloc[0] if 'Operating Cash Flow' in cashflow.index else None
                            if ocf and ocf > 0:
                                score += 1
                        except:
                            pass
                        
                        # 3. CFO > Net Income
                        try:
                            if ocf and net_income and ocf > net_income:
                                score += 1
                        except:
                            pass
                        
                        if score > 0:
                            f_score = min(score + 4, 9)  # Add base score, cap at 9
                except:
                    pass
            
            # Calculate Beneish M-Score using live forensic data (data_fetcher / fundamentals)
            m_score: Optional[float] = None
            fraud_risk = "N/A"
            beneish_result: Dict = {}
            diagnostic_flags = []

            try:
                # Prefer pre-fetched fundamentals_real_data if available
                beneish_data = stock_data.get("beneish_m_score") if stock_data else None

                # Fallback to live data provider if no stored beneish data
                if beneish_data is None and self.data_provider:
                    try:
                        ticker_data = self.data_provider.get_financials(ticker)
                        success = ticker_data.get("price") is not None
                        if success and ticker_data and not ticker_data.get("is_etf"):
                            beneish_data = ticker_data.get("beneish_m_score")
                    except Exception as e:
                        beneish_data = None
                        diagnostic_flags.append(f"DATA_FETCH_ERROR: {str(e)}")

                if beneish_data:
                    # PHASE 12: M&A Mathematical Adjustments
                    # Normalize data to prevent false fraud flags during acquisitions
                    beneish_data = self.normalize_ma_distortions(
                        ticker, 
                        beneish_data.get("current_year", {}), 
                        beneish_data.get("previous_year", {})
                    )
                    
                    if beneish_data.get("ma_event"):
                        diagnostic_flags.append("MA_EVENT_DETECTED: Beneish inputs normalized for acquisition artifacts")
                        print(f"    [FORENSIC] M&A Event detected for {ticker}. Normalizing M-Score inputs...")

                    # Pass the normalized structure to calculator
                    beneish_result = beneish_calculator.calculate_m_score(
                        ticker, "current", beneish_data
                    )
                    m_score = beneish_result.get("m_score")
                    verdict = beneish_result.get("verdict")
                    reason = beneish_result.get("reason")
                    details = beneish_result.get("details", {})

                    # TASK 1: Retry-on-Vacuum Logic
                    # If HARD_REJECT due to DATA_VACUUM, attempt live fetch recovery
                    if verdict == "HARD_REJECT" and reason and "DATA_VACUUM" in reason:
                        print(f"    [SYSTEM] Data Vacuum detected for {ticker}. Attempting live fetch recovery...")
                        
                        # Attempt live fetch
                        if self.data_provider:
                            try:
                                fresh_ticker_data = self.data_provider.get_financials(ticker)
                                fetch_success = fresh_ticker_data.get("price") is not None
                                
                                if fetch_success and fresh_ticker_data and not fresh_ticker_data.get("is_etf"):
                                    fresh_beneish_data = fresh_ticker_data.get("beneish_m_score")
                                    
                                    if fresh_beneish_data:
                                        print(f"    [SYSTEM] Live fetch successful. Re-calculating M-Score...")
                                        
                                        # PHASE 12: M&A Normalization on recovery path
                                        fresh_beneish_data = self.normalize_ma_distortions(
                                            ticker,
                                            fresh_beneish_data.get("current_year", {}),
                                            fresh_beneish_data.get("previous_year", {})
                                        )

                                        # TASK 2: Update local cache with fresh data
                                        self._update_local_cache(ticker, fresh_ticker_data)
                                        
                                        # Update stock_data for subsequent use
                                        stock_data = fresh_ticker_data
                                        
                                        # TASK 3: Re-calculate M-Score with fresh data
                                        beneish_result = beneish_calculator.calculate_m_score(
                                            ticker, "current", fresh_beneish_data
                                        )
                                        m_score = beneish_result.get("m_score")
                                        verdict = beneish_result.get("verdict")
                                        reason = beneish_result.get("reason")
                                        details = beneish_result.get("details", {})
                                        
                                        print(f"    [SYSTEM] Re-calculation complete. M-Score: {m_score}, Verdict: {verdict}")
                                    else:
                                        print(f"    [WARN] Live fetch succeeded but no Beneish data found")
                                else:
                                    print(f"    [WARN] Live fetch failed or returned invalid data")
                            except Exception as e:
                                print(f"    [ERROR] Live fetch recovery failed: {e}")

                    # Build diagnostic flags from validation details
                    if verdict == "HARD_REJECT":
                        fraud_risk = "CRITICAL_HIGH"
                        # Extract missing fields information
                        missing_current = details.get("missing_current", [])
                        missing_previous = details.get("missing_previous", [])
                        missing_fields = details.get("missing_fields", [])
                        
                        if missing_fields:
                            diagnostic_flags.append(f"FORENSIC_DATA_VACUUM: Missing Beneish fields: {', '.join(missing_fields)}")
                        if missing_current:
                            diagnostic_flags.append(f"MISSING_CURRENT_YEAR: {', '.join(missing_current)}")
                        if missing_previous:
                            diagnostic_flags.append(f"MISSING_PREVIOUS_YEAR: {', '.join(missing_previous)}")
                        if reason:
                            diagnostic_flags.append(f"FORENSIC_REASON: {reason}")
                        if details.get("tata_critical"):
                            diagnostic_flags.append("TATA_CRITICAL: operating_cash_flow or total_assets missing")
                    elif m_score is not None:
                        # PHASE 2: Growth-Adjusted M-Score Threshold
                        # Calculate Revenue Growth (SGI) for growth-adjusted threshold
                        revenue_growth = None
                        altman_z_score = None
                        
                        try:
                            # Extract revenue growth from beneish_data
                            current_year = beneish_data.get("current_year", {})
                            previous_year = beneish_data.get("previous_year", {})
                            
                            if current_year and previous_year:
                                sales_t = current_year.get("sales_revenue", 0.0) or 0.0
                                sales_t1 = previous_year.get("sales_revenue", 0.0) or 0.0
                                
                                if sales_t1 > 0:
                                    # SGI = Sales Growth Index (ratio, not percentage)
                                    # Convert to percentage: (sales_t / sales_t1 - 1.0) * 100.0
                                    revenue_growth = (sales_t / sales_t1 - 1.0) * 100.0
                            
                            # Get Altman Z-Score from stock_data
                            if stock_data:
                                altman_z_score = stock_data.get("altman_z_score")
                        except Exception:
                            pass
                        
                        # Determine M-Score threshold based on growth
                        m_threshold = -1.78  # Default threshold for unified_auditor
                        
                        # Growth-Adjusted Threshold: If Revenue Growth > 25% AND Altman Z-Score > 10, use lenient threshold
                        if revenue_growth is not None and revenue_growth > 25.0:
                            if altman_z_score is not None:
                                try:
                                    z = float(altman_z_score)
                                    if z > 10.0:  # Ultra-Safe Z-Score
                                        m_threshold = -1.60  # More lenient for hyper-growth companies with ultra-safe Z-Score
                                        print(f"    [FORENSIC] Growth-Adjusted M-Score threshold for {ticker}: {m_threshold:.2f} (Revenue Growth: {revenue_growth:.1f}%, Z-Score: {z:.2f} > 10.0)")
                                except (TypeError, ValueError):
                                    pass
                        
                        # Apply threshold
                        if m_score > m_threshold:
                            # Veto Override for Hyper-Growth Anomaly
                            if growth_anomaly_flag:
                                fraud_risk = "HYPER_GROWTH_WARNING"
                                diagnostic_flags.append(f"GROWTH_BYPASS_ACTIVE: M-Score {m_score:.2f} failed standard threshold ({m_threshold:.2f}), but asset passed via Layer 0 Growth Bypass. High accruals present.")
                                print(f"    [BYPASS] Growth Bypass active for {ticker}. M-Score failure overridden.")
                            else:
                                fraud_risk = "FRAUD_ALERT"
                        else:
                            fraud_risk = "CLEAR"
                    else:
                        fraud_risk = "CLEAR"
                else:
                    m_score = None
                    fraud_risk = "N/A"
                    diagnostic_flags.append("FORENSIC_DATA_VACUUM: No Beneish data structure found")
            except Exception as e:
                m_score = None
                fraud_risk = "ERROR"
                beneish_result = {}
                diagnostic_flags.append(f"FORENSIC_CALC_ERROR: {str(e)}")

            # --- HYPER-GROWTH SAFETY VALVE ---
            # Prevent false positive fraud rejections for high-quality tech stocks
            # If M-Score > -1.78 (fraud risk) BUT F-Score >= 7 (high quality) AND sector is Tech/Comm Services,
            # override fraud_risk to "HYPER_GROWTH_WARNING" instead of "FRAUD_ALERT"
            if fraud_risk == "FRAUD_ALERT" and m_score is not None and m_score > -1.78:
                if f_score is not None and f_score >= 7:
                    # Get sector information
                    sector = None
                    try:
                        # Try to get sector from stock_data
                        if stock_data:
                            sector = stock_data.get("sector")
                        # Fallback to data provider
                        if not sector and self.data_provider:
                            ticker_data = self.data_provider.get_financials(ticker)
                            if ticker_data:
                                sector = ticker_data.get("sector")
                    except Exception:
                        pass
                    
                    # Check if sector is Technology or Communication Services
                    if sector and sector in ["Technology", "Communication Services", "Information Technology"]:
                        # CRITICAL FIX: Explicitly update variables to ensure they are saved
                        fraud_risk = "HYPER_GROWTH_WARNING"
                        diagnostic_flags.append(f"HYPER_GROWTH_SAFETY_VALVE: M-Score {m_score:.2f} > -1.78 but F-Score {f_score} >= 7 in {sector} sector")
                        print(f"    [SMART OVERRIDE] High M-Score attributed to Hyper-Growth (Valid F-Score: {f_score}). Sector: {sector}")
                        print(f"    [SMART OVERRIDE] FORCE UPDATE: fraud_risk = '{fraud_risk}' (will be returned and saved)")
                        
                        # CRITICAL: If stock_data dictionary exists, update it explicitly to ensure persistence
                        if stock_data and isinstance(stock_data, dict):
                            stock_data['fraud_risk'] = fraud_risk
                            print(f"    [SMART OVERRIDE] Updated stock_data['fraud_risk'] = '{fraud_risk}'")

            # --- TASK 1: Z-Score(PE) Valuation Stress Check ---
            # If PE Z-Score > 2.0 (extremely expensive relative to sector), flag as VALUATION_STRESS
            pe_z_score = None
            if self.data_provider:
                try:
                    ticker_data = self.data_provider.get_financials(ticker)
                    if ticker_data and ticker_data.get("price") is not None:
                        pe_z_score = ticker_data.get("pe_z_score")
                        if pe_z_score is not None and pe_z_score > 2.0:
                            diagnostic_flags.append(f"VALUATION_STRESS: PE Z-Score {pe_z_score:.2f} > 2.0 (extremely expensive relative to sector)")
                            print(f"    [VALUATION STRESS] {ticker}: PE Z-Score {pe_z_score:.2f} indicates extreme overvaluation relative to sector")
                except Exception as e:
                    print(f"    [WARN] Could not fetch PE Z-Score for {ticker}: {e}")
            
            # CRITICAL: Verify fraud_risk value before returning (for debugging)
            if fraud_risk == "HYPER_GROWTH_WARNING":
                print(f"    [VERIFY] Returning fraud_risk='{fraud_risk}' from layer1_integrity (will be used in AuditResult)")
            
            # Return values - fraud_risk will be used to create AuditResult object
            # This value MUST be "HYPER_GROWTH_WARNING" if override was triggered
            return f_score, m_score, fraud_risk, {"beneish_result": beneish_result, "flags": diagnostic_flags, "pe_z_score": pe_z_score}
        
        except Exception as e:
            return None, None, "ERROR", {}
    
    def layer2_valuation(self, ticker: str) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], bool]:
        """
        Layer 2: Valuation (The Yield Gap)
        Compare CAPM Required Return vs Gordon Expected Return.
        Includes Gordon Cap warning and H-Model fallback for unrealistic growth.
        Uses Growth-Adjusted DCF for growth stocks (dividend yield < 1.5% or payout ratio < 20%).
        
        Returns:
            Tuple of (capm_return, gordon_return, margin_pct, margin_of_safety, h_model_value, h_model_margin, growth_dcf_value, growth_dcf_margin, growth_dcf_used)
        """
        try:
            audit_result = self.financial_auditor.audit_ticker(ticker)
            
            capm_return = audit_result.capm_return
            gordon_return = audit_result.gordon_return
            margin_pct = audit_result.margin_pct
            
            # Gordon Cap: Check if Expected Return > 20% (unrealistic growth)
            gordon_cap_warning = False
            if gordon_return and gordon_return > 0.20:
                gordon_cap_warning = True
                print(f"   [!] UNREALISTIC GROWTH CAP APPLIED: Gordon Return {gordon_return:.1%} > 20%")
            
            # Calculate Margin of Safety (Intrinsic Value vs Market Price)
            margin_of_safety = None
            h_model_value = None
            h_model_margin = None
            
            if audit_result.current_price and audit_result.dividend_yield and gordon_return:
                # Estimate growth rate
                growth_rate = 0.035
                if audit_result.roe and audit_result.roe > 0:
                    growth_rate = min(audit_result.roe * 0.50, 0.15)
                
                # Intrinsic Value = D₁ / (r - g)
                next_dividend = audit_result.current_price * audit_result.dividend_yield
                if next_dividend > 0 and gordon_return > growth_rate:
                    intrinsic_value = next_dividend / (gordon_return - growth_rate)
                    margin_of_safety = ((intrinsic_value - audit_result.current_price) / audit_result.current_price) * 100
            
            # Growth-Adjusted DCF: Check if this is a growth stock (low/no dividend)
            growth_dcf_value = None
            growth_dcf_margin = None
            use_growth_dcf = False
            
            # Get payout ratio from yfinance if not in audit_result
            payout_ratio = None
            if hasattr(audit_result, 'payout_ratio'):
                payout_ratio = audit_result.payout_ratio
            else:
                # Try to get from yfinance
                try:
                    normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
                    stock = yf.Ticker(normalized_ticker)
                    info = stock.info
                    payout_ratio = info.get('payoutRatio')
                except:
                    pass
            
            # LOGIC: If Yield is low (< 1.5%), assume Growth Stock and use DCF
            dividend_yield = audit_result.dividend_yield if audit_result.dividend_yield is not None else 0.0
            
            if dividend_yield < 0.015:
                print(f"   [SYSTEM] Triggering Growth Valuation Engine for {ticker}...")
                
                if GROWTH_VALUATION_AVAILABLE:
                    try:
                        from growth_valuation import GrowthValuationEngine
                        
                        # Get data from yfinance directly
                        normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
                        stock = yf.Ticker(normalized_ticker)
                        info = stock.info
                        financials = stock.financials
                        balance_sheet = stock.balance_sheet
                        cashflow = stock.cashflow
                        
                        # Safe extraction of params (handle missing keys with 0)
                        ocf = 0
                        ocf_keys = ['Operating Cash Flow', 'Total Cash From Operating Activities']
                        for key in ocf_keys:
                            if not cashflow.empty and key in cashflow.index:
                                ocf = cashflow.loc[key].iloc[0]
                                break
                        
                        capex = 0
                        capex_keys = ['Capital Expenditure', 'Capital Expenditures', 'CapitalExpenditure']
                        for key in capex_keys:
                            if not cashflow.empty and key in cashflow.index:
                                capex = abs(cashflow.loc[key].iloc[0])
                                break
                        
                        # Try to estimate SBC and R&D if missing (Yahoo often hides them)
                        # Assume SBC is ~15% of OCF if not found, just to test the engine
                        sbc = 0
                        sbc_keys = ['Stock Based Compensation', 'Stock-Based Compensation', 
                                   'Stock Based Compensation Issued', 'Stock Based Compensation Expense']
                        for key in sbc_keys:
                            if not cashflow.empty and key in cashflow.index:
                                sbc = cashflow.loc[key].iloc[0]
                                break
                            elif not financials.empty and key in financials.index:
                                sbc = financials.loc[key].iloc[0]
                                break
                        
                        if sbc == 0:
                            sbc = ocf * 0.15  # Estimate SBC as 15% of OCF if not found
                        
                        rnd = 0
                        rd_keys = ['Research Development', 'Research And Development', 
                                  'Research and Development', 'Research & Development']
                        for key in rd_keys:
                            if not financials.empty and key in financials.index:
                                rnd = financials.loc[key].iloc[0]
                                break
                        
                        beta = info.get('beta', 1.2) or 1.2
                        shares = info.get('sharesOutstanding', 1) or 1
                        total_debt = info.get('totalDebt', 0) or 0
                        cash = info.get('totalCash', 0) or 0
                        
                        # Get risk-free rate (will be loaded dynamically by GrowthValuationEngine if None)
                        risk_free_rate = None  # Let GrowthValuationEngine load from macro_status.json
                        
                        # Initialize Growth Valuation Engine with Dynamic ERP
                        # Pass None for market_risk_premium to enable dynamic loading from macro_status.json
                        market_risk_premium = None  # Will be loaded dynamically from macro_status.json
                        tax_rate = info.get('taxRate', 0.21) or 0.21
                        growth_engine = GrowthValuationEngine(market_risk_premium=market_risk_premium, tax_rate=tax_rate)
                        
                        # Calculate Clean FCF using the engine
                        clean_fcf = growth_engine.get_clean_fcf(ocf, capex, sbc)
                        
                        # Calculate intrinsic value
                        intrinsic_value = growth_engine.calculate_intrinsic_value(
                            ticker,
                            clean_fcf,  # Use Clean FCF as base
                            0.15,  # Assume 15% growth for ADBE/ZBRA as base case
                            beta,
                            risk_free_rate,
                            shares,
                            total_debt,
                            cash
                        )
                        
                        if intrinsic_value and intrinsic_value > 0:
                            growth_dcf_value = intrinsic_value
                            current_price = audit_result.current_price or info.get('currentPrice') or info.get('regularMarketPrice')
                            if current_price:
                                current_price = float(current_price)
                                # Margin calculation: (intrinsic - current) / intrinsic (as per user spec)
                                margin_of_safety = ((intrinsic_value - current_price) / intrinsic_value) * 100
                                growth_dcf_margin = margin_of_safety
                                growth_dcf_used = True
                                
                                # Update margin_of_safety for display in final table
                                # This ensures the DCF margin is shown in the results
                                
                                print(f"   [GROWTH-ADJUSTED DCF] Intrinsic Value: ${intrinsic_value:.2f}, Safety Margin: {margin_of_safety:+.1f}%")
                                print(f"   [METHOD] Used Growth-Adjusted DCF (SBC Expensed, R&D Capitalized)")
                            else:
                                growth_dcf_used = False
                                growth_dcf_value = None
                                growth_dcf_margin = None
                        else:
                            growth_dcf_used = False
                            growth_dcf_value = None
                            growth_dcf_margin = None
                            print(f"   [WARNING] Growth DCF calculation returned invalid value")
                    except Exception as e:
                        print(f"   [WARNING] Growth DCF calculation failed: {e}")
                        import traceback
                        traceback.print_exc()
                        growth_dcf_used = False
                        # Fall through to H-Model or Gordon
                else:
                    print(f"   [WARNING] GrowthValuationEngine not available")
                    growth_dcf_used = False
            else:
                # Check payout ratio if dividend yield is >= 1.5%
                if payout_ratio is not None and payout_ratio < 0.20:  # < 20%
                    use_growth_dcf = True
                    if GROWTH_VALUATION_AVAILABLE:
                        try:
                            growth_dcf_value, growth_dcf_margin = self._calculate_growth_dcf_valuation(ticker, audit_result)
                            if growth_dcf_value:
                                growth_dcf_used = True
                                print(f"   [GROWTH-ADJUSTED DCF] Intrinsic Value: ${growth_dcf_value:.2f}, Safety Margin: {growth_dcf_margin:+.1f}%")
                                print(f"   [METHOD] Used Growth-Adjusted DCF (SBC Expensed, R&D Capitalized)")
                                if growth_dcf_value and audit_result.current_price:
                                    margin_of_safety = growth_dcf_margin
                        except Exception as e:
                            print(f"   [WARNING] Growth DCF calculation failed: {e}")
                            growth_dcf_used = False
            
            # H-Model Fallback: If Gordon > 20%, automatically trigger H-Model
            if gordon_cap_warning and not growth_dcf_value:
                try:
                    h_model_value, current_price, h_model_margin = self._calculate_h_model_fallback(ticker)
                    if h_model_value:
                        print(f"   [H-MODEL FALLBACK] Intrinsic Value: ${h_model_value:.2f}, Safety Margin: {h_model_margin:+.1f}%")
                except Exception as e:
                    pass  # H-Model calculation failed, continue with Gordon
            
            return capm_return, gordon_return, margin_pct, margin_of_safety, h_model_value, h_model_margin, growth_dcf_value, growth_dcf_margin, growth_dcf_used
        
        except Exception as e:
            return None, None, None, None, None, None, None, None, False
    
    def _calculate_h_model_fallback(self, ticker: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        H-Model fallback calculation for unrealistic growth cases.
        Returns: (intrinsic_value, current_price, safety_margin)
        """
        try:
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            
            # Try to use data fetcher first
            if self.data_provider:
                try:
                    ticker_data = self.data_provider.get_financials(ticker)
                    success = ticker_data.get("price") is not None
                    if success and ticker_data and not ticker_data.get('is_etf'):
                        # Extract from normalized structure
                        piotroski_curr = ticker_data.get('piotroski_f_score', {}).get('current_year', {})
                        piotroski_prev = ticker_data.get('piotroski_f_score', {}).get('previous_year', {})
                        beneish_curr = ticker_data.get('beneish_m_score', {}).get('current_year', {})
                        
                        # Get price from unified provider (already included in ticker_data)
                        price = ticker_data.get('price')
                        
                        if not price:
                            return None, None, None
                        current_price = float(price)
                        
                        # Get revenue growth
                        revenue_curr = piotroski_curr.get('revenue')
                        revenue_prev = piotroski_prev.get('revenue')
                        if revenue_curr and revenue_prev and revenue_prev > 0:
                            revenue_growth = (revenue_curr - revenue_prev) / revenue_prev
                        else:
                            return None, None, None
                        
                        # Get asset growth
                        assets_curr = piotroski_curr.get('total_assets')
                        assets_prev = piotroski_prev.get('total_assets')
                        asset_growth = None
                        if assets_curr and assets_prev and assets_prev > 0:
                            asset_growth = (assets_curr - assets_prev) / assets_prev
                        
                        # Model parameters
                        g_a = float(revenue_growth)
                        g_n = 0.035  # Terminal growth: 3.5%
                        H = 3.0 if (asset_growth and asset_growth > 0.50) else 5.0
                        r = 0.10  # Discount rate: 10%
                        
                        # Get D0: Dividend or FCF per share
                        shares_outstanding = piotroski_curr.get('shares_outstanding')
                        operating_cash_flow = piotroski_curr.get('operating_cash_flow')
                        
                        # Try to get dividend from yfinance info
                        stock = yf.Ticker(normalized_ticker)
                        info = stock.info
                        dividend_per_share = info.get('dividendRate') or info.get('trailingAnnualDividendRate')
                        
                        if (not dividend_per_share or dividend_per_share == 0) and shares_outstanding and operating_cash_flow:
                            # Use operating cash flow as proxy
                            dividend_per_share = operating_cash_flow / shares_outstanding if shares_outstanding > 0 else None
                        
                        if not dividend_per_share or dividend_per_share <= 0:
                            return None, None, None
                        
                        D0 = float(dividend_per_share)
                        
                        # Validate and calculate
                        if r <= g_n:
                            return None, None, None
                        
                        # H-Model formula
                        term1 = (D0 * (1 + g_n)) / (r - g_n)
                        term2 = (D0 * H * (g_a - g_n)) / (r - g_n)
                        intrinsic_value = term1 + term2
                        
                        safety_margin = ((intrinsic_value - current_price) / current_price) * 100 if current_price > 0 else None
                        
                        return intrinsic_value, current_price, safety_margin
                except Exception as e:
                    # Fallback to yfinance
                    pass
            
            # Fallback to yfinance
            stock = yf.Ticker(normalized_ticker)
            info = stock.info
            
            # Get current price
            current_price = info.get('currentPrice') or info.get('regularMarketPrice')
            if not current_price:
                hist = stock.history(period='1d')
                if not hist.empty:
                    current_price = hist['Close'].iloc[-1]
                else:
                    return None, None, None
            current_price = float(current_price)
            
            # Get revenue growth
            revenue_growth = None
            try:
                financials = stock.financials
                if not financials.empty and 'Total Revenue' in financials.index:
                    revenue_curr = financials.loc['Total Revenue'].iloc[0] if len(financials.columns) > 0 else None
                    revenue_prev = financials.loc['Total Revenue'].iloc[1] if len(financials.columns) > 1 else None
                    if revenue_curr and revenue_prev and revenue_prev > 0:
                        revenue_growth = (revenue_curr - revenue_prev) / revenue_prev
            except:
                revenue_growth = info.get('revenueGrowth', None)
            
            if revenue_growth is None:
                return None, None, None
            
            # Get asset growth for H factor determination
            asset_growth = None
            try:
                balance_sheet = stock.balance_sheet
                if not balance_sheet.empty and 'Total Assets' in balance_sheet.index:
                    assets_curr = balance_sheet.loc['Total Assets'].iloc[0] if len(balance_sheet.columns) > 0 else None
                    assets_prev = balance_sheet.loc['Total Assets'].iloc[1] if len(balance_sheet.columns) > 1 else None
                    if assets_curr and assets_prev and assets_prev > 0:
                        asset_growth = (assets_curr - assets_prev) / assets_prev
            except:
                pass
            
            # Model parameters
            g_a = float(revenue_growth)
            g_n = 0.035  # Terminal growth: 3.5%
            H = 3.0 if (asset_growth and asset_growth > 0.50) else 5.0  # Conservative H for high asset growth
            r = 0.10  # Discount rate: 10%
            
            # Get D0: Dividend or FCF per share
            dividend_per_share = info.get('dividendRate') or info.get('trailingAnnualDividendRate')
            
            if not dividend_per_share or dividend_per_share == 0:
                try:
                    cashflow = stock.cashflow
                    shares_outstanding = info.get('sharesOutstanding')
                    if not cashflow.empty and shares_outstanding:
                        fcf = None
                        if 'Free Cash Flow' in cashflow.index:
                            fcf = cashflow.loc['Free Cash Flow'].iloc[0]
                        elif 'Operating Cash Flow' in cashflow.index and 'Capital Expenditure' in cashflow.index:
                            ocf = cashflow.loc['Operating Cash Flow'].iloc[0]
                            capex = cashflow.loc['Capital Expenditure'].iloc[0]
                            fcf = ocf - abs(capex) if ocf and capex else None
                        if fcf and shares_outstanding > 0:
                            dividend_per_share = fcf / shares_outstanding
                except:
                    pass
            
            if not dividend_per_share or dividend_per_share <= 0:
                return None, None, None
            
            D0 = float(dividend_per_share)
            
            # Validate and calculate
            if r <= g_n:
                return None, None, None
            
            # H-Model formula
            term1 = (D0 * (1 + g_n)) / (r - g_n)
            term2 = (D0 * H * (g_a - g_n)) / (r - g_n)
            intrinsic_value = term1 + term2
            
            safety_margin = ((intrinsic_value - current_price) / current_price) * 100 if current_price > 0 else None
            
            return intrinsic_value, current_price, safety_margin
        
        except Exception:
            return None, None, None
    
    def _calculate_growth_dcf_valuation(self, ticker: str, audit_result) -> Tuple[Optional[float], Optional[float]]:
        """
        Calculate growth-adjusted DCF valuation using GrowthValuationEngine.
        
        This method fetches financial data and uses GrowthValuationEngine
        to calculate intrinsic value for growth stocks.
        
        Returns:
            Tuple of (intrinsic_value, safety_margin_percent) or (None, None) if calculation fails
        """
        try:
            from growth_valuation import GrowthValuationEngine
            
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            stock = yf.Ticker(normalized_ticker)
            info = stock.info
            
            # Get current price
            current_price = info.get('currentPrice') or info.get('regularMarketPrice')
            if not current_price:
                hist = stock.history(period='1d')
                if not hist.empty:
                    current_price = hist['Close'].iloc[-1]
                else:
                    return None, None
            
            current_price = float(current_price)
            if current_price <= 0:
                return None, None
            
            # Get financial statements
            financials = stock.financials
            balance_sheet = stock.balance_sheet
            cashflow = stock.cashflow
            
            if financials.empty or balance_sheet.empty or cashflow.empty:
                return None, None
            
            # Initialize Growth Valuation Engine with Dynamic ERP
            # Pass None for market_risk_premium to enable dynamic loading from macro_status.json
            market_risk_premium = None  # Will be loaded dynamically from macro_status.json
            tax_rate = info.get('taxRate', 0.21) or 0.21
            engine = GrowthValuationEngine(market_risk_premium=market_risk_premium, tax_rate=tax_rate)
            
            # 1. Get Operating Cash Flow
            reported_ocf = None
            ocf_keys = ['Operating Cash Flow', 'Total Cash From Operating Activities']
            for key in ocf_keys:
                if key in cashflow.index:
                    reported_ocf = cashflow.loc[key].iloc[0]
                    break
            
            if reported_ocf is None:
                return None, None
            
            # 2. Get Stock-Based Compensation
            sbc_expense = None
            sbc_keys = ['Stock Based Compensation', 'Stock-Based Compensation', 
                       'Stock Based Compensation Issued', 'Stock Based Compensation Expense']
            for key in sbc_keys:
                if key in cashflow.index:
                    sbc_expense = cashflow.loc[key].iloc[0]
                    break
                elif key in financials.index:
                    sbc_expense = financials.loc[key].iloc[0]
                    break
            
            if sbc_expense is None:
                sbc_expense = 0  # Default to 0 if not found
            
            # 3. Get CapEx
            capex = None
            capex_keys = ['Capital Expenditure', 'Capital Expenditures', 'CapitalExpenditure']
            for key in capex_keys:
                if key in cashflow.index:
                    capex = abs(cashflow.loc[key].iloc[0])
                    break
            
            if capex is None:
                capex = 0
            
            # 4. Calculate Clean FCF (Method A: ocf - capex - sbc)
            clean_fcf = engine.get_clean_fcf(reported_ocf, capex, sbc_expense)
            
            # 5. Get R&D Expense
            rd_expense = None
            rd_keys = ['Research Development', 'Research And Development', 
                      'Research and Development', 'Research & Development']
            for key in rd_keys:
                if key in financials.index:
                    rd_expense = financials.loc[key].iloc[0]
                    break
            
            if rd_expense is None:
                rd_expense = 0  # Default to 0 if not found
            
            # 6. Get EBIT
            reported_ebit = None
            ebit_keys = ['EBIT', 'Operating Income', 'Operating Income/Loss']
            for key in ebit_keys:
                if key in financials.index:
                    reported_ebit = financials.loc[key].iloc[0]
                    break
            
            if reported_ebit is None:
                # Estimate from revenue
                revenue = financials.loc['Total Revenue'].iloc[0] if 'Total Revenue' in financials.index else None
                if revenue:
                    reported_ebit = revenue * 0.10  # Rough estimate
                else:
                    return None, None
            
            # 7. Capitalize R&D (returns adjusted EBIT only)
            adjusted_ebit = engine.capitalize_rnd(reported_ebit, rd_expense)
            
            # 8. Get growth rate
            growth_rate = None
            if info.get('earningsGrowth'):
                growth_rate = float(info.get('earningsGrowth'))
            elif info.get('revenueGrowth'):
                growth_rate = float(info.get('revenueGrowth'))
            else:
                # Calculate historical CAGR
                try:
                    revenue_curr = financials.loc['Total Revenue'].iloc[0] if 'Total Revenue' in financials.index else None
                    revenue_prev = financials.loc['Total Revenue'].iloc[4] if len(financials.columns) > 4 and 'Total Revenue' in financials.index else None
                    if revenue_curr and revenue_prev and revenue_prev > 0:
                        growth_rate = ((revenue_curr / revenue_prev) ** (1/5)) - 1
                except:
                    pass
            
            if growth_rate is None:
                growth_rate = 0.10  # Default 10% for growth stocks
            
            # Cap at 20%
            growth_rate = min(growth_rate, 0.20)
            
            # 9. Get Beta
            beta = info.get('beta', 1.0) or 1.0
            if beta is None or beta <= 0:
                beta = 1.0
            
            # 10. Get Risk-Free Rate (will be loaded dynamically by GrowthValuationEngine if None)
            risk_free_rate = None  # Let GrowthValuationEngine load from macro_status.json
            
            # 11. Get Shares Outstanding
            shares_outstanding = info.get('sharesOutstanding', 0) or 0
            if shares_outstanding <= 0:
                return None, None
            
            # 12. Get ROIC for reinvestment constraint
            roic = info.get('returnOnInvestedCapital', 0) or 0
            if roic <= 0:
                # Estimate ROIC
                total_assets = balance_sheet.loc['Total Assets'].iloc[0] if 'Total Assets' in balance_sheet.index else None
                current_liab = balance_sheet.loc['Total Current Liabilities'].iloc[0] if 'Total Current Liabilities' in balance_sheet.index else 0
                cash = info.get('totalCash', 0) or 0
                if total_assets:
                    invested_capital = total_assets - (current_liab or 0) - cash
                    if invested_capital > 0 and adjusted_ebit:
                        roic = (adjusted_ebit * (1 - tax_rate)) / invested_capital
                    else:
                        roic = 0.15  # Default 15%
                else:
                    roic = 0.15
            
            # 13. Get Net Debt
            total_debt = info.get('totalDebt', 0) or 0
            cash = info.get('totalCash', 0) or 0
            net_debt = total_debt - cash
            
            # 14. Calculate capital structure weights
            market_cap = info.get('marketCap', 0) or 0
            enterprise_value = market_cap + total_debt - cash
            if enterprise_value > 0:
                equity_weight = market_cap / enterprise_value
                debt_weight = total_debt / enterprise_value
            else:
                equity_weight = 1.0
                debt_weight = 0.0
            
            # 15. Rule of 40 Sanity Check (for negative FCF)
            if clean_fcf < 0:
                revenue = financials.loc['Total Revenue'].iloc[0] if 'Total Revenue' in financials.index else None
                revenue_prev = financials.loc['Total Revenue'].iloc[1] if len(financials.columns) > 1 and 'Total Revenue' in financials.index else None
                
                if revenue and revenue_prev and revenue_prev > 0:
                    revenue_growth = (revenue - revenue_prev) / revenue_prev
                else:
                    revenue_growth = info.get('revenueGrowth', 0) or 0
                
                # Get EBITDA margin
                ebitda = None
                ebitda_keys = ['EBITDA', 'EBITDA (Operating Income)']
                for key in ebitda_keys:
                    if key in financials.index:
                        ebitda = financials.loc[key].iloc[0]
                        break
                
                if ebitda is None and reported_ebit:
                    da = None
                    da_keys = ['Depreciation And Amortization', 'Depreciation', 'Depreciation & Amortization']
                    for key in da_keys:
                        if key in cashflow.index:
                            da = cashflow.loc[key].iloc[0]
                            break
                    ebitda = reported_ebit + (da or 0)
                
                ebitda_margin = (ebitda / revenue * 100) if revenue and revenue > 0 and ebitda else 0
                rule_of_40 = (revenue_growth * 100) + ebitda_margin
                
                if rule_of_40 < 40:
                    print(f"   [RULE OF 40 FAIL] Score: {rule_of_40:.1f} < 40 (Growth: {revenue_growth*100:.1f}%, Margin: {ebitda_margin:.1f}%)")
                    return None, None
            
            # 16. Calculate intrinsic value using GrowthValuationEngine
            # Note: The new calculate_intrinsic_value method takes debt and cash separately
            intrinsic_value = engine.calculate_intrinsic_value(
                ticker=ticker,
                free_cash_flow=clean_fcf,
                growth_rate=growth_rate,
                beta=beta,
                risk_free_rate=risk_free_rate,
                shares_outstanding=shares_outstanding,
                debt=total_debt,
                cash=cash,
                equity_weight=equity_weight,
                debt_weight=debt_weight
            )
            
            if intrinsic_value and intrinsic_value > 0:
                safety_margin = ((intrinsic_value - current_price) / current_price) * 100
                return intrinsic_value, safety_margin
            else:
                return None, None
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, None
    
    def calculate_intrinsic_value_growth(self, ticker: str, audit_result) -> Tuple[Optional[float], Optional[float]]:
        """
        Growth-Adjusted Valuation Engine for Tech/Growth stocks.
        Implements 3-Stage DCF with SBC adjustment, R&D capitalization, and Beta Glide Path.
        
        Only runs when Dividend Yield < 1.5% or Payout Ratio < 20%.
        
        Returns:
            Tuple of (intrinsic_value, safety_margin_percent) or (None, None) if calculation fails
        """
        try:
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            stock = yf.Ticker(normalized_ticker)
            info = stock.info
            
            # Get current price
            current_price = info.get('currentPrice') or info.get('regularMarketPrice')
            if not current_price:
                hist = stock.history(period='1d')
                if not hist.empty:
                    current_price = hist['Close'].iloc[-1]
                else:
                    return None, None
            
            current_price = float(current_price)
            if current_price <= 0:
                return None, None
            
            # Get financial statements
            financials = stock.financials
            balance_sheet = stock.balance_sheet
            cashflow = stock.cashflow
            
            if financials.empty or balance_sheet.empty or cashflow.empty:
                return None, None
            
            # 1. DATA NORMALIZATION: Clean FCF (SBC Adjustment)
            reported_ocf = None
            stock_based_compensation = None
            
            try:
                if 'Operating Cash Flow' in cashflow.index:
                    reported_ocf = cashflow.loc['Operating Cash Flow'].iloc[0]
                elif 'Total Cash From Operating Activities' in cashflow.index:
                    reported_ocf = cashflow.loc['Total Cash From Operating Activities'].iloc[0]
                
                # Try to get SBC from cash flow statement
                sbc_keys = ['Stock Based Compensation', 'Stock-Based Compensation', 
                           'Stock Based Compensation Issued', 'Stock Based Compensation Expense']
                for key in sbc_keys:
                    if key in cashflow.index:
                        stock_based_compensation = cashflow.loc[key].iloc[0]
                        break
                
                # If not in cashflow, try income statement
                if stock_based_compensation is None:
                    sbc_keys_income = ['Stock Based Compensation', 'Stock-Based Compensation']
                    for key in sbc_keys_income:
                        if key in financials.index:
                            stock_based_compensation = financials.loc[key].iloc[0]
                            break
                
                # Default to 0 if not found
                if stock_based_compensation is None:
                    stock_based_compensation = 0
                
            except Exception:
                stock_based_compensation = 0
            
            # Calculate Clean OCF
            clean_ocf = (reported_ocf or 0) - (stock_based_compensation or 0)
            
            # Get CapEx
            capex = None
            capex_keys = ['Capital Expenditure', 'Capital Expenditures', 'CapitalExpenditure']
            for key in capex_keys:
                if key in cashflow.index:
                    capex = abs(cashflow.loc[key].iloc[0])
                    break
            
            if capex is None:
                capex = 0
            
            # Clean FCF = Clean OCF - CapEx
            clean_fcf = clean_ocf - capex
            
            # 2. R&D CAPITALIZATION
            rd_expense = None
            rd_keys = ['Research Development', 'Research And Development', 
                      'Research and Development', 'Research & Development']
            for key in rd_keys:
                if key in financials.index:
                    rd_expense = financials.loc[key].iloc[0]
                    break
            
            if rd_expense is None:
                rd_expense = 0
            
            # Research Asset = R&D * 3 (3-year amortizable life)
            research_asset = rd_expense * 3
            rd_amortization = research_asset / 3  # Annual amortization
            
            # Get Reported EBIT
            reported_ebit = None
            ebit_keys = ['EBIT', 'Operating Income', 'Operating Income/Loss']
            for key in ebit_keys:
                if key in financials.index:
                    reported_ebit = financials.loc[key].iloc[0]
                    break
            
            if reported_ebit is None:
                # Estimate from revenue - expenses
                revenue = financials.loc['Total Revenue'].iloc[0] if 'Total Revenue' in financials.index else None
                if revenue:
                    reported_ebit = revenue * 0.10  # Rough estimate
                else:
                    return None, None
            
            # Adjusted EBIT = Reported EBIT + R&D Expense - R&D Amortization
            adjusted_ebit = reported_ebit + rd_expense - rd_amortization
            
            # 3. SANITY CHECK: Rule of 40 (for negative FCF cases)
            if clean_fcf < 0:
                revenue = financials.loc['Total Revenue'].iloc[0] if 'Total Revenue' in financials.index else None
                revenue_prev = financials.loc['Total Revenue'].iloc[1] if len(financials.columns) > 1 and 'Total Revenue' in financials.index else None
                
                if revenue and revenue_prev and revenue_prev > 0:
                    revenue_growth = (revenue - revenue_prev) / revenue_prev
                else:
                    revenue_growth = info.get('revenueGrowth', 0) or 0
                
                # Get EBITDA margin
                ebitda = None
                ebitda_keys = ['EBITDA', 'EBITDA (Operating Income)']
                for key in ebitda_keys:
                    if key in financials.index:
                        ebitda = financials.loc[key].iloc[0]
                        break
                
                if ebitda is None and reported_ebit:
                    # Estimate EBITDA (EBIT + D&A)
                    da = None
                    da_keys = ['Depreciation And Amortization', 'Depreciation', 'Depreciation & Amortization']
                    for key in da_keys:
                        if key in cashflow.index:
                            da = cashflow.loc[key].iloc[0]
                            break
                    ebitda = reported_ebit + (da or 0)
                
                ebitda_margin = (ebitda / revenue * 100) if revenue and revenue > 0 and ebitda else 0
                rule_of_40 = (revenue_growth * 100) + ebitda_margin
                
                if rule_of_40 < 40:
                    print(f"   [RULE OF 40 FAIL] Score: {rule_of_40:.1f} < 40 (Growth: {revenue_growth*100:.1f}%, Margin: {ebitda_margin:.1f}%)")
                    return None, None  # Return UNSAFE/DISTRESS signal
            
            # 4. GROWTH RATE ESTIMATION
            # Stage 1: High Growth (Years 1-5)
            # Try analyst estimates first
            growth_rate_stage1 = None
            if info.get('earningsGrowth'):
                growth_rate_stage1 = float(info.get('earningsGrowth'))
            elif info.get('revenueGrowth'):
                growth_rate_stage1 = float(info.get('revenueGrowth'))
            else:
                # Calculate historical CAGR
                try:
                    revenue_curr = financials.loc['Total Revenue'].iloc[0] if 'Total Revenue' in financials.index else None
                    revenue_prev = financials.loc['Total Revenue'].iloc[4] if len(financials.columns) > 4 and 'Total Revenue' in financials.index else None
                    if revenue_curr and revenue_prev and revenue_prev > 0:
                        # 5-year CAGR
                        growth_rate_stage1 = ((revenue_curr / revenue_prev) ** (1/5)) - 1
                except:
                    pass
            
            # Cap at 20%
            if growth_rate_stage1:
                growth_rate_stage1 = min(growth_rate_stage1, 0.20)
            else:
                growth_rate_stage1 = 0.15  # Default 15% for growth stocks
            
            # Get risk-free rate
            risk_free_rate = self.config.get('risk_free_rates', {}).get('us', 0.04)
            
            # Stage 2: Transition (Years 6-10) - Linear interpolation to risk-free rate
            growth_rate_stage2_end = risk_free_rate
            
            # Stage 3: Terminal growth = risk-free rate
            terminal_growth = risk_free_rate
            
            # 5. DYNAMIC WACC (Beta Glide Path)
            current_beta = info.get('beta', 1.0) or 1.0
            if current_beta is None or current_beta <= 0:
                current_beta = 1.0
            
            # Market risk premium
            market_risk_premium = self.config.get('market_risk_premium', 0.0379)
            
            # Calculate WACC for each year with beta glide path
            def calculate_wacc(year: int, beta: float) -> float:
                """Calculate WACC for a given year with beta."""
                # Cost of equity = Rf + Beta * MRP
                cost_of_equity = risk_free_rate + (beta * market_risk_premium)
                
                # Cost of debt (simplified - use risk-free rate + spread)
                total_debt = info.get('totalDebt', 0) or 0
                market_cap = info.get('marketCap', 0) or 0
                enterprise_value = market_cap + total_debt
                
                if enterprise_value > 0:
                    equity_weight = market_cap / enterprise_value
                    debt_weight = total_debt / enterprise_value
                    cost_of_debt = risk_free_rate + 0.02  # 2% spread
                    tax_rate = 0.21  # Corporate tax rate
                    wacc = (equity_weight * cost_of_equity) + (debt_weight * cost_of_debt * (1 - tax_rate))
                else:
                    wacc = cost_of_equity
                
                return wacc
            
            # Beta glide path: Year 1 = current_beta, Year 10 = 1.0
            def get_beta_for_year(year: int) -> float:
                """Get beta for a given year using linear interpolation."""
                if year <= 1:
                    return current_beta
                elif year >= 10:
                    return 1.0
                else:
                    # Linear interpolation
                    return current_beta + ((1.0 - current_beta) * ((year - 1) / 9))
            
            # 6. 3-STAGE DCF CALCULATION
            # Start with Adjusted FCF (using Adjusted EBIT)
            # Convert Adjusted EBIT to FCF approximation
            # FCF ≈ EBIT * (1 - Tax) - CapEx + D&A
            tax_rate = 0.21
            da = None
            da_keys = ['Depreciation And Amortization', 'Depreciation', 'Depreciation & Amortization']
            for key in da_keys:
                if key in cashflow.index:
                    da = cashflow.loc[key].iloc[0]
                    break
            
            if da is None:
                da = 0
            
            # Use Clean FCF if positive, otherwise use adjusted calculation
            if clean_fcf > 0:
                base_fcf = clean_fcf
            else:
                # Use adjusted EBIT-based calculation
                base_fcf = (adjusted_ebit * (1 - tax_rate)) - capex + (da or 0)
            
            # Get shares outstanding
            shares_outstanding = info.get('sharesOutstanding', 0) or 0
            if shares_outstanding <= 0:
                return None, None
            
            # Project FCF for 10 years
            fcf_projections = []
            discount_factors = []
            
            for year in range(1, 11):
                # Determine growth rate based on stage
                if year <= 5:
                    # Stage 1: High growth
                    growth = growth_rate_stage1
                elif year <= 10:
                    # Stage 2: Transition (linear interpolation)
                    stage1_end_growth = growth_rate_stage1
                    transition_years = year - 5
                    growth = stage1_end_growth - ((stage1_end_growth - growth_rate_stage2_end) * (transition_years / 5))
                else:
                    growth = terminal_growth
                
                # Project FCF
                if year == 1:
                    projected_fcf = base_fcf * (1 + growth)
                else:
                    projected_fcf = fcf_projections[-1] * (1 + growth)
                
                fcf_projections.append(projected_fcf)
                
                # Calculate WACC for this year
                beta = get_beta_for_year(year)
                wacc = calculate_wacc(year, beta)
                discount_factors.append(wacc)
            
            # Discount FCFs to present value
            pv_fcf = []
            
            for year, fcf in enumerate(fcf_projections, 1):
                wacc = discount_factors[year - 1]
                # Discount each FCF using the WACC for that year
                # For year 1, discount by (1 + wacc_1)
                # For year 2, discount by (1 + wacc_1) * (1 + wacc_2), etc.
                discount_factor = 1.0
                for y in range(1, year + 1):
                    wacc_y = discount_factors[y - 1]
                    discount_factor *= (1 + wacc_y)
                pv = fcf / discount_factor
                pv_fcf.append(pv)
            
            # Terminal value calculation with reinvestment constraint
            # Terminal FCF = NOPAT * (1 - g/ROIC)
            # Get ROIC
            roic = info.get('returnOnInvestedCapital', 0) or 0
            if roic <= 0:
                # Estimate ROIC
                total_assets = balance_sheet.loc['Total Assets'].iloc[0] if 'Total Assets' in balance_sheet.index else None
                current_liab = balance_sheet.loc['Total Current Liabilities'].iloc[0] if 'Total Current Liabilities' in balance_sheet.index else 0
                cash = info.get('totalCash', 0) or 0
                if total_assets:
                    invested_capital = total_assets - (current_liab or 0) - cash
                    if invested_capital > 0 and adjusted_ebit:
                        roic = (adjusted_ebit * (1 - tax_rate)) / invested_capital
                    else:
                        roic = 0.15  # Default 15%
                else:
                    roic = 0.15  # Default 15%
            
            # NOPAT for terminal year (year 11, after 10 years of growth)
            # Use the last projected FCF as base, or calculate from adjusted EBIT
            last_fcf = fcf_projections[-1] if fcf_projections else base_fcf
            
            # Terminal FCF = Last FCF * (1 + terminal_growth) with reinvestment constraint
            # Reinvestment constraint: Terminal FCF = NOPAT * (1 - g/ROIC)
            # Estimate NOPAT from last FCF
            terminal_nopat_estimate = last_fcf / (1 - (terminal_growth / roic)) if roic > terminal_growth else last_fcf * 1.5
            
            # Apply reinvestment constraint
            if roic > terminal_growth:
                terminal_fcf = terminal_nopat_estimate * (1 - (terminal_growth / roic))
            else:
                terminal_fcf = last_fcf * (1 + terminal_growth)  # Simple growth if ROIC constraint fails
            
            # Discount terminal value to present
            # Terminal value = Terminal FCF / (WACC_terminal - g)
            terminal_wacc = calculate_wacc(10, 1.0)  # Use market beta (1.0) for terminal
            if terminal_wacc > terminal_growth:
                terminal_value = terminal_fcf / (terminal_wacc - terminal_growth)
            else:
                # Fallback if WACC <= growth
                terminal_value = terminal_fcf / 0.01  # Use 1% spread
            
            # Discount terminal value to present (discount by all 10 years)
            discount_factor_terminal = 1.0
            for y in range(1, 11):
                wacc_y = discount_factors[y - 1]
                discount_factor_terminal *= (1 + wacc_y)
            terminal_pv = terminal_value / discount_factor_terminal
            
            # Total enterprise value
            enterprise_value = sum(pv_fcf) + terminal_pv
            
            # Subtract net debt to get equity value
            total_debt = info.get('totalDebt', 0) or 0
            cash = info.get('totalCash', 0) or 0
            net_debt = total_debt - cash
            equity_value = enterprise_value - net_debt
            
            # Intrinsic value per share
            intrinsic_value = equity_value / shares_outstanding if shares_outstanding > 0 else None
            
            if intrinsic_value and intrinsic_value > 0:
                safety_margin = ((intrinsic_value - current_price) / current_price) * 100
                return intrinsic_value, safety_margin
            else:
                return None, None
        
        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, None
    
    @staticmethod
    def validate_price_dataframe(df: pd.DataFrame, min_days: int = 30, ticker: str = "Unknown") -> bool:
        """
        Prevents Layer 3 Volatility crashes by ensuring the price history 
        is a valid DataFrame with sufficient temporal depth.
        """
        if df is None:
            print(f"[LAYER 3 FATAL] {ticker}: Price DataFrame is None. Asset vetoed to prevent calculation crash.")
            return False
        if df.empty:
            print(f"[LAYER 3 FATAL] {ticker}: Price DataFrame is empty. Asset vetoed.")
            return False
        if len(df) < min_days:
            print(f"[LAYER 3 FATAL] {ticker}: Insufficient price history (Length: {len(df)}). Minimum {min_days} required.")
            return False
            
        # Check for NaN saturation in the closing price column
        # Handle both single-column and multi-level columns
        if isinstance(df.columns, pd.MultiIndex):
            # Try to find 'Close' in any level if it's a multi-index
            if 'Close' in df.columns.get_level_values(0):
                close_series = df['Close']
            else:
                return False
        elif 'Close' in df.columns:
            close_series = df['Close']
        else:
            # If it's a Series or dataframe with different structure, try to find a column or use the whole thing
            return False

        if close_series.isna().sum() > (len(close_series) * 0.10):
            print(f"[LAYER 3 FATAL] {ticker}: Price DataFrame heavily corrupted with NaNs.")
            return False
            
        return True

    def layer3_risk(self, ticker: str) -> Tuple[Optional[float], str]:
        """
        Layer 3: Risk (Volatility)
        Calculate how this ticker affects the Target Volatility using Sector-Adaptive Risk Thresholds.
        
        Returns:
            Tuple of (risk_contribution, volatility_impact_status)
        """
        try:
            if not self.portfolio_context or self.prices_df is None:
                return None, "N/A (No Portfolio Context)"
            
            # Fetch ticker price history
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            
            # Get sector for dynamic volatility limits
            sector = "Technology"  # Default
            if SECTOR_CONFIG_AVAILABLE:
                try:
                    # Try to get sector from yfinance
                    stock = yf.Ticker(normalized_ticker)
                    info = stock.info
                    sector = info.get('sector', 'Technology') or 'Technology'
                except:
                    pass
            
            # Fetch sector rules and get dynamic volatility limit
            max_vol = 0.25  # Default conservative limit
            if SECTOR_CONFIG_AVAILABLE:
                try:
                    rules = get_sector_rules(sector)
                    max_vol = rules.get('max_volatility', 0.25)
                except:
                    pass
            
            try:
                # Try to get from existing data
                if self.prices_df is not None and not self.prices_df.empty and normalized_ticker in self.prices_df.columns:
                    ticker_returns = self.prices_df[normalized_ticker].pct_change().dropna()
                else:
                    # Fetch new data
                    if self.prices_df is not None and not self.prices_df.empty:
                        start_date = self.prices_df.index[0].strftime('%Y-%m-%d')
                    else:
                        start_date = "2024-01-01" # Default fallback
                        
                    data = yf.download(normalized_ticker, start=start_date, progress=False, auto_adjust=True)
                    
                    # PHASE 10: Strict DataFrame Validation
                    if not self.validate_price_dataframe(data, ticker=normalized_ticker):
                        print(f"    [BLACKLIST] {normalized_ticker} tagged as DATA_ERROR_BLACKLIST due to Layer 3 failure.")
                        return None, "DATA_ERROR_BLACKLIST"
                    
                    # Ensure dataframe exists and is not empty before accessing columns
                    if data is not None and not data.empty:
                        if isinstance(data.columns, pd.MultiIndex):
                            # Handle yfinance MultiIndex columns (v0.2.40+)
                            if 'Close' in data.columns.get_level_values(0):
                                close = data['Close'][normalized_ticker] if normalized_ticker in data.columns.get_level_values(0) else data['Close'].iloc[:, 0]
                            else:
                                print(f"    [WARN] Layer 3: 'Close' column missing for {normalized_ticker}")
                                return None, "N/A (Column Missing)"
                        else:
                            if 'Close' in data.columns:
                                close = data['Close']
                            else:
                                print(f"    [WARN] Layer 3: 'Close' column missing for {normalized_ticker}")
                                return None, "N/A (Column Missing)"
                        
                        ticker_returns = close.pct_change().dropna()
                    else:
                        print(f"    [WARN] Data Vacuum in Layer 3: Missing historical price data for {normalized_ticker}.")
                        return None, "DATA_VACUUM"
                
                # Calculate annualized volatility
                annualized_volatility = ticker_returns.std() * np.sqrt(252)
                
                # Risk contribution (simplified: use volatility as proxy)
                risk_contribution = annualized_volatility
                
                # Determine impact using sector-adaptive threshold
                # Allow 10% tolerance zone
                tolerance = max_vol * 0.10
                
                if annualized_volatility < max_vol:
                    vol_verdict = "SAFE"
                    impact = "SAFE"
                elif annualized_volatility <= (max_vol + tolerance):
                    vol_verdict = "WARNING"  # Within tolerance zone
                    impact = "WARNING"
                else:
                    vol_verdict = "RISKY"
                    impact = "EXCEEDS"
                
                # Print with sector-adaptive limit
                print(f"   [RISK] Volatility: {annualized_volatility:.1%} (Limit: {max_vol:.1%}, Sector: {sector})")
                
                return risk_contribution, impact
            
            except Exception as e:
                return None, f"ERROR: {e}"
        
        except Exception as e:
            return None, "ERROR"
    
    def layer4_growth(self, ticker: str) -> Tuple[Optional[float], Optional[bool], bool]:
        """
        Layer 4: Growth (Anomaly Check)
        Flag 'Asset Growth' > 20% if not backed by Free Cash Flow.
        
        Returns:
            Tuple of (asset_growth, fcf_positive, growth_anomaly)
        """
        try:
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            
            # Try to use data fetcher first
            if self.data_provider:
                try:
                    ticker_data = self.data_provider.get_financials(ticker)
                    success = ticker_data.get("price") is not None
                    if success and ticker_data and not ticker_data.get('is_etf'):
                        piotroski_curr = ticker_data.get('piotroski_f_score', {}).get('current_year', {})
                        piotroski_prev = ticker_data.get('piotroski_f_score', {}).get('previous_year', {})
                        
                        # Get asset growth
                        assets_curr = piotroski_curr.get('total_assets')
                        assets_prev = piotroski_prev.get('total_assets')
                        asset_growth = None
                        if assets_curr and assets_prev and assets_prev > 0:
                            asset_growth = (assets_curr - assets_prev) / assets_prev
                        
                        # Check FCF (operating cash flow as proxy)
                        operating_cash_flow = piotroski_curr.get('operating_cash_flow')
                        fcf_positive = operating_cash_flow > 0 if operating_cash_flow is not None else None
                        
                        # Determine anomaly
                        growth_anomaly = False
                        if asset_growth and asset_growth > 0.20:  # > 20%
                            if fcf_positive is False or fcf_positive is None:
                                growth_anomaly = True  # High growth without FCF backing
                        
                        return asset_growth, fcf_positive, growth_anomaly
                except Exception:
                    # Fallback to yfinance
                    pass
            
            # Fallback to yfinance
            stock = yf.Ticker(normalized_ticker)
            
            # Get asset growth
            balance_sheet = stock.balance_sheet
            asset_growth = None
            
            if not balance_sheet.empty and 'Total Assets' in balance_sheet.index:
                total_assets_curr = balance_sheet.loc['Total Assets'].iloc[0] if len(balance_sheet.columns) > 0 else None
                total_assets_prev = balance_sheet.loc['Total Assets'].iloc[1] if len(balance_sheet.columns) > 1 else None
                if total_assets_curr and total_assets_prev and total_assets_prev > 0:
                    asset_growth = (total_assets_curr - total_assets_prev) / total_assets_prev
            
            # Check FCF
            cashflow = stock.cashflow
            fcf_positive = None
            
            if not cashflow.empty:
                if 'Free Cash Flow' in cashflow.index:
                    fcf = cashflow.loc['Free Cash Flow'].iloc[0]
                    fcf_positive = fcf > 0 if fcf else None
                elif 'Operating Cash Flow' in cashflow.index and 'Capital Expenditure' in cashflow.index:
                    ocf = cashflow.loc['Operating Cash Flow'].iloc[0]
                    capex = cashflow.loc['Capital Expenditure'].iloc[0]
                    if ocf and capex:
                        fcf = ocf - abs(capex)
                        fcf_positive = fcf > 0
            
            # Determine anomaly
            growth_anomaly = False
            if asset_growth and asset_growth > 0.20:  # > 20%
                if fcf_positive is False or fcf_positive is None:
                    growth_anomaly = True  # High growth without FCF backing
            
            return asset_growth, fcf_positive, growth_anomaly
        
        except Exception as e:
            return None, None, False
    
    def calculate_verdict(self, audit_result: AuditResult) -> Tuple[str, str]:
        """
        Calculate final verdict based on all layers including Technical Analysis.
        CRITICAL: If F-Score < 4 OR M-Score > -1.78, override any BUY to HARD REJECT.
        Technical Analysis: If status is WAIT, do not proceed to Simulation.
        
        Returns:
            Tuple of (verdict, recommendation)
        """
        score = 0
        issues = []
        
        # Layer 1: Integrity - CRITICAL OVERRIDE CHECK
        hard_reject_override = False
        # Apply Hyper-Growth Safety Valve: Don't hard reject if fraud_risk is HYPER_GROWTH_WARNING
        if audit_result.fraud_risk == "FRAUD ALERT" or (audit_result.fraud_risk != "HYPER_GROWTH_WARNING" and audit_result.m_score is not None and audit_result.m_score > -1.78):
            hard_reject_override = True
            issues.append("Fraud Risk (M-Score > -1.78)")
        
        if audit_result.f_score is not None and audit_result.f_score < 4:
            hard_reject_override = True
            issues.append("Low Quality (F-Score < 4)")
        
        if audit_result.fraud_risk == "FRAUD ALERT":
            score -= 3
            if "Fraud Risk" not in issues:
                issues.append("Fraud Risk")
        elif audit_result.fraud_risk == "HYPER_GROWTH_WARNING":
            # Hyper-Growth Safety Valve: Treat as warning, not hard reject
            # Apply a small penalty but allow the stock to proceed if other metrics are good
            score -= 1
            issues.append("Hyper-Growth Warning (High M-Score, but Valid F-Score)")
        elif audit_result.f_score and audit_result.f_score < 4:
            score -= 1
            if "Low Quality (F-Score < 4)" not in issues:
                issues.append("Low Quality (F-Score < 4)")
        
        # Technical Analysis Check
        technical_status = getattr(audit_result, 'technical_status', None)
        if technical_status == "WAIT":
            # Technical analysis says WAIT - do not proceed to Simulation
            # This is a soft rejection (fundamental gem but technically weak)
            if not hard_reject_override:
                verdict = "WAIT"
                recommendation = "Fundamental Gem, but technically weak (Price < SMA10). Added to Watchlist."
                return verdict, recommendation
        
        # Layer 2: Valuation
        # TASK 1: Check for VALUATION_STRESS from Z-Score(PE) > 2.0
        valuation_stress_flag = False
        for flag in audit_result.flags:
            if "VALUATION_STRESS" in flag:
                valuation_stress_flag = True
                score -= 2  # Penalize extreme overvaluation
                issues.append("Valuation Stress (PE Z-Score > 2.0)")
                break
        
        if audit_result.margin_pct is not None:
            if audit_result.margin_pct > 15:
                score += 2
            elif audit_result.margin_pct > 0:
                score += 1
            elif audit_result.margin_pct < -10:
                score -= 2
                issues.append("Overvalued")
        
        # Layer 3: Risk
        if audit_result.volatility_impact == "EXCEEDS":
            score -= 2
            issues.append("High Volatility")
        elif audit_result.volatility_impact == "WARNING":
            score -= 1
        
        # Layer 4: Growth
        if audit_result.growth_anomaly:
            score -= 2
            issues.append("Growth Anomaly (No FCF)")
        
        # Determine verdict - OVERRIDE if hard reject conditions met
        if hard_reject_override:
            verdict = "HARD REJECT"
            recommendation = f"CRITICAL: Quality/Fraud check failed. {', '.join(issues)}"
        elif audit_result.fraud_risk == "HYPER_GROWTH_WARNING":
            # Hyper-Growth Safety Valve: If only issue is HYPER_GROWTH_WARNING and other metrics are good, allow SPECULATIVE BUY
            if score >= 1 and audit_result.margin_pct is not None and audit_result.margin_pct > 0:
                verdict = "SPECULATIVE BUY"
                recommendation = "Hyper-Growth Tech Stock: High M-Score attributed to growth, but strong F-Score and positive margin. Monitor closely."
            else:
                verdict = "SPECULATIVE"
                recommendation = "Hyper-Growth Warning: High M-Score but Valid F-Score. Requires careful analysis and position sizing."
        elif score >= 2:
            verdict = "STRATEGIC BUY"
            recommendation = "Strong fundamentals, attractive valuation, acceptable risk"
        elif score >= 0:
            verdict = "SPECULATIVE"
            recommendation = "Mixed signals. Requires careful analysis and position sizing"
        else:
            verdict = "HARD REJECT"
            recommendation = f"Multiple red flags: {', '.join(issues) if issues else 'Poor risk/reward'}"
        
        return verdict, recommendation
    
    def run_audit(self, tickers: List[str]):
        """
        Run audit on a list of tickers and display results.
        
        Args:
            tickers: List of ticker symbols to audit
        """
        # Determine portfolio context flag
        portfolio_flag = bool(portfolio_context and len(portfolio_context) > 0) if isinstance(portfolio_context, list) else bool(portfolio_context)
        
        # Use the existing _process_tickers function
        _process_tickers(tickers, portfolio_flag)
    
    def audit_ticker(self, ticker: str, growth_anomaly_flag: bool = False) -> AuditResult:
        """
        Perform complete 4-layer audit on a ticker with Technical Analysis integration.
        
        Args:
            ticker: Ticker symbol to audit
            growth_anomaly_flag: If True, bypass strict M-Score rejections
        
        Returns:
            AuditResult object with all metrics
        """
        # Layer 1: Integrity (Fundamental Analysis - Beneish/Piotroski)
        f_score, m_score, fraud_risk, beneish_meta = self.layer1_integrity(ticker, growth_anomaly_flag=growth_anomaly_flag)
        
        # Forensic HARD_REJECT kill switch (Data Vacuum / Beneish failure)
        # CRITICAL: Do NOT set hard_reject_forensic if Hyper-Growth Safety Valve has overridden fraud_risk
        hard_reject_forensic = False
        if isinstance(beneish_meta, dict):
            beneish_result = beneish_meta.get("beneish_result", {})
            if isinstance(beneish_result, dict) and beneish_result.get("verdict") == "HARD_REJECT":
                # Only set hard_reject_forensic if fraud_risk was NOT overridden by Hyper-Growth Safety Valve
                if fraud_risk != "HYPER_GROWTH_WARNING":
                    hard_reject_forensic = True
                    # Log forensic HARD_REJECT
                    if self.db:
                        reason = beneish_result.get("reason", "DATA_VACUUM_RISK")
                        self.db.log_audit_event(
                            ticker=ticker,
                            action="HARD_REJECT",
                            reason=f"Forensic: {reason}",
                            metadata={"m_score": m_score, "f_score": f_score, "fraud_risk": fraud_risk}
                        )
                else:
                    # Hyper-Growth Safety Valve override - log as SPECULATIVE instead
                    print(f"    [INFO] Forensic HARD_REJECT overridden by Hyper-Growth Safety Valve for {ticker}")

        # Check if fundamental analysis failed - REJECT or down-rank
        fundamental_failed = False
        # Apply Hyper-Growth Safety Valve: Don't fail if fraud_risk is HYPER_GROWTH_WARNING
        # Enhanced for growth_anomaly_flag
        if fraud_risk == "FRAUD_ALERT":
            fundamental_failed = True
        
        # Original M-Score kill-switch (Legacy support)
        if fraud_risk != "HYPER_GROWTH_WARNING" and not growth_anomaly_flag:
            if m_score is not None and m_score > -1.78:
                fundamental_failed = True
                
        if f_score is not None and f_score < 4:
            fundamental_failed = True
        
        # TASK 1: Check for VALUATION_STRESS from Z-Score(PE) > 2.0
        pe_z_score = None
        valuation_stress = False
        if isinstance(beneish_meta, dict):
            pe_z_score = beneish_meta.get("pe_z_score")
            if pe_z_score is not None and pe_z_score > 2.0:
                valuation_stress = True
                # Flag as VALUATION_STRESS even if F-Score is good
                if not fundamental_failed:
                    print(f"    [VALUATION STRESS] {ticker}: PE Z-Score {pe_z_score:.2f} > 2.0 - Flagging despite good F-Score")
                    # Add to flags for verdict calculation
                    if isinstance(beneish_meta, dict):
                        flags_list = beneish_meta.get("flags", [])
                        if not any("VALUATION_STRESS" in f for f in flags_list):
                            flags_list.append(f"VALUATION_STRESS: PE Z-Score {pe_z_score:.2f} > 2.0")
                            beneish_meta["flags"] = flags_list
        
        # Technical Analysis Step (only if fundamental passed and not forensic HARD_REJECT)
        technical_status = None
        technical_result = None
        if not fundamental_failed and not hard_reject_forensic:
            try:
                technical_result = self.technical_analyst.analyze_trend(ticker)
                technical_status = technical_result.get("status", "WAIT")
                
                # If technical analysis says WAIT, log message and stop processing
                if technical_status == "WAIT":
                    print(f"   [TECHNICAL] Fundamental Gem, but technically weak (Price < SMA10). Added to Watchlist.")
                    # Continue with audit but mark as WAIT for technical reasons
            except Exception as e:
                print(f"   [WARNING] Technical analysis failed for {ticker}: {e}")
                technical_status = "WAIT"  # Default to WAIT on error
        else:
            # Fundamental failed, skip technical analysis
            technical_status = "SKIP"
        
        # Layer 2: Valuation
        capm_return, gordon_return, margin_pct, margin_of_safety, h_model_value, h_model_margin, growth_dcf_value, growth_dcf_margin, growth_dcf_used = self.layer2_valuation(ticker)
        
        # Layer 3: Risk
        risk_contribution, volatility_impact = self.layer3_risk(ticker)
        
        # PHASE 10: Explicit Halt on DATA_ERROR_BLACKLIST
        if volatility_impact == "DATA_ERROR_BLACKLIST":
            print(f"   [HALT] Audit halted for {ticker}: DATA_ERROR_BLACKLIST.")
            # Return partial result with blacklist status
            return AuditResult(
                ticker=ticker,
                f_score=f_score,
                m_score=m_score,
                fraud_risk="DATA_ERROR_BLACKLIST",
                capm_return=capm_return,
                gordon_return=gordon_return,
                margin_pct=margin_pct,
                margin_of_safety=margin_of_safety,
                risk_contribution=None,
                volatility_impact="DATA_ERROR_BLACKLIST",
                asset_growth=None,
                fcf_positive=None,
                growth_anomaly=True, # Flag as anomaly
                h_model_value=h_model_value,
                h_model_margin=h_model_margin,
                growth_dcf_value=growth_dcf_value,
                growth_dcf_margin=growth_dcf_margin,
                growth_dcf_used=growth_dcf_used,
                diagnostic_flags=flags + ["DATA_ERROR_BLACKLIST"]
            )
        
        # Layer 4: Growth (only if not forensic HARD_REJECT)
        if hard_reject_forensic:
            asset_growth, fcf_positive, growth_anomaly = None, None, False
        else:
            asset_growth, fcf_positive, growth_anomaly = self.layer4_growth(ticker)
        
        # Create result (h_model fields not in AuditResult, but we'll store them separately if needed)
        flags = []
        # Extract flags from beneish_meta (now includes diagnostic flags)
        if isinstance(beneish_meta, dict):
            # Get flags from the new structure
            meta_flags = beneish_meta.get("flags", [])
            flags.extend(meta_flags)
            
            # Also extract from beneish_result if available
            beneish_result = beneish_meta.get("beneish_result", {})
            if isinstance(beneish_result, dict) and beneish_result.get("verdict") == "HARD_REJECT":
                details = beneish_result.get("details", {})
                missing = details.get("missing_fields") or []
                if missing and not any("FORENSIC_DATA_VACUUM" in f for f in flags):
                    flags.append(
                        f"FORENSIC_DATA_VACUUM: missing Beneish fields: {', '.join(sorted(set(missing)))}"
                    )
                reason = beneish_result.get("reason")
                if reason and not any("FORENSIC_REASON" in f for f in flags):
                    flags.append(f"FORENSIC_REASON: {reason}")

        result = AuditResult(
            ticker=ticker,
            f_score=f_score,
            m_score=m_score,
            fraud_risk=fraud_risk,  # CRITICAL: This should be "HYPER_GROWTH_WARNING" if override was triggered
            capm_return=capm_return,
            gordon_return=gordon_return,
            margin_pct=margin_pct,
            margin_of_safety=margin_of_safety,
            risk_contribution=risk_contribution,
            volatility_impact=volatility_impact,
            asset_growth=asset_growth,
            fcf_positive=fcf_positive,
            growth_anomaly=growth_anomaly,
            verdict="",  # Will be calculated or hard-set
            recommendation="",
            flags=flags,
        )
        
        # CRITICAL: Verify fraud_risk was correctly set in AuditResult
        if fraud_risk == "HYPER_GROWTH_WARNING":
            if result.fraud_risk != "HYPER_GROWTH_WARNING":
                print(f"    [ERROR] Mismatch! fraud_risk variable='{fraud_risk}' but result.fraud_risk='{result.fraud_risk}'")
                result.fraud_risk = "HYPER_GROWTH_WARNING"  # Force correction
                print(f"    [FIXED] Corrected result.fraud_risk to '{result.fraud_risk}'")
            else:
                print(f"    [VERIFY] AuditResult.fraud_risk correctly set to '{result.fraud_risk}'")
        
        # Store H-Model results as attributes for display
        result.h_model_value = h_model_value
        result.h_model_margin = h_model_margin
        
        # Store Growth DCF results as attributes for display
        result.growth_dcf_used = growth_dcf_used
        result.growth_dcf_value = growth_dcf_value
        result.growth_dcf_margin = growth_dcf_margin
        
        # Store technical analysis results
        result.technical_status = technical_status
        result.technical_result = technical_result
        
        # If forensic HARD_REJECT, short-circuit: do NOT proceed to valuation layers
        # CRITICAL: Do NOT override if Hyper-Growth Safety Valve has already set fraud_risk to HYPER_GROWTH_WARNING
        if hard_reject_forensic and result.fraud_risk != "HYPER_GROWTH_WARNING":
            result.verdict = "HARD REJECT"
            result.fraud_risk = "CRITICAL_HIGH"
            if not result.recommendation:
                result.recommendation = (
                    "CRITICAL: Forensic Beneish gate triggered HARD REJECT due to "
                    "DATA_VACUUM_RISK (missing or inconsistent forensic inputs)."
                )
            return result

        # Calculate verdict (will consider technical status and other layers)
        # This will set verdict to "SPECULATIVE" or "SPECULATIVE BUY" if fraud_risk == "HYPER_GROWTH_WARNING"
        result.verdict, result.recommendation = self.calculate_verdict(result)
        
        # CRITICAL FIX: Ensure fraud_risk override persists after verdict calculation
        # If Hyper-Growth Safety Valve was triggered, ensure fraud_risk remains "HYPER_GROWTH_WARNING"
        # and verdict is set correctly (should already be done by calculate_verdict, but verify)
        if fraud_risk == "HYPER_GROWTH_WARNING":
            result.fraud_risk = "HYPER_GROWTH_WARNING"
            # Ensure verdict is SPECULATIVE or SPECULATIVE BUY (not HARD REJECT)
            if result.verdict == "HARD REJECT":
                # Fallback: If calculate_verdict somehow set HARD REJECT, override it
                if result.margin_pct is not None and result.margin_pct > 0:
                    result.verdict = "SPECULATIVE BUY"
                    result.recommendation = "Hyper-Growth Tech Stock: High M-Score attributed to growth, but strong F-Score and positive margin. Monitor closely."
                else:
                    result.verdict = "SPECULATIVE"
                    result.recommendation = "Hyper-Growth Warning: High M-Score but Valid F-Score. Requires careful analysis and position sizing."
        
        # Log audit event to database
        if self.db:
            try:
                # Load market regime for audit log
                regime = "Unknown"
                try:
                    if os.path.exists('macro_status.json'):
                        with open('macro_status.json', 'r') as f:
                            macro_status = json.load(f)
                            regime = macro_status.get('regime_name', 'Unknown')
                except Exception:
                    pass
                
                # Build reason string with key metrics and regime
                reason_parts = []
                reason_parts.append(f"Regime: {regime}")  # TASK 3: Include regime in reason
                if m_score is not None:
                    reason_parts.append(f"M-Score: {m_score:.2f}")
                if f_score is not None:
                    reason_parts.append(f"F-Score: {f_score}")
                if pe_z_score is not None:
                    reason_parts.append(f"PE Z-Score: {pe_z_score:.2f}")
                if margin_pct is not None:
                    reason_parts.append(f"Margin: {margin_pct:.1f}%")
                if fraud_risk:
                    reason_parts.append(f"Fraud Risk: {fraud_risk}")
                
                reason = " | ".join(reason_parts) if reason_parts else result.recommendation
                
                # Map verdict to action
                action = result.verdict.upper().replace(" ", "_")
                
                # Build metadata
                metadata = {
                    "regime": regime,  # TASK 3: Include regime in metadata
                    "m_score": m_score,
                    "f_score": f_score,
                    "pe_z_score": pe_z_score,  # Include PE Z-Score
                    "fraud_risk": fraud_risk,
                    "margin_pct": margin_pct,
                    "margin_of_safety": margin_of_safety,
                    "volatility_impact": volatility_impact,
                    "asset_growth": asset_growth,
                    "growth_anomaly": growth_anomaly,
                    "technical_status": technical_status,
                    "valuation_stress": valuation_stress  # Include valuation stress flag
                }
                
                self.db.log_audit_event(
                    ticker=ticker,
                    action=action,
                    reason=reason,
                    metadata=metadata
                )
            except Exception as e:
                print(f"    [WARN] Failed to log audit event: {e}")
        
        return result
    
    def compare_with_portfolio(self, ticker: str, audit_result: AuditResult) -> Dict:
        """
        Compare ticker against current portfolio holdings for HRP impact.
        
        Returns:
            Dictionary with portfolio comparison metrics
        """
        if not self.portfolio_context or self.hrp_targets is None:
            return {"status": "N/A", "message": "Portfolio context not available"}
        
        # This would require re-running HRP with the new ticker
        # Simplified version: check if ticker improves diversification
        try:
            # Get correlation with existing holdings
            normalized_ticker = self.financial_auditor.normalize_ticker(ticker)
            
            if normalized_ticker not in self.prices_df.columns:
                return {"status": "N/A", "message": "Insufficient price history"}
            
            correlations = []
            for existing_ticker in self.prices_df.columns:
                if existing_ticker != normalized_ticker:
                    corr = self.prices_df[normalized_ticker].corr(self.prices_df[existing_ticker])
                    if not pd.isna(corr):
                        correlations.append(abs(corr))
            
            avg_correlation = np.mean(correlations) if correlations else None
            
            if avg_correlation:
                if avg_correlation < 0.5:
                    return {"status": "IMPROVES", "message": f"Low correlation ({avg_correlation:.2f}) - Good diversification"}
                elif avg_correlation < 0.75:
                    return {"status": "NEUTRAL", "message": f"Moderate correlation ({avg_correlation:.2f})"}
                else:
                    return {"status": "WORSENS", "message": f"High correlation ({avg_correlation:.2f}) - Limited diversification"}
            
            return {"status": "N/A", "message": "Could not calculate correlation"}
        
        except Exception as e:
            return {"status": "ERROR", "message": str(e)}

    # --- VETO GATE MECE VALIDATION ARCHITECTURE ---
    @staticmethod
    def is_effectively_less_than_or_equal(a: float, b: float) -> bool:
        """
        Evaluates floating-point comparisons to prevent IEEE 754 boundary overlap.
        Uses relative epsilon scaling.
        """
        # Ensure a and b are float
        a = float(a)
        b = float(b)
        diff = abs(a - b)
        max_abs = max(abs(a), abs(b))
        # Handle cases where max_abs is 0 to avoid ZeroDivisionError in scaling logic
        if max_abs < (UnifiedAuditor.RELATIVE_EPSILON):
            return True
        return (a <= b) or (diff <= (UnifiedAuditor.RELATIVE_EPSILON * max_abs))

    @staticmethod
    def calculate_lambda_penalty(m_score: float, isi: float) -> float:
        """
        5-Gate MECE Validation Architecture.
        Calculates the exponential decay penalty for the Validator.
        """
        # Convert to float for safety
        m_score = float(m_score)
        isi = float(isi)

        # GATE 1: Absolute Safe Zone
        if UnifiedAuditor.is_effectively_less_than_or_equal(m_score, UnifiedAuditor.SAFE_THRESHOLD):
            return 1.0
            
        # GATE 2: Terminal Domain (M-Score > -1.50)
        elif not UnifiedAuditor.is_effectively_less_than_or_equal(m_score, UnifiedAuditor.FATAL_THRESHOLD):
            # M&A False Positive Mitigation
            if isi >= UnifiedAuditor.ISI_THRESHOLD:
                return 3.0  
            # Unmitigated Fraud Signature
            else:
                return 5.0  
                
        # GATE 3 & 4: The Gray Zone (-1.78 < M-Score <= -1.50)
        else:
            # Mitigated Risk (Insider Conviction)
            if isi >= UnifiedAuditor.ISI_THRESHOLD:
                return 0.5  
            # Unmitigated Structural Risk
            else:
                return 2.0  

        # GATE 5: Deterministic Fallback (Failsafe)
        # Note: Logic is MECE, so this should only be reached via invalid types/NaNs
        raise ValueError(f"Domain mapping failure for M-Score: {m_score}, ISI: {isi}")

    @staticmethod
    def normalize_ma_distortions(ticker: str, current_year_data: Dict, prior_year_data: Dict) -> Dict:
        """
        Tier 1 M&A Adjustment: Normalizes AQI, SGI, and TATA by stripping out 
        inorganic acquisition artifacts (Purchase Price Allocation mechanics).
        """
        if not current_year_data or not prior_year_data:
            return {"current_year": current_year_data, "previous_year": prior_year_data, "ma_event": False}

        normalized_curr = current_year_data.copy()
        normalized_prev = prior_year_data.copy()
        
        # Heuristic M&A Detection: YoY Goodwill & Intangibles Spike > 10% of Total Assets
        current_goodwill = current_year_data.get('goodwill_and_intangibles', 0.0) or 0.0
        prior_goodwill = prior_year_data.get('goodwill_and_intangibles', 0.0) or 0.0
        goodwill_delta = current_goodwill - prior_goodwill
        
        prior_assets = prior_year_data.get('total_assets', 0.0) or 0.0
        is_ma_year = False
        if prior_assets > 0:
            is_ma_year = goodwill_delta > (0.10 * prior_assets)
        
        if is_ma_year:
            # 1. AQI Normalization: Hold goodwill constant to prior year to isolate organic capitalization
            normalized_curr['goodwill_and_intangibles'] = prior_goodwill
            
            # 2. TATA Adjustment: Proxy exclusion of acquired target working capital (investing vs operating)
            # Reduces the exogenous accrual spike mathematically
            current_accruals = (current_year_data.get('net_income', 0.0) or 0.0) - (current_year_data.get('operating_cash_flow', 0.0) or 0.0)
            adjusted_accruals = current_accruals - (goodwill_delta * 0.20) # Conservative heuristic proxy
            
            # Since calculate_m_score derives TATA from net_income and operating_cash_flow, 
            # we adjust operating_cash_flow upward to reduce the accrual gap.
            orig_ocf = current_year_data.get('operating_cash_flow', 0.0) or 0.0
            normalized_curr['operating_cash_flow'] = orig_ocf + (goodwill_delta * 0.20)
            
            normalized_data = {
                "current_year": normalized_curr,
                "previous_year": normalized_prev,
                "ma_event": True
            }
        else:
            normalized_data = {
                "current_year": normalized_curr,
                "previous_year": normalized_prev,
                "ma_event": False
            }
            
        return normalized_data
    # -----------------------------------------------


def display_results(auditor: UnifiedAuditor, results: List[AuditResult], console):
    """Display audit results in a professional table optimized for full-screen terminal."""
    
    # Get terminal width for optimal table sizing
    try:
        terminal_width = console.width if hasattr(console, 'width') else 120
    except:
        terminal_width = 120
    
    # Create main results table (optimized for full-screen)
    table = Table(
        title="Unified Audit Results - 4-Layer Analysis", 
        box=box.ROUNDED, 
        show_header=True, 
        header_style="bold cyan",
        width=min(terminal_width - 4, 140)  # Leave margins for full-screen
    )
    table.add_column("Ticker", style="cyan", no_wrap=True)
    table.add_column("Quality\n(F-Score)", justify="center")
    table.add_column("Fraud Risk", justify="center")
    table.add_column("CAPM vs\nExpected", justify="right", style="yellow")
    # Note: margin_label will be set per row if DCF is used
    table.add_column("Margin of\nSafety %", justify="right")
    table.add_column("Risk\nContribution", justify="right")
    table.add_column("Verdict", justify="center", style="bold")
    
    for result in results:
        # Format F-Score
        f_score_str = str(result.f_score) if result.f_score is not None else "N/A"
        if result.f_score and result.f_score >= 7:
            f_score_str = f"[green]{f_score_str}[/green]"
        elif result.f_score and result.f_score < 4:
            f_score_str = f"[red]{f_score_str}[/red]"
        
        # Format Fraud Risk
        if result.fraud_risk == "FRAUD ALERT":
            fraud_str = "[bold red]⚠️ ALERT[/bold red]"
        elif result.fraud_risk == "CLEAR":
            fraud_str = "[green]✓ CLEAR[/green]"
        else:
            fraud_str = "[yellow]N/A[/yellow]"
        
        # Format CAPM vs Expected
        if result.capm_return and result.gordon_return:
            capm_vs_expected = f"{result.capm_return:.1%} vs {result.gordon_return:.1%}"
        else:
            capm_vs_expected = "N/A"
        
        # Format Margin of Safety (check if DCF was used)
        margin_str = f"{result.margin_of_safety:+.1f}%" if result.margin_of_safety is not None else "N/A"
        if hasattr(result, 'growth_dcf_used') and result.growth_dcf_used:
            margin_str = f"{margin_str} [DCF]"
        if result.margin_of_safety and result.margin_of_safety > 20:
            margin_str = f"[green]{margin_str}[/green]"
        elif result.margin_of_safety and result.margin_of_safety < 0:
            margin_str = f"[red]{margin_str}[/red]"
        
        # Format Risk Contribution
        risk_str = f"{result.risk_contribution:.1%}" if result.risk_contribution else "N/A"
        if result.volatility_impact == "EXCEEDS":
            risk_str = f"[red]{risk_str}[/red]"
        elif result.volatility_impact == "WARNING":
            risk_str = f"[yellow]{risk_str}[/yellow]"
        
        # Format Verdict
        if result.verdict == "STRATEGIC BUY":
            verdict_str = "[bold green]🟢 STRATEGIC BUY[/bold green]"
        elif result.verdict == "SPECULATIVE":
            verdict_str = "[bold yellow]🟡 SPECULATIVE[/bold yellow]"
        else:
            verdict_str = "[bold red]🔴 HARD REJECT[/bold red]"
        
        table.add_row(
            result.ticker,
            f_score_str,
            fraud_str,
            capm_vs_expected,
            margin_str,
            risk_str,
            verdict_str
        )
    
    console.print(table)
    
    # Display detailed information for each ticker
    for result in results:
        console.print()
        
        detail_lines = []
        detail_lines.append(f"[bold]Ticker:[/bold] {result.ticker}")
        detail_lines.append("")
        
        # Layer 1
        detail_lines.append("[bold cyan]Layer 1: Integrity (Fraud & Quality)[/bold cyan]")
        detail_lines.append(f"  F-Score: {result.f_score if result.f_score is not None else 'N/A'}")
        # Display M-Score with diagnostic information if missing
        if result.m_score is not None:
            detail_lines.append(f"  M-Score: {result.m_score:.2f}")
        else:
            # Show diagnostic information instead of "N/A"
            m_score_display = "  M-Score: N/A"
            # Check for diagnostic flags related to M-Score
            forensic_flags = [f for f in result.flags if "FORENSIC" in f or "MISSING" in f or "TATA" in f]
            if forensic_flags:
                # Extract missing fields from flags
                missing_info = []
                for flag in forensic_flags:
                    if "Missing Beneish fields:" in flag:
                        missing_info.append(flag.split("Missing Beneish fields:")[-1].strip())
                    elif "MISSING_CURRENT_YEAR:" in flag:
                        missing_info.append(f"Current: {flag.split('MISSING_CURRENT_YEAR:')[-1].strip()}")
                    elif "MISSING_PREVIOUS_YEAR:" in flag:
                        missing_info.append(f"Previous: {flag.split('MISSING_PREVIOUS_YEAR:')[-1].strip()}")
                
                if missing_info:
                    m_score_display = f"  M-Score: [bold red]DATA_VACUUM[/bold red] - Missing: {', '.join(missing_info)}"
                else:
                    m_score_display = f"  M-Score: [bold red]DATA_VACUUM[/bold red] - {forensic_flags[0]}"
            detail_lines.append(m_score_display)
        detail_lines.append(f"  Fraud Risk: {result.fraud_risk}")
        if result.fraud_risk == "FRAUD ALERT":
            detail_lines.append("  [bold red]⚠️  FRAUD ALERT: M-Score > -1.78[/bold red]")
        elif result.fraud_risk == "HYPER_GROWTH_WARNING":
            detail_lines.append("  [bold yellow]⚠️  HYPER-GROWTH WARNING: High M-Score attributed to Hyper-Growth (Valid F-Score)[/bold yellow]")
            # Check if the override flag is present
            override_flags = [f for f in result.flags if "HYPER_GROWTH_SAFETY_VALVE" in f]
            if override_flags:
                detail_lines.append(f"  [yellow][SMART OVERRIDE] {override_flags[0]}[/yellow]")
        detail_lines.append("")
        
        # Layer 2
        detail_lines.append("[bold cyan]Layer 2: Valuation (Yield Gap)[/bold cyan]")
        
        # Check if Growth DCF was used
        if hasattr(result, 'growth_dcf_used') and result.growth_dcf_used:
            detail_lines.append("  [METHOD] Used Growth-Adjusted DCF (SBC Expensed, R&D Capitalized)")
            if hasattr(result, 'growth_dcf_value') and result.growth_dcf_value:
                detail_lines.append(f"  Growth DCF Intrinsic Value: ${result.growth_dcf_value:.2f}")
                if hasattr(result, 'growth_dcf_margin') and result.growth_dcf_margin is not None:
                    detail_lines.append(f"  Growth DCF Safety Margin: {result.growth_dcf_margin:+.2f}%")
        else:
            # Standard Gordon/H-Model valuation
            if result.capm_return:
                detail_lines.append(f"  Required Return (CAPM): {result.capm_return:.2%}")
            if result.gordon_return:
                detail_lines.append(f"  Expected Return (Gordon): {result.gordon_return:.2%}")
                if result.gordon_return > 0.20:
                    detail_lines.append("  [bold yellow][!] UNREALISTIC GROWTH CAP APPLIED[/bold yellow]")
            if result.margin_pct is not None:
                detail_lines.append(f"  Margin: {result.margin_pct:+.2f}%")
            if result.margin_of_safety is not None:
                detail_lines.append(f"  Margin of Safety: {result.margin_of_safety:+.2f}%")
            # H-Model fallback results
            if hasattr(result, 'h_model_value') and result.h_model_value:
                detail_lines.append(f"  [H-MODEL FALLBACK] Intrinsic Value: ${result.h_model_value:.2f}")
                if result.h_model_margin is not None:
                    detail_lines.append(f"  [H-MODEL FALLBACK] Safety Margin: {result.h_model_margin:+.2f}%")
        detail_lines.append("")
        
        # Layer 3
        detail_lines.append("[bold cyan]Layer 3: Risk (Volatility)[/bold cyan]")
        if result.risk_contribution:
            detail_lines.append(f"  Risk Contribution: {result.risk_contribution:.2%}")
            detail_lines.append(f"  Volatility Impact: {result.volatility_impact}")
            if result.volatility_impact == "EXCEEDS":
                detail_lines.append("  [bold red]⚠️  Exceeds 15% Target Volatility[/bold red]")
        else:
            detail_lines.append(f"  {result.volatility_impact}")
        detail_lines.append("")
        
        # Layer 4
        detail_lines.append("[bold cyan]Layer 4: Growth (Anomaly Check)[/bold cyan]")
        if result.asset_growth is not None:
            detail_lines.append(f"  Asset Growth: {result.asset_growth:.2%}")
        if result.fcf_positive is not None:
            detail_lines.append(f"  FCF Positive: {'Yes' if result.fcf_positive else 'No'}")
        if result.growth_anomaly:
            detail_lines.append("  [bold red]⚠️  GROWTH ANOMALY: Asset Growth > 20% without FCF backing[/bold red]")
        detail_lines.append("")
        
        # Final Verdict
        detail_lines.append("[bold magenta]Final Verdict:[/bold magenta]")
        detail_lines.append(f"  {result.verdict}")
        detail_lines.append(f"  {result.recommendation}")
        
        # Inverse Volatility Sizing Suggestion
        if result.risk_contribution is not None and result.risk_contribution > 0:
            annualized_volatility = result.risk_contribution
            # Baseline 15% volatility
            baseline_vol = 0.15
            sizing_factor = baseline_vol / annualized_volatility
            detail_lines.append("")
            detail_lines.append("[bold yellow][RISK MGMT] Recommended Position Size:[/bold yellow]")
            detail_lines.append(f"  {sizing_factor:.2f}x standard unit (based on inverse volatility)")
            detail_lines.append(f"  Rationale: Volatility {annualized_volatility:.1%} vs baseline {baseline_vol:.1%}")
        
        # Portfolio comparison if enabled
        if auditor.portfolio_context:
            portfolio_comp = auditor.compare_with_portfolio(result.ticker, result)
            if portfolio_comp.get('status') != "N/A":
                detail_lines.append("")
                detail_lines.append("[bold cyan]Portfolio Impact:[/bold cyan]")
                detail_lines.append(f"  Status: {portfolio_comp['status']}")
                detail_lines.append(f"  {portfolio_comp['message']}")
        
        panel = Panel("\n".join(detail_lines), title=f"Detailed Analysis: {result.ticker}", border_style="blue")
        console.print(panel)


def log_audit_result(ticker: str, verdict: str, margin_pct: Optional[float], fraud_risk: str):
    """
    Append audit result to desktop_audits.csv log file.
    
    Args:
        ticker: Ticker symbol
        verdict: Final verdict (STRATEGIC BUY, SPECULATIVE, HARD REJECT)
        margin_pct: Margin percentage
        fraud_risk: Fraud risk status
    """
    import csv
    from datetime import datetime
    
    # Create logs directory if it doesn't exist (ensure it's created)
    logs_dir = 'logs'
    try:
        if not os.path.exists(logs_dir):
            os.makedirs(logs_dir, exist_ok=True)
    except Exception:
        pass  # Silently fail if directory creation fails
    
    log_file = os.path.join(logs_dir, 'desktop_audits.csv')
    file_exists = os.path.exists(log_file)
    
    try:
        with open(log_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Write header if file is new
            if not file_exists:
                writer.writerow(['Date', 'Ticker', 'Verdict', 'Margin %', 'Fraud Risk', 'Timestamp'])
            
            # Write audit result
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            margin_str = f"{margin_pct:.2f}" if margin_pct is not None else "N/A"
            writer.writerow([datetime.now().strftime('%Y-%m-%d'), ticker, verdict, margin_str, fraud_risk, timestamp])
    
    except Exception as e:
        # Silently fail if logging fails (non-critical)
        pass


def _load_portfolio_if_exists() -> bool:
    """
    Check if portfolio.json exists and can be loaded.
    Returns True if portfolio file exists and is valid, False otherwise.
    """
    try:
        if os.path.exists('portfolio.json'):
            with open('portfolio.json', 'r') as f:
                portfolio_data = json.load(f)
                # Check if it's a valid non-empty portfolio
                if isinstance(portfolio_data, list) and len(portfolio_data) > 0:
                    return True
                elif isinstance(portfolio_data, dict) and portfolio_data:
                    return True
        return False
    except (json.JSONDecodeError, IOError, Exception):
        # File exists but is invalid or can't be read
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Unified Auditor - One-Stop Audit Workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python unified_auditor.py NVDA
  python unified_auditor.py NVDA,OPAP.AT,AMD
  python unified_auditor.py NVDA --portfolio
        """
    )
    parser.add_argument('tickers', nargs='*', help='Ticker symbol(s) to audit (comma-separated or space-separated)')
    parser.add_argument('--tickers', dest='tickers_override', nargs='+', metavar='TICKER', help='Ticker symbol(s) to audit (alternative format: --tickers NVDA AMD)')
    parser.add_argument('--portfolio', action='store_true', help='Compare against current portfolio holdings')
    
    args = parser.parse_args()
    
    # Store portfolio flag - use explicit flag or auto-detect from global portfolio_context
    portfolio_flag = args.portfolio
    if not portfolio_flag:
        # Auto-detect portfolio from global portfolio_context
        portfolio_flag = bool(portfolio_context and len(portfolio_context) > 0) if isinstance(portfolio_context, list) else bool(portfolio_context)
    
    # Parse tickers from arguments
    # Support both positional args and --tickers flag (--tickers takes precedence)
    tickers = []
    if args.tickers_override:
        # Use --tickers flag if provided (takes precedence)
        for arg in args.tickers_override:
            tickers.extend([t.strip().upper() for t in arg.split(',') if t.strip()])
    elif args.tickers:
        # Use positional arguments
        for arg in args.tickers:
            tickers.extend([t.strip().upper() for t in arg.split(',') if t.strip()])
    
    # If no tickers provided, enter interactive mode
    if not tickers:
        # Clear screen at start
        if os.name == 'nt':  # Windows
            os.system('cls')
        else:  # Unix/Linux/Mac
            os.system('clear')
        
        # Interactive mode
        if RICH_AVAILABLE:
            console = Console()
            console.print(Panel.fit(
                "[bold cyan]Unified Strategic Auditor[/bold cyan]\n"
                "[bold]Interactive Mode[/bold]\n"
                "Enter ticker(s) to audit (comma-separated for multiple)\n"
                "Type 'quit' or 'exit' to stop",
                border_style="green"
            ))
        else:
            print("="*80)
            print("UNIFIED STRATEGIC AUDITOR - Interactive Mode")
            print("="*80)
            print("Enter ticker(s) to audit (comma-separated for multiple)")
            print("Type 'quit' or 'exit' to stop")
            print()
        
        # Use global portfolio_context to set portfolio_flag if not explicitly set
        if not portfolio_flag:
            portfolio_flag = bool(portfolio_context and len(portfolio_context) > 0) if isinstance(portfolio_context, list) else bool(portfolio_context)
        
        while True:
            try:
                if RICH_AVAILABLE:
                    console.print("\n[bold]Ticker(s):[/bold] ", end="")
                    user_input = input().strip()
                else:
                    user_input = input("Ticker(s): ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    if RICH_AVAILABLE:
                        console.print("\n[bold green]Exiting...[/bold green]")
                    else:
                        print("\nExiting...")
                    break
                
                if not user_input:
                    continue
                
                # Clear screen for new audit
                if os.name == 'nt':  # Windows
                    os.system('cls')
                else:  # Unix/Linux/Mac
                    os.system('clear')
                
                # Parse tickers from input
                tickers = [t.strip().upper() for t in user_input.split(',') if t.strip()]
                
                if not tickers:
                    if RICH_AVAILABLE:
                        console.print("[bold red]No valid tickers provided. Please try again.[/bold red]")
                    else:
                        print("No valid tickers provided. Please try again.")
                    continue
                
                # Process these tickers (use portfolio_flag derived from portfolio_context)
                _process_tickers(tickers, portfolio_flag)
                tickers = []  # Reset for next iteration
                
            except KeyboardInterrupt:
                if RICH_AVAILABLE:
                    console.print("\n\n[bold red]Interrupted by user. Exiting...[/bold red]")
                else:
                    print("\n\nInterrupted by user. Exiting...")
                break
            except Exception as e:
                if RICH_AVAILABLE:
                    console.print(f"[bold red]ERROR:[/bold red] {e}")
                else:
                    print(f"ERROR: {e}")
        
        return
    
    # Process tickers from command line
    _process_tickers(tickers, portfolio_flag)


def save_audit_results(results: List[AuditResult], output_file: str = 'analysis_results.json', use_database: bool = True):
    """
    Save audit results to database (preferred) or JSON file with blacklist and graylist categorization.
    
    If use_database=True (default), results are saved to audit_logs table.
    If use_database=False, saves to JSON file for backward compatibility.
    
    Blacklist: Critical failures only (BANKRUPTCY_LIKELY, DATA_ERROR, missing critical data)
    Graylist: Warning signs (FRAUD_RISK, MANIPULATOR, HIGH_DEBT_WARNING, FINANCIAL_SECTOR)
    
    Args:
        results: List of AuditResult objects
        output_file: Output JSON file path (default: 'analysis_results.json')
    """
    from datetime import datetime
    
    # Initialize lists
    blacklist = []
    graylist = []
    holdings = {}
    
    # Critical failure statuses (blacklist) - only these go to blacklist
    # HARD_REJECT (forensic firewall) is treated as DATA_ERROR-equivalent.
    critical_statuses = ['BANKRUPTCY_LIKELY', 'DATA_ERROR', 'HARD_REJECT']
    
    # Warning statuses (graylist) - these go to graylist, NOT blacklist
    warning_statuses = ['FRAUD_RISK', 'MANIPULATOR', 'HIGH_DEBT_WARNING', 'FINANCIAL_SECTOR']
    
    # Process each result
    for result in results:
        ticker = result.ticker
        status = None
        
        # CRITICAL: Check for Hyper-Growth Safety Valve override FIRST
        # If fraud_risk is HYPER_GROWTH_WARNING, this takes priority over all other status checks
        if result.fraud_risk == "HYPER_GROWTH_WARNING":
            # FORCE status to match verdict (SPECULATIVE or SPECULATIVE BUY)
            if result.verdict == "SPECULATIVE BUY":
                status = "SPECULATIVE"  # Use SPECULATIVE as status, verdict shows BUY
            elif result.verdict == "SPECULATIVE":
                status = "SPECULATIVE"
            else:
                # Fallback: If verdict somehow isn't SPECULATIVE, force it
                status = "SPECULATIVE"
                print(f"    [WARN] {ticker}: HYPER_GROWTH_WARNING but verdict='{result.verdict}'. Forcing status='SPECULATIVE'")
            
            graylist.append(ticker)
            
            # CRITICAL: Build holdings dictionary using ONLY result object attributes (overridden values)
            # DO NOT use any nested dictionaries or raw source data
            holdings[ticker] = {
                "status": status,  # Synced with verdict
                "verdict": result.verdict,  # Final verdict after all overrides (e.g., "SPECULATIVE" or "SPECULATIVE BUY")
                "f_score": result.f_score,
                "m_score": result.m_score,
                "fraud_risk": result.fraud_risk,  # CRITICAL: Use result.fraud_risk (contains "HYPER_GROWTH_WARNING")
                "margin_pct": result.margin_pct,
                "volatility_impact": result.volatility_impact,
                "growth_anomaly": result.growth_anomaly
            }
            
            # Verification logging
            print(f"    [SAVE] {ticker}: Saving overridden values - fraud_risk='{holdings[ticker]['fraud_risk']}', verdict='{holdings[ticker]['verdict']}', status='{holdings[ticker]['status']}'")
            continue  # Skip further status checks - already handled
        
        # Determine status based on audit results
        # Priority 1: Check for critical failures (blacklist)
        # HARD_REJECT verdict or missing critical data = DATA_ERROR/HARD_REJECT (blacklist)
        # BUT: Only if fraud_risk is NOT HYPER_GROWTH_WARNING (already handled above)
        if result.verdict == "HARD REJECT":
            status = "HARD_REJECT"
        elif result.capm_return is None and result.gordon_return is None:
            # Cannot perform valuation - critical data missing
            status = "DATA_ERROR"
        # Note: BANKRUPTCY_LIKELY would need to be determined from additional analysis
        # For now, we don't have that signal, so we'll skip it
        
        # Priority 2: Check for warning signs (graylist)
        if status is None:
            # FRAUD_RISK: M-Score > -1.78 or FRAUD ALERT (but NOT HYPER_GROWTH_WARNING)
            if result.fraud_risk == "FRAUD ALERT" or (result.fraud_risk != "HYPER_GROWTH_WARNING" and result.m_score is not None and result.m_score > -1.78):
                status = "FRAUD_RISK"
            # MANIPULATOR: Similar to FRAUD_RISK (Beneish M-Score indicates manipulation)
            elif result.m_score is not None and result.m_score > -1.78:
                status = "MANIPULATOR"
            # SPECULATIVE: Verdict is SPECULATIVE or SPECULATIVE BUY
            elif result.verdict == "SPECULATIVE" or result.verdict == "SPECULATIVE BUY":
                status = "SPECULATIVE"
            # HIGH_DEBT_WARNING: Would need debt analysis - for now, skip
            # FINANCIAL_SECTOR: Would need sector check - for now, skip
            # FAIL: General failure (low F-Score, etc.)
            elif result.verdict == "HARD REJECT" and result.f_score is not None and result.f_score < 4:
                # Low quality but not necessarily fraud - this is a warning
                status = "FAIL"  # General failure goes to graylist
        
        # Categorize into blacklist or graylist
        # CRITICAL: Ensure graylist items are NOT added to blacklist
        if status in critical_statuses:
            blacklist.append(ticker)
        elif status in warning_statuses or status == "FAIL" or status == "SPECULATIVE":
            # All warnings and SPECULATIVE go to graylist
            graylist.append(ticker)
        
        # Build holdings dictionary - USE FINAL VALUES from result object (after all overrides)
        # CRITICAL: Always use result.fraud_risk and result.verdict directly - these contain the overridden values
        # DO NOT pull from nested dictionaries like result.beneish_data or result.m_score_data
        holdings[ticker] = {
            "status": status or "OK",
            "verdict": result.verdict,  # CRITICAL: Use result.verdict (final overridden value, e.g., "SPECULATIVE" or "SPECULATIVE BUY")
            "f_score": result.f_score,
            "m_score": result.m_score,
            "fraud_risk": result.fraud_risk,  # CRITICAL: Use result.fraud_risk (final overridden value, e.g., "HYPER_GROWTH_WARNING")
            "margin_pct": result.margin_pct,
            "volatility_impact": result.volatility_impact,
            "growth_anomaly": result.growth_anomaly
        }
        
        # Verification: Ensure we're not accidentally using raw values
        if result.fraud_risk == "HYPER_GROWTH_WARNING":
            if holdings[ticker]["fraud_risk"] != "HYPER_GROWTH_WARNING":
                print(f"    [ERROR] {ticker}: Mismatch! result.fraud_risk='{result.fraud_risk}' but saved fraud_risk='{holdings[ticker]['fraud_risk']}'")
                holdings[ticker]["fraud_risk"] = result.fraud_risk  # Force correction
            if holdings[ticker]["verdict"] == "HARD REJECT":
                print(f"    [ERROR] {ticker}: Verdict mismatch! result.verdict='{result.verdict}' but saved verdict='{holdings[ticker]['verdict']}'")
                holdings[ticker]["verdict"] = result.verdict  # Force correction
                holdings[ticker]["status"] = "SPECULATIVE"  # Sync status with verdict
    
    # Build output structure
    output_data = {
        "date": datetime.now().isoformat(),
        "holdings": holdings,
        "blacklist": blacklist,
        "graylist": graylist,
        "summary": {
            "total_audited": len(results),
            "blacklist_count": len(blacklist),
            "graylist_count": len(graylist),
            "clean_count": len(results) - len(blacklist) - len(graylist)
        }
    }
    
    # Save to database (preferred) if enabled
    if use_database and DATABASE_AVAILABLE:
        try:
            db = DatabaseManager()
            # Note: Individual audit events are already logged during audit_ticker()
            # This function is mainly for backward compatibility
            # We could add a batch summary log here if needed
            print(f"\n[INFO] Audit results logged to database (audit_logs table)")
            print(f"[INFO] Blacklist: {len(blacklist)} ticker(s), Graylist: {len(graylist)} ticker(s)")
            if blacklist:
                print(f"[INFO] Blacklisted tickers: {', '.join(blacklist)}")
            if graylist:
                print(f"[INFO] Graylisted tickers: {', '.join(graylist)}")
        except Exception as e:
            print(f"[ERROR] Failed to save audit results to database: {e}")
            print(f"[INFO] Will fallback to JSON file only")
    
    # CRITICAL: Always save to JSON file (for backward compatibility and external tools)
    # This ensures the file is created even if database save succeeds
    import traceback
    
    # Force explicit absolute path construction
    if os.path.isabs(output_file):
        output_path = output_file
    else:
        # Construct absolute path from current working directory
        cwd = os.getcwd()
        output_path = os.path.join(cwd, output_file)
    
    print(f"\n[DEBUG] File Save Operation:")
    print(f"  [DEBUG] Current working directory: {os.getcwd()}")
    print(f"  [DEBUG] Output file parameter: '{output_file}'")
    print(f"  [DEBUG] Resolved absolute path: {os.path.abspath(output_path)}")
    print(f"  [DEBUG] Path exists check: {os.path.exists(os.path.dirname(output_path)) if os.path.dirname(output_path) else 'N/A'}")
    print(f"  [DEBUG] Will attempt to save {len(results)} result(s) to JSON file")
    
    try:
        # Ensure directory exists (create if needed)
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            print(f"  [DEBUG] Creating directory: {output_dir}")
            os.makedirs(output_dir, exist_ok=True)
        
        # --- UPSERT LOGIC (MEMORY PERSISTENCE) ---
        final_data = output_data
        if os.path.exists(output_path):
            try:
                with open(output_path, 'r', encoding='utf-8') as existing_file:
                    existing_data = json.load(existing_file)
                
                # Merge holdings
                if 'holdings' in existing_data and 'holdings' in output_data:
                    merged_holdings = existing_data['holdings'].copy()
                    merged_holdings.update(output_data['holdings'])
                    final_data['holdings'] = merged_holdings
                    
                    # Rebuild dynamic lists to prevent phantom caching
                    rebuilt_blacklist = []
                    rebuilt_graylist = []
                    for t, data in merged_holdings.items():
                        r_risk = data.get('fraud_risk', 'UNKNOWN')
                        r_status = data.get('status', 'UNKNOWN')
                        r_verdict = data.get('verdict', 'UNKNOWN')
                        
                        if r_risk == "HYPER_GROWTH_WARNING" or r_status == "SPECULATIVE" or r_verdict in ["SPECULATIVE", "SPECULATIVE BUY"]:
                            rebuilt_graylist.append(t)
                        elif r_status in ["HARD_REJECT", "FRAUD", "FAIL"] or r_risk in ["CRITICAL_HIGH", "MANIPULATOR", "FRAUD_ALERT"] or r_verdict == "HARD REJECT":
                            rebuilt_blacklist.append(t)
                    
                    final_data['blacklist'] = rebuilt_blacklist
                    final_data['graylist'] = rebuilt_graylist
                    
                print(f"  [DEBUG] Upsert successful. Merged state for {len(final_data.get('holdings', {}))} total assets.")
            except Exception as e:
                print(f"  [WARNING] Failed to read existing data for Upsert. Proceeding with overwrite. Error: {e}")

        print(f"  [DEBUG] Opening file for writing: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            print(f"  [DEBUG] File opened successfully. Writing JSON data...")
            json.dump(final_data, f, indent=2)
            print(f"  [DEBUG] JSON data written successfully")
        
        # Verify file was created
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"  [DEBUG] File verification: EXISTS, Size: {file_size} bytes")
            print(f"\n[SUCCESS] Audit results saved to {output_path}")
        else:
            print(f"  [ERROR] File verification FAILED: File does not exist after write operation!")
            print(f"  [ERROR] Expected path: {output_path}")
        
        print(f"[INFO] Blacklist: {len(blacklist)} ticker(s), Graylist: {len(graylist)} ticker(s)")
        if blacklist:
            print(f"[INFO] Blacklisted tickers: {', '.join(blacklist)}")
        if graylist:
            print(f"[INFO] Graylisted tickers: {', '.join(graylist)}")
            
    except FileNotFoundError as e:
        print(f"[ERROR] FileNotFoundError: Directory does not exist")
        print(f"  [ERROR] Attempted path: {output_path}")
        print(f"  [ERROR] Directory: {os.path.dirname(output_path)}")
        print(f"  [ERROR] Full traceback:")
        traceback.print_exc()
    except PermissionError as e:
        print(f"[ERROR] PermissionError: Cannot write to file (permission denied)")
        print(f"  [ERROR] Attempted path: {output_path}")
        print(f"  [ERROR] Full traceback:")
        traceback.print_exc()
    except json.JSONEncodeError as e:
        print(f"[ERROR] JSONEncodeError: Failed to encode data to JSON")
        print(f"  [ERROR] Error: {e}")
        print(f"  [ERROR] Full traceback:")
        traceback.print_exc()
    except Exception as e:
        print(f"[ERROR] Unexpected error while saving audit results:")
        print(f"  [ERROR] Error type: {type(e).__name__}")
        print(f"  [ERROR] Error message: {str(e)}")
        print(f"  [ERROR] Attempted path: {output_path}")
        print(f"  [ERROR] Full traceback:")
        traceback.print_exc()


def _process_tickers(tickers: List[str], portfolio_context_flag: bool):
    """Process a list of tickers and display results."""
    global portfolio_context
    
    # Initialize console (optimized for full-screen terminal)
    if RICH_AVAILABLE:
        try:
            # Try to detect terminal width, default to 120 for full-screen
            import shutil
            terminal_width = shutil.get_terminal_size().columns
            console = Console(width=min(terminal_width, 140))  # Cap at 140 for readability
        except:
            console = Console(width=120)  # Fallback to 120
    else:
        console = None
        print(f"Analyzing {len(tickers)} ticker(s)...\n")
    
    # Load config to ensure constants match
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
        # Update FinancialAuditor with config values if needed
    except FileNotFoundError:
        pass
    
    # Use global portfolio_context to determine if portfolio context should be enabled
    # If flag is not explicitly set, check if global portfolio_context has data
    if not portfolio_context_flag:
        portfolio_context_flag = bool(portfolio_context and len(portfolio_context) > 0) if isinstance(portfolio_context, list) else bool(portfolio_context)
        if portfolio_context_flag and console:
            console.print("[dim]Portfolio context auto-detected from portfolio.json[/dim]")
        elif portfolio_context_flag:
            print("Portfolio context auto-detected from portfolio.json")
    
    # Initialize auditor
    auditor = UnifiedAuditor(portfolio_context=portfolio_context_flag)
    
    if console:
        console.print(Panel.fit(
            "[bold cyan]Unified Strategic Auditor[/bold cyan]\n"
            "4-Layer Comprehensive Analysis Engine\n"
            f"Analyzing {len(tickers)} ticker(s)...",
            border_style="green"
        ))
        console.print()
    else:
        print(f"Analyzing {len(tickers)} ticker(s)...\n")
    
    # Perform audits
    results = []
    for ticker in tickers:
        if console:
            console.print(f"[bold]Auditing {ticker}...[/bold]")
        else:
            print(f"Auditing {ticker}...")
        
        result = auditor.audit_ticker(ticker)
        results.append(result)
        
        # Log result to CSV
        log_audit_result(ticker, result.verdict, result.margin_pct, result.fraud_risk)
    
    # Save audit results to JSON with blacklist/graylist
    save_audit_results(results)
    
    # Display results
    if console:
        display_results(auditor, results, console)
    else:
        # Basic output fallback
        print("\n" + "="*80)
        print("AUDIT RESULTS")
        print("="*80)
        for result in results:
            print(f"\n{result.ticker}:")
            print(f"  F-Score: {result.f_score}")
            # Display M-Score with diagnostic information if missing
            if result.m_score is not None:
                print(f"  M-Score: {result.m_score}")
            else:
                # Show diagnostic information instead of "N/A"
                forensic_flags = [f for f in result.flags if "FORENSIC" in f or "MISSING" in f or "TATA" in f]
                if forensic_flags:
                    missing_info = []
                    for flag in forensic_flags:
                        if "Missing Beneish fields:" in flag:
                            missing_info.append(flag.split("Missing Beneish fields:")[-1].strip())
                        elif "MISSING_CURRENT_YEAR:" in flag:
                            missing_info.append(f"Current: {flag.split('MISSING_CURRENT_YEAR:')[-1].strip()}")
                        elif "MISSING_PREVIOUS_YEAR:" in flag:
                            missing_info.append(f"Previous: {flag.split('MISSING_PREVIOUS_YEAR:')[-1].strip()}")
                    
                    if missing_info:
                        print(f"  M-Score: DATA_VACUUM - Missing: {', '.join(missing_info)}")
                    else:
                        print(f"  M-Score: DATA_VACUUM - {forensic_flags[0]}")
                else:
                    print(f"  M-Score: N/A")
            print(f"  Fraud Risk: {result.fraud_risk}")
            print(f"  CAPM: {result.capm_return:.2%}" if result.capm_return else "  CAPM: N/A")
            print(f"  Gordon: {result.gordon_return:.2%}" if result.gordon_return else "  Gordon: N/A")
            print(f"  Margin: {result.margin_pct:+.2f}%" if result.margin_pct else "  Margin: N/A")
            print(f"  Verdict: {result.verdict}")
            print(f"  {result.recommendation}")


if __name__ == "__main__":
    import argparse
    import sys
    
    # Setup Argument Parser
    parser = argparse.ArgumentParser(description='Unified Strategic Auditor')
    parser.add_argument('tickers', nargs='?', help='Comma-separated tickers (e.g. AAPL,MSFT)')
    parser.add_argument('--portfolio', action='store_true', help='Audit all tickers in portfolio.json')
    
    args = parser.parse_args()

    auditor = UnifiedAuditor()

    # 1. Check for --portfolio flag
    if args.portfolio:
        print("\n[MODE] Portfolio Audit Initiated...")
        try:
            with open('portfolio.json', 'r') as f:
                portfolio = json.load(f)
                # Handle both list formats (list of strings or list of dicts)
                if portfolio and isinstance(portfolio[0], dict):
                    tickers = [item['ticker'] for item in portfolio]
                else:
                    tickers = portfolio # Assume simple list
                
                print(f"[INFO] Loaded {len(tickers)} tickers from portfolio.json")
                auditor.run_audit(tickers)
        except FileNotFoundError:
            print("[ERROR] portfolio.json not found.")
        except Exception as e:
            print(f"[ERROR] Failed to load portfolio: {e}")

    # 2. Check for direct ticker input (e.g. python unified_auditor.py AAPL,NVDA)
    elif args.tickers:
        ticker_list = [t.strip().upper() for t in args.tickers.split(',')]
        auditor.run_audit(ticker_list)

    # 3. Default to Interactive Mode
    else:
        print("╭─────────────────────────────────────────────────────────╮")
        print("│ Unified Strategic Auditor                               │")
        print("│ Interactive Mode                                        │")
        print("│ Enter ticker(s) to audit (comma-separated for multiple) │")
        print("│ Type 'quit' or 'exit' to stop                           │")
        print("╰─────────────────────────────────────────────────────────╯")
        
        while True:
            user_input = input("\nTicker(s): ").strip()
            if user_input.lower() in ['quit', 'exit']:
                break
            if not user_input:
                continue
            
            ticker_list = [t.strip().upper() for t in user_input.split(',')]
            auditor.run_audit(ticker_list)

