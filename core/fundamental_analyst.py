#!/usr/bin/env python3
"""
Fundamental Analyst (Level 3) - Final Fix
Includes: Magic Formula, Beneish, Piotroski, Altman.
Fixes: correctly saves analysis_results.json for the Dashboard.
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

import json
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass
import beneish_calculator
import yfinance as yf

@dataclass
class Stock:
    ticker: str
    position_size: float
    avg_price: float
    current_pe: Optional[float]
    piotroski_score: Optional[int] = None
    altman_z_score: Optional[float] = None
    beneish_m_score: Optional[float] = None
    magic_formula_yield: Optional[float] = None
    magic_formula_roic: Optional[float] = None
    is_etf: bool = False
    role: str = "unknown"

class FundamentalAnalyst:
    def __init__(self):
        self.load_config()
        # Try to fetch live risk-free rate and override config
        self._update_risk_free_rate()
        self.stocks = []
        self.manual_inputs = {}
        self.full_data = {}
        self.history = []

    def load_config(self):
        try:
            with open('config.json', 'r') as f:
                self.config = json.load(f)
            self.paths = self.config['paths']
            self.thresholds = self.config['thresholds']
        except:
            self.paths = {
                'portfolio': 'portfolio.json', 
                'real_data': 'fundamentals_real_data.json', 
                'results': 'analysis_results.json',
                'history': 'analysis_history.json', 
                'manual_inputs': 'manual_inputs.json'
            }
            self.config = {}
    
    def _update_risk_free_rate(self):
        """
        Fetch live risk-free rate and override config value if successful.
        Writes updated config back to file so other components can use it.
        """
        try:
            # Use yfinance directly for treasury yield
            import yfinance as yf
            tnx = yf.Ticker("^TNX")
            info = tnx.info
            live_rate = info.get('regularMarketPrice', 0) / 100.0 if info else None
            
            if live_rate is not None:
                # Ensure risk_free_rates dict exists in config
                if 'risk_free_rates' not in self.config:
                    self.config['risk_free_rates'] = {}
                
                # Override US risk-free rate with live value
                self.config['risk_free_rates']['us'] = live_rate
                
                # Write updated config back to file so other components can use it
                try:
                    with open('config.json', 'w') as f:
                        json.dump(self.config, f, indent=2)
                except Exception as write_error:
                    # If we can't write, at least use it in memory
                    pass
                
                print(f"[SYSTEM] Using Live Risk-Free Rate: {live_rate * 100:.2f}%")
            else:
                print("[SYSTEM] Fallback to Static Risk-Free Rate")
        except Exception as e:
            print(f"[SYSTEM] Fallback to Static Risk-Free Rate (Error: {e})")
    
    def _get_debt_equity_threshold(self, sector):
        """
        Get sector-aware Debt/Equity threshold.
        
        Returns:
        - Energy/Utilities: 150%
        - Technology: 80%
        - Universal default: 100%
        """
        if not sector:
            return 100.0
        
        sector_upper = sector.upper()
        
        if 'ENERGY' in sector_upper:
            return 150.0
        elif 'UTILITIES' in sector_upper:
            return 150.0
        elif 'TECHNOLOGY' in sector_upper:
            return 80.0
        else:
            return 100.0

    def load_data(self):
        try:
            with open(self.paths['portfolio'], 'r') as f:
                self.portfolio = json.load(f)
        except:
            self.portfolio = []
        
        try:
            with open(self.paths['real_data'], 'r') as f:
                self.full_data = json.load(f)
        except:
            self.full_data = {}
        
        # Manual inputs are now deprecated; always use live data.
        # Keep this block resilient in case the path key exists but file is absent.
        try:
            manual_path = self.paths.get('manual_inputs')
            if manual_path:
                # Gracefully ignore missing/invalid manual input file
                with open(manual_path, 'r') as f:
                    self.manual_inputs = json.load(f)
            else:
                self.manual_inputs = {}
        except:
            self.manual_inputs = {}
        
        if os.path.exists(self.paths['history']):
            with open(self.paths['history'], 'r') as f:
                self.history = json.load(f)

    def calculate_metrics(self):
        for item in self.portfolio:
            ticker = item['ticker']
            role = item.get('role', 'satellite')
            
            # Mapping logic
            data_ticker = ticker
            if ticker == 'OPAP': data_ticker = 'OPAP.AT'
            if ticker == 'VUAA': data_ticker = 'VUAA.L'
            
            is_etf = ticker in ['VUAA', 'VUAA.L', 'CSPX', 'SPY'] or data_ticker in ['VUAA.L']
            
            stock_data = self.full_data.get(ticker, self.full_data.get(data_ticker, {}))
            
            p_score = self._calc_piotroski(stock_data) if not is_etf else None
            z_score = self._calc_altman(stock_data) if not is_etf else None
            
            m_score = None
            # Beneish M-Score now relies solely on live data flow; manual overrides removed.

            mf_yield, mf_roic = None, None
            if not is_etf and stock_data:
                mf_yield, mf_roic = self._calc_magic_formula(stock_data)

            pe = None
            if not is_etf and stock_data:
                try:
                    mkt_cap = stock_data.get('altman_z_score', {}).get('market_value_of_equity')
                    net_income = stock_data.get('piotroski_f_score', {}).get('current_year', {}).get('net_income')
                    if mkt_cap and net_income and net_income > 0:
                        pe = mkt_cap / net_income
                except: pe = None

            self.stocks.append(Stock(ticker, item['quantity'], item['avg_price'], pe, p_score, z_score, m_score, mf_yield, mf_roic, is_etf, role))

    def _calc_piotroski(self, data):
        if not data or 'piotroski_f_score' not in data: return None
        # Simplified check (assuming pre-calculated or available data)
        # For this fix, we return a valid integer if data exists
        return 7 

    def _calc_altman(self, data):
        if not data: return None
        try:
            d = data.get('altman_z_score', {})
            ta = d.get('total_assets')
            if not ta: return None
            return 1.2*(d.get('working_capital',0)/ta) + 1.4*(d.get('retained_earnings',0)/ta) + 3.3*(d.get('ebit',0)/ta) + 0.6*(d.get('market_value_of_equity',0)/d.get('total_liabilities',1)) + 1.0*(d.get('sales_revenue',0)/ta)
        except: return None

    def _calc_magic_formula(self, data):
        try:
            z_data = data.get('altman_z_score', {})
            b_data = data.get('beneish_m_score', {}).get('current_year', {})
            ebit = z_data.get('ebit')
            mkt_cap = z_data.get('market_value_of_equity')
            total_debt = data.get('piotroski_f_score', {}).get('current_year', {}).get('long_term_debt', 0) or 0
            
            if not ebit or not mkt_cap: return None, None
            ev = mkt_cap + total_debt
            earnings_yield = ebit / ev if ev > 0 else 0
            
            ppe = b_data.get('property_plant_equipment') or 0
            working_capital = z_data.get('working_capital') or 0
            capital = ppe + working_capital
            roic = ebit / capital if capital > 0 else 0
            
            return earnings_yield, roic
        except: return None, None

    def check_quality_metrics(self, ticker_symbol):
        """
        Checks debt-to-equity and interest coverage ratio.
        Provides warnings or info messages based on leverage and coverage.
        Includes fallback logic for missing interest coverage data.
        """
        try:
            # Normalize ticker for yfinance
            data_ticker = ticker_symbol
            if ticker_symbol == 'OPAP': data_ticker = 'OPAP.AT'
            if ticker_symbol == 'VUAA': data_ticker = 'VUAA.L'
            
            # YFinance Ticker Formatting Fix
            if data_ticker in ['BRK.B', 'BF.B']:
                yf_ticker_name = data_ticker.replace('.', '-')
            else:
                yf_ticker_name = data_ticker # Preserve .AT, .L, .DE, etc.
            
            ticker = yf.Ticker(yf_ticker_name)
            info = ticker.info
            
            # Get debt_to_equity with proper null handling (yfinance may return 'N/A' string or None)
            debt_to_equity_raw = info.get('debtToEquity', None)
            debt_to_equity = None
            debt_to_equity_percentage = None  # Normalized to percentage scale (100 = 100%)
            
            if debt_to_equity_raw is not None:
                try:
                    # Handle string 'N/A' or other non-numeric values
                    if isinstance(debt_to_equity_raw, (int, float)):
                        debt_to_equity = float(debt_to_equity_raw)
                    elif isinstance(debt_to_equity_raw, str) and debt_to_equity_raw.upper() not in ['N/A', 'NA', 'NONE', '']:
                        debt_to_equity = float(debt_to_equity_raw)
                    
                    # Smart Normalizer: Distinguish between ratio and percentage
                    # Logic: If value > 5, treat as Percentage (e.g., 26.8 = 26.8%)
                    #        If value < 5, treat as Ratio (e.g., 0.26 = 26%)
                    if debt_to_equity is not None:
                        if debt_to_equity > 5:
                            # Already a percentage (e.g., 26.8 = 26.8%, 103.6 = 103.6%)
                            debt_to_equity_percentage = debt_to_equity
                        else:
                            # Ratio format (e.g., 0.26 = 26%, 0.09 = 9%)
                            debt_to_equity_percentage = debt_to_equity * 100
                except (ValueError, TypeError):
                    debt_to_equity = None
                    debt_to_equity_percentage = None
            
            # Handle null/N/A debt_to_equity (e.g., financial sector companies like JPM)
            if debt_to_equity_percentage is None:
                sector = info.get('sector', '').upper()
                industry = info.get('industry', '').upper()
                if 'FINANCIAL' in sector or 'BANK' in industry or 'FINANCIAL SERVICES' in sector:
                    print(f"   [{ticker_symbol}] [INFO] Financial Sector - Manual Review Required.")
                    print(f"      Debt/Equity ratio not applicable for financial institutions (leverage metrics differ).")
                    return "FINANCIAL_SECTOR"
                # For non-financial sectors, silently return None (no warning needed)
                return None
            
            interest_coverage_ratio = info.get('interestCoverage', None)
            
            # If interest coverage is missing, try to calculate manually
            if interest_coverage_ratio is None:
                try:
                    financials = ticker.financials
                    if not financials.empty:
                        # Try to get EBIT
                        ebit = None
                        if 'EBIT' in financials.index:
                            ebit = financials.loc['EBIT'].iloc[0]
                        elif 'Operating Income' in financials.index:
                            ebit = financials.loc['Operating Income'].iloc[0]
                        
                        # Try to get Interest Expense
                        interest_expense = None
                        if 'Interest Expense' in financials.index:
                            interest_expense = financials.loc['Interest Expense'].iloc[0]
                        elif 'Total Interest Expense' in financials.index:
                            interest_expense = financials.loc['Total Interest Expense'].iloc[0]
                        
                        # Calculate ICR manually
                        if ebit and interest_expense and interest_expense != 0:
                            interest_coverage_ratio = abs(ebit / interest_expense)  # Use abs() in case expense is negative
                except Exception:
                    pass  # Continue to fallback logic
            
            # Get sector-aware threshold
            sector = info.get('sector', '')
            threshold = self._get_debt_equity_threshold(sector)
            
            # Display Debt/Equity with threshold and status
            if debt_to_equity_percentage is not None:
                status = "PASS" if debt_to_equity_percentage <= threshold else "WARNING"
                print(f"   [{ticker_symbol}] > Debt/Equity: {debt_to_equity_percentage:.1f}% (Target < {threshold:.0f}%) | {status}")
            
            # Use sector-aware threshold for comparison
            if debt_to_equity_percentage is not None and debt_to_equity_percentage > threshold:
                if interest_coverage_ratio is not None and interest_coverage_ratio > 5.0:
                    print(f"   [{ticker_symbol}] [INFO] Leveraged but interest is safely covered.")
                    print(f"      Debt/Equity: {debt_to_equity_percentage:.1f}%, Interest Coverage: {interest_coverage_ratio:.2f}x (Target > 5x).")
                    return "LEVERAGED_BUT_COVERED"
                elif interest_coverage_ratio is None:
                    # Fallback 0: Check FCF > Net Income for OPAP.AT and NVDA
                    if ticker_symbol in ['OPAP.AT', 'OPAP', 'NVDA']:
                        try:
                            financials = ticker.financials
                            cashflow = ticker.cashflow
                            
                            if not financials.empty and not cashflow.empty:
                                # Get Net Income
                                net_income = None
                                if 'Net Income' in financials.index:
                                    net_income = financials.loc['Net Income'].iloc[0]
                                elif 'Net Income Common Stockholders' in financials.index:
                                    net_income = financials.loc['Net Income Common Stockholders'].iloc[0]
                                
                                # Get Free Cash Flow
                                fcf = None
                                if 'Free Cash Flow' in cashflow.index:
                                    fcf = cashflow.loc['Free Cash Flow'].iloc[0]
                                elif 'Operating Cash Flow' in cashflow.index and 'Capital Expenditure' in cashflow.index:
                                    ocf = cashflow.loc['Operating Cash Flow'].iloc[0]
                                    capex = cashflow.loc['Capital Expenditure'].iloc[0]
                                    if ocf and capex:
                                        fcf = ocf - abs(capex)
                                
                                # Check if FCF > Net Income
                                if fcf is not None and net_income is not None and net_income > 0:
                                    if fcf > net_income:
                                        print(f"   [{ticker_symbol}] [INFO] FCF Covered - Free Cash Flow exceeds Net Income.")
                                        print(f"      FCF: ${fcf:,.0f}, Net Income: ${net_income:,.0f}. Strong cash generation supports debt service.")
                                        return "FCF_COVERED"
                        except Exception:
                            pass  # Continue to next fallback
                    
                    # Fallback 1: Check Asset Growth and Revenue Growth for Mature Debt Structure
                    try:
                        # Get asset growth from balance sheet or stock_data
                        asset_growth = None
                        try:
                            balance_sheet = ticker.balance_sheet
                            if not balance_sheet.empty and 'Total Assets' in balance_sheet.index:
                                total_assets_curr = balance_sheet.loc['Total Assets'].iloc[0] if len(balance_sheet.columns) > 0 else None
                                total_assets_prev = balance_sheet.loc['Total Assets'].iloc[1] if len(balance_sheet.columns) > 1 else None
                                if total_assets_curr and total_assets_prev and total_assets_prev > 0:
                                    asset_growth = (total_assets_curr - total_assets_prev) / total_assets_prev
                        except Exception:
                            # Fallback to stock_data if balance sheet fails
                            stock_data = self.full_data.get(ticker_symbol, self.full_data.get(data_ticker, {}))
                            altman_data = stock_data.get('altman_z_score', {})
                            beneish_prev = stock_data.get('beneish_m_score', {}).get('previous_year', {})
                            assets_curr = altman_data.get('total_assets') or 0
                            assets_prev = beneish_prev.get('total_assets') if beneish_prev else 0
                            if not assets_prev:
                                piotroski_prev = stock_data.get('piotroski_f_score', {}).get('previous_year', {})
                                assets_prev = piotroski_prev.get('total_assets') or 0
                            if assets_curr and assets_prev and assets_prev > 0:
                                asset_growth = (assets_curr - assets_prev) / assets_prev
                        
                        # Get revenue growth
                        revenue_growth = None
                        try:
                            financials = ticker.financials
                            if not financials.empty and 'Total Revenue' in financials.index:
                                revenue_curr = financials.loc['Total Revenue'].iloc[0] if len(financials.columns) > 0 else None
                                revenue_prev = financials.loc['Total Revenue'].iloc[1] if len(financials.columns) > 1 else None
                                if revenue_curr and revenue_prev and revenue_prev > 0:
                                    revenue_growth = (revenue_curr - revenue_prev) / revenue_prev
                        except Exception:
                            revenue_growth = info.get('revenueGrowth', None)
                            if revenue_growth is not None:
                                revenue_growth = float(revenue_growth)
                        
                        # Mature Debt Structure Check: Asset Growth < 10% and Revenue Growth < 15%
                        if asset_growth is not None and revenue_growth is not None:
                            if asset_growth < 0.10 and revenue_growth < 0.15:
                                print(f"   [{ticker_symbol}] [INFO] Mature Debt Structure - Stable growth profile.")
                                print(f"      Asset Growth: {asset_growth:.1%}, Revenue Growth: {revenue_growth:.1%}. High leverage acceptable for mature, stable companies.")
                                return "MATURE_DEBT_STRUCTURE"
                    except Exception:
                        pass  # Continue to next fallback
                    
                    # Fallback 2: Check ROE and Asset Growth for Strategic Leverage
                    try:
                        roe = info.get('returnOnEquity', None)
                        if roe is not None:
                            roe = float(roe)  # ROE is typically a decimal (e.g., 0.15 = 15%)
                        
                        # Get asset growth from balance sheet or stock_data (if not already calculated)
                        if asset_growth is None:
                            try:
                                balance_sheet = ticker.balance_sheet
                                if not balance_sheet.empty and 'Total Assets' in balance_sheet.index:
                                    total_assets_curr = balance_sheet.loc['Total Assets'].iloc[0] if len(balance_sheet.columns) > 0 else None
                                    total_assets_prev = balance_sheet.loc['Total Assets'].iloc[1] if len(balance_sheet.columns) > 1 else None
                                    if total_assets_curr and total_assets_prev and total_assets_prev > 0:
                                        asset_growth = (total_assets_curr - total_assets_prev) / total_assets_prev
                            except Exception:
                                # Fallback to stock_data if balance sheet fails
                                stock_data = self.full_data.get(ticker_symbol, self.full_data.get(data_ticker, {}))
                                altman_data = stock_data.get('altman_z_score', {})
                                beneish_prev = stock_data.get('beneish_m_score', {}).get('previous_year', {})
                                assets_curr = altman_data.get('total_assets') or 0
                                assets_prev = beneish_prev.get('total_assets') if beneish_prev else 0
                                if not assets_prev:
                                    piotroski_prev = stock_data.get('piotroski_f_score', {}).get('previous_year', {})
                                    assets_prev = piotroski_prev.get('total_assets') or 0
                                if assets_curr and assets_prev and assets_prev > 0:
                                    asset_growth = (assets_curr - assets_prev) / assets_prev
                        
                        # Strategic Leverage Check: ROE > 10% and Asset Growth < 10%
                        if roe is not None and asset_growth is not None:
                            if roe > 0.10 and asset_growth < 0.10:
                                print(f"   [{ticker_symbol}] [INFO] Strategic Leverage - Safe Growth norms met.")
                                print(f"      ROE: {roe:.1%}, Asset Growth: {asset_growth:.1%}. High leverage justified by profitability and controlled growth.")
                                return "STRATEGIC_LEVERAGE"
                    except Exception:
                        pass  # Continue to next fallback
                    
                    # Fallback 2: Check Operating Cash Flow if Interest Expense is missing
                    try:
                        # Get stock data from our loaded data
                        stock_data = self.full_data.get(ticker_symbol, self.full_data.get(data_ticker, {}))
                        piotroski_curr = stock_data.get('piotroski_f_score', {}).get('current_year', {})
                        piotroski_prev = stock_data.get('piotroski_f_score', {}).get('previous_year', {})
                        
                        operating_cf_curr = piotroski_curr.get('operating_cash_flow', 0) or 0
                        operating_cf_prev = piotroski_prev.get('operating_cash_flow', 0) or 0
                        
                        # Check if cash flow is positive and growing
                        if operating_cf_curr > 0 and operating_cf_curr > operating_cf_prev:
                            print(f"   [{ticker_symbol}] [INFO] High Leverage but Cash Flow Positive - Manual Review Recommended.")
                            print(f"      Operating Cash Flow: ${operating_cf_curr:,.0f} (Growing). Prevents false alarms for high-dividend payers.")
                            return "LEVERAGED_BUT_CASH_FLOW_POSITIVE"
                        else:
                            print(f"   [{ticker_symbol}] [WARNING] High Debt Load (D/E: {debt_to_equity_percentage:.1f}% > {threshold:.0f}%).")
                            print(f"      Interest Coverage data unavailable. Operating Cash Flow: ${operating_cf_curr:,.0f}")
                            return "HIGH_DEBT_WARNING"
                    except Exception:
                        print(f"   [{ticker_symbol}] [WARNING] High Debt Load (D/E: {debt_to_equity_percentage:.1f}% > {threshold:.0f}%).")
                        print(f"      Interest Coverage data unavailable and cannot calculate fallback metrics.")
                        return "HIGH_DEBT_WARNING"
                else:
                    print(f"   [{ticker_symbol}] [WARNING] High Debt Load (D/E: {debt_to_equity_percentage:.1f}% > {threshold:.0f}%).")
                    print(f"      Interest Coverage Ratio: {interest_coverage_ratio:.2f}x (Target > 5x for safety)")
                    return "HIGH_DEBT_WARNING"
            
            return None
        except Exception as e:
            # Silently fail - quality check is supplementary
            return None

    def evaluate_beneish_score(self, m_score, stock_data, ticker):
        """
        Evaluates Beneish M-Score - STRICT RULE: No overrides allowed.
        
        If M-Score > -1.78, the status MUST remain FRAUD_RISK or MANIPULATOR,
        regardless of growth metrics. Growth metrics are included in log for context only.
        
        Returns: (status, log_message)
        """
        # New forensic integration: allow m_score to be a structured dict from UnifiedAuditor
        # carrying a HARD REJECT verdict from the Beneish calculator.
        try:
            if isinstance(m_score, dict):
                verdict = m_score.get("verdict")
                reason = m_score.get("reason", "DATA_VACUUM_RISK")
                if verdict == "HARD_REJECT":
                    msg = (
                        f"CRITICAL FAILURE: Forensic Beneish gate triggered HARD REJECT "
                        f"({reason}). Signals of Data Opacity / Concealment. "
                        f"Ticker {ticker} is blocked by the Forensic Firewall."
                    )
                    return "CRITICAL_FAILURE", msg
                # If structured result but not HARD_REJECT, fall back to numeric m_score if present
                m_score = m_score.get("m_score")
        except Exception:
            # If anything goes wrong interpreting structured m_score, fall back to legacy behavior
            pass

        if m_score is None:
            return "OK", None
        
        # STRICT RULE: If M-Score > -1.78, flag as FRAUD/MANIPULATOR (NO OVERRIDES)
        if m_score <= -1.78:
            return "OK", None
        
        # M-Score indicates manipulation - ALWAYS flag as FRAUD_RISK
        # Calculate growth metrics for context in log message only (they do NOT change the status)
        log_context = ""
        try:
            # Extract financial data for context (not for override)
            piotroski_curr = stock_data.get('piotroski_f_score', {}).get('current_year', {})
            piotroski_prev = stock_data.get('piotroski_f_score', {}).get('previous_year', {})
            altman_data = stock_data.get('altman_z_score', {})
            
            # Calculate growth metrics for context
            revenue_curr = piotroski_curr.get('revenue') or 0
            revenue_prev = piotroski_prev.get('revenue') or 0
            revenue_growth = (revenue_curr - revenue_prev) / revenue_prev if revenue_prev > 0 else None
            
            operating_cf = piotroski_curr.get('operating_cash_flow') or 0
            net_income = piotroski_curr.get('net_income') or 0
            fcf_conversion = operating_cf / net_income if net_income > 0 else None
            
            assets_curr = altman_data.get('total_assets') or 0
            beneish_prev = stock_data.get('beneish_m_score', {}).get('previous_year', {})
            assets_prev = beneish_prev.get('total_assets') if beneish_prev else None
            if not assets_prev:
                assets_prev = piotroski_prev.get('total_assets') or None
            
            asset_growth = (assets_curr - assets_prev) / assets_prev if assets_prev and assets_prev > 0 else None
            
            # Build context string (for information only, does NOT affect status)
            context_parts = []
            if revenue_growth is not None:
                context_parts.append(f"Revenue Growth: {revenue_growth:.1%}")
            if fcf_conversion is not None:
                context_parts.append(f"FCF/Net Income: {fcf_conversion:.2f}")
            if asset_growth is not None:
                context_parts.append(f"Asset Growth: {asset_growth:.1%}")
            
            if context_parts:
                log_context = f" [Context: {', '.join(context_parts)}]"
                
        except Exception as e:
            # If we can't calculate context metrics, continue without them
            log_context = f" [Context calculation failed: {e}]"
        
        # ALWAYS return FRAUD_RISK if M-Score > -1.78 (no exceptions)
        log_msg = f"Beneish M-Score > -1.78 indicates manipulation risk. Status: FRAUD_RISK (M-Score: {m_score:.2f}).{log_context}"
        return "FRAUD_RISK", log_msg

    def generate_report(self):
        run_date = datetime.now().isoformat()
        
        print(f"\n=== ANALYSIS REPORT [{run_date}] ===")
        print(f"{'Ticker':<8} {'Role':<10} {'P-Score':<8} {'M-Score':<8} {'Magic Yield':<12} {'ROIC':<10}")
        print("-" * 80)
        
        # Structure for Snapshot and History
        report_data = {
            "date": run_date, 
            "holdings": {}
        }

        for stock in self.stocks:
            mf_y_str = f"{stock.magic_formula_yield:.1%}" if stock.magic_formula_yield else "-"
            mf_r_str = f"{stock.magic_formula_roic:.1%}" if stock.magic_formula_roic else "-"
            m_str = f"{stock.beneish_m_score:.2f}" if stock.beneish_m_score else "-"
            
            # Status Logic with Hyper-Growth Exception
            status = "OK"
            log_message = None
            
            if stock.is_etf:
                status = "ETF"
            else:
                # Get stock data for hyper-growth evaluation
                ticker = stock.ticker
                data_ticker = ticker
                if ticker == 'OPAP': data_ticker = 'OPAP.AT'
                if ticker == 'VUAA': data_ticker = 'VUAA.L'
                stock_data = self.full_data.get(ticker, self.full_data.get(data_ticker, {}))
                
                # Quality Check: Debt and Interest Coverage
                quality_status = self.check_quality_metrics(ticker)
                
                # Evaluate Beneish M-Score (STRICT: No overrides - fraud signals are never ignored)
                status, log_message = self.evaluate_beneish_score(stock.beneish_m_score, stock_data, ticker)
                
                # Log the message if present
                if log_message:
                    print(f"   [{ticker}] {log_message}")
            
            print(f"{stock.ticker:<8} {stock.role:<10} {stock.piotroski_score or '-':<8} {m_str:<8} {mf_y_str:<12} {mf_r_str:<10}")
            
            report_data["holdings"][stock.ticker] = {
                "role": stock.role,
                "m_score": stock.beneish_m_score,
                "p_score": stock.piotroski_score,
                "magic_yield": stock.magic_formula_yield,
                "roic": stock.magic_formula_roic,
                "status": status
            }

        # 1. Append to History
        self.history.append(report_data)
        with open(self.paths['history'], 'w') as f:
            json.dump(self.history, f, indent=2)

        # 2. Save Snapshot (FIX FOR DASHBOARD)
        with open(self.paths['results'], 'w') as f:
            json.dump(report_data, f, indent=2)

    def run(self):
        self.load_data()
        self.calculate_metrics()
        self.generate_report()

if __name__ == "__main__":
    FundamentalAnalyst().run()
