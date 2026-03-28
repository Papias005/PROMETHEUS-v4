#!/usr/bin/env python3
"""
Scientific Portfolio Optimizer
Implements:
1. Hierarchical Risk Parity (HRP) - Lopez de Prado [Source: 82, 83]
2. CVaR (Conditional Value at Risk) Analysis [Source: 131]
3. Threshold Rebalancing Logic [Source: 164]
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

# Establish absolute base directory dynamically
BASE_DIR = parent_dir # Consistent with existing parent_dir

# Define absolute paths for all critical state files
PORTFOLIO_PATH = os.path.join(BASE_DIR, 'config', 'portfolio.json')
RESULTS_PATH = os.path.join(BASE_DIR, 'data', 'analysis_results.json')
MACRO_STATUS_PATH = os.path.join(BASE_DIR, 'data', 'macro_status.json')
CONFIG_PATH = os.path.join(BASE_DIR, 'config', 'config.json')
HISTORY_PATH = os.path.join(BASE_DIR, 'data', 'market_data_history.json')
# --------------------------------

import json
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform
from datetime import datetime
from typing import Optional
import warnings

warnings.filterwarnings('ignore')

# Import sklearn for covariance denoising
try:
    from sklearn.covariance import ledoit_wolf, shrunk_covariance, empirical_covariance
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("[WARN] sklearn not available. Covariance denoising disabled. Install: pip install scikit-learn")

# Import yfinance for dynamic sector lookup
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

class PortfolioOptimizer:
    # Sector-specific volatility caps (annualized, as decimal)
    SECTOR_RISK_CAPS = {
        # 45% Cap
        "Technology": 0.45,
        "Communication Services": 0.45,
        "Consumer Discretionary": 0.45,
        "Consumer Cyclical": 0.45,
        
        # 35% Cap
        "Healthcare": 0.35,
        "Energy": 0.35,
        "Financials": 0.35,
        "Financial Services": 0.35,
        
        # 20% Cap
        "Consumer Staples": 0.20,
        "Consumer Defensive": 0.20,
        "Utilities": 0.20,
        "Real Estate": 0.20,
        
        # Others fallback or specified at 25%
        "Industrials": 0.25,
        "Basic Materials": 0.25
    }
    DEFAULT_CAP = 0.25  # Fallback for unknown sectors
    PENALTY_FACTOR = 10.0  # Lambda for quadratic penalty

    def __init__(self):
        self.load_config()
        self.regime_lookback_windows = {
            "Regime_1_Goldilocks": 252,   # 1 year (stable regime)
            "Regime_2_Reflation": 126,    # 6 months (transition regime)
            "Regime_3_Stagflation": 84,   # ~3 months (high volatility)
            "Regime_4_Recession": 63,     # ~3 months (high sensitivity)
        }
        self.entropy_guard_max_weight = 0.333  # 33.3% maximum weight per asset
        
    def load_config(self):
        try:
            # Use absolute path for config.json
            with open(CONFIG_PATH, 'r') as f:
                self.config = json.load(f)
        except FileNotFoundError:
            print(f"[ERROR] {CONFIG_PATH} missing")
    
    def load_regime(self) -> str:
        """
        Load economic regime from macro_status.json.
        
        Returns:
            Regime name (e.g., "Regime_2_Reflation") or "Regime_1_Goldilocks" as default
        """
        try:
            if os.path.exists(MACRO_STATUS_PATH):
                with open(MACRO_STATUS_PATH, 'r') as f:
                    macro_status = json.load(f)
                    regime = macro_status.get('regime_name', 'Regime_1_Goldilocks')
                    return regime
        except Exception as e:
            print(f"[WARN] Could not load {MACRO_STATUS_PATH}: {e}. Using default regime.")
        
        return "Regime_1_Goldilocks"  # Default fallback
    
    def get_regime_lookback_window(self, regime: str) -> int:
        """
        Get adaptive lookback window based on economic regime.
        
        Args:
            regime: Economic regime name
        
        Returns:
            Lookback window in trading days
        """
        return self.regime_lookback_windows.get(regime, 252)  # Default to 252 days
            
    def load_prices(self):
        """Load historical adjusted close prices."""
        try:
            # Use absolute path for market_data_history.json
            with open(HISTORY_PATH, 'r') as f:
                data = json.load(f)
            
            df = pd.DataFrame.from_dict(data, orient='index')
            df.index = pd.to_datetime(df.index)
            return df.sort_index()
        except FileNotFoundError:
            print(f"[ERROR] History file not found at {HISTORY_PATH}. Run price_fetcher.py first.")
            return None

    def get_returns(self, prices, lookback_window: Optional[int] = None):
        """
        Get returns with optional lookback window for regime-adaptive optimization.
        
        Args:
            prices: DataFrame with price data
            lookback_window: Optional lookback window in days (if None, uses all data)
        
        Returns:
            DataFrame of returns
        """
        returns = prices.pct_change().dropna()
        
        if lookback_window is not None and len(returns) > lookback_window:
            # Use only the most recent N days
            returns = returns.tail(lookback_window)
        
        return returns
    
    def get_portfolio_returns(self, prices, weights):
        """
        Calculate portfolio returns from price dataframe and weights.
        
        Args:
            prices: DataFrame with price data
            weights: Series or dict with weights
            
        Returns:
            Series of portfolio returns
        """
        returns = self.get_returns(prices)
        # Convert weights to array in same order as returns columns
        if isinstance(weights, dict):
            w = np.array([weights.get(col, 0) for col in returns.columns])
        else:
            w = np.array(weights)
        return returns.dot(w)
    
    def calculate_sortino_ratio(self, prices, weights, risk_free_rate=None):
        """
        Calculate Sortino Ratio for a portfolio.
        
        Sortino Ratio = (Expected Return - Risk Free Rate) / Downside Deviation
        
        Args:
            prices: DataFrame with price data
            weights: Series or dict with portfolio weights
            risk_free_rate: Annual risk-free rate (if None, loads from config)
            
        Returns:
            Sortino Ratio as float, or None if calculation fails
        """
        # Load risk-free rate from config if not provided
        if risk_free_rate is None:
            try:
                risk_free_rate = self.config.get('risk_free_rates', {}).get('us', 0.0402)
            except:
                risk_free_rate = 0.0402  # Default fallback
        
        try:
            # Get portfolio returns
            port_returns = self.get_portfolio_returns(prices, weights)
            
            if len(port_returns) == 0:
                return None
            
            # Calculate annualized portfolio return
            # Use the same period as volatility calculation (max of 20d/60d)
            if len(port_returns) >= 60:
                period_returns = port_returns.tail(60)
            elif len(port_returns) >= 20:
                period_returns = port_returns.tail(20)
            else:
                period_returns = port_returns
            
            # Annualized return (geometric mean)
            if len(period_returns) > 0:
                total_return = (1 + period_returns).prod() - 1
                days = len(period_returns)
                annualized_return = (1 + total_return) ** (252.0 / days) - 1
            else:
                return None
            
            # Calculate Downside Deviation
            # Convert annual risk-free rate to daily
            daily_rf = risk_free_rate / 252.0 if risk_free_rate > 0 else 0.0
            
            # Calculate excess returns
            excess_returns = port_returns - daily_rf
            
            # Only consider negative excess returns (downside)
            downside_returns = excess_returns[excess_returns < 0]
            
            if len(downside_returns) == 0:
                # No downside returns, cannot calculate Sortino
                return None
            
            # Calculate downside variance (mean of squared negative returns)
            downside_variance = (downside_returns ** 2).mean()
            
            # Annualize downside deviation
            downside_dev = np.sqrt(downside_variance) * np.sqrt(252)
            
            if downside_dev == 0:
                return None
            
            # Calculate Sortino Ratio
            excess_return = annualized_return - risk_free_rate
            sortino_ratio = excess_return / downside_dev
            
            return sortino_ratio
            
        except Exception as e:
            # Return None on any error
            return None

    def get_cvar(self, returns, confidence_level=0.05):
        """
        Calculate Conditional Value at Risk (Expected Shortfall).
        Superior to VaR for tail risk measurement [Source: 131].
        """
        if isinstance(returns, pd.Series) or isinstance(returns, pd.DataFrame):
            # Calculate daily losses
            losses = -returns
            # Calculate VaR threshold
            var_threshold = losses.quantile(1 - confidence_level)
            # Calculate CVaR (mean of losses exceeding VaR)
            cvar = losses[losses >= var_threshold].mean()
            if isinstance(cvar, pd.Series):
                 return cvar
            return cvar if not np.isnan(cvar) else 0.0
        return 0.0

    # --- HRP ALGORITHM IMPLEMENTATION [Source: 84-94] ---
    
    def get_linkage(self, cov, method='ward'):
        """Step 1: Hierarchical Clustering using Ward's method [Source: 87]."""
        corr = cov.corr()
        # Distance matrix based on correlation
        dist = np.sqrt(0.5 * (1 - corr))
        # Ensure symmetric and zero diagonal (numerical stability)
        np.fill_diagonal(dist.values, 0)
        link = sch.linkage(squareform(dist), method=method)
        return link

    def get_quasi_diag(self, link):
        """Step 2: Quasi-Diagonalization (Sort matrix by cluster) [Source: 89]."""
        link = link.astype(int)
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
        num_items = link[-1, 3]
        
        while sort_ix.max() >= num_items:
            sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = df0.values - num_items
            sort_ix[i] = link[j, 0]
            df0 = pd.Series(link[j, 1], index=i + 1)
            sort_ix = pd.concat([sort_ix, df0])
            sort_ix = sort_ix.sort_index()
            sort_ix.index = range(sort_ix.shape[0])
            
        return sort_ix.tolist()

    def get_rec_bisection(self, cov, sort_ix):
        """Step 3: Recursive Bisection (Allocate weights) [Source: 91]."""
        w = pd.Series(1.0, index=sort_ix)
        c_items = [sort_ix]
        
        while len(c_items) > 0:
            # Split clusters in half
            c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
            
            for i in range(0, len(c_items), 2):
                c_items0 = c_items[i]
                c_items1 = c_items[i + 1]
                
                c_var0 = self.get_cluster_var(cov, c_items0)
                c_var1 = self.get_cluster_var(cov, c_items1)
                
                alpha = 1 - c_var0 / (c_var0 + c_var1)
                w[c_items0] *= alpha
                w[c_items1] *= 1 - alpha
                
        return w

    def get_cluster_var(self, cov, c_items):
        """Calculate variance of a cluster."""
        cov_slice = cov.loc[c_items, c_items]
        # Inverse variance allocation within cluster for local calculation
        w = 1 / np.diag(cov_slice) 
        w /= w.sum()
        return np.dot(np.dot(w.T, cov_slice), w)

    # --- Sector-aware volatility penalty ---
    def apply_volatility_penalty(self, ticker: str, realized_vol: float, sector: str = None) -> float:
        """
        Apply quadratic penalty to realized volatility if it breaches sector cap.
        
        Args:
            ticker: Asset ticker (for logging/debugging if needed)
            realized_vol: Annualized volatility (decimal, e.g., 0.25 for 25%)
            sector: Sector name. If None, uses DEFAULT_CAP.
        
        Returns:
            Penalized annualized volatility.
        """
        cap = self.SECTOR_RISK_CAPS.get(sector, self.DEFAULT_CAP)
        if realized_vol is None or realized_vol <= 0:
            return realized_vol or 0.0
        
        excess = max(0.0, (realized_vol / cap) - 1.0)
        penalized_vol = realized_vol * (1.0 + self.PENALTY_FACTOR * (excess ** 2))
        return penalized_vol

    def _get_sector_for_ticker(self, portfolio_ticker: str, analysis_data: dict = None) -> str:
        """
        Find sector for a ticker from multiple sources:
        1. Portfolio metadata (portfolio.json)
        2. analysis_results.json
        3. Dynamic lookup via yfinance (fallback)
        
        Returns:
            Sector name string or None if not found
        """
        # First, check portfolio metadata if available
        if hasattr(self, 'portfolio'):
            for item in self.portfolio:
                if item.get('ticker') == portfolio_ticker:
                    if item.get('sector'):
                        return item.get('sector')
                    break
        
        # Next, check analysis_results.json if provided
        if analysis_data and portfolio_ticker in analysis_data:
            sector = analysis_data[portfolio_ticker].get('sector') or analysis_data[portfolio_ticker].get('Sector')
            if sector:
                return sector
        
        # Final fallback: Dynamic lookup via yfinance
        if YFINANCE_AVAILABLE:
            try:
                # YFinance Ticker Formatting Fix
                if portfolio_ticker in ['BRK.B', 'BF.B']:
                    yf_ticker_name = portfolio_ticker.replace('.', '-')
                else:
                    yf_ticker_name = portfolio_ticker # Preserve .AT, .L, .DE, etc.
                
                ticker_obj = yf.Ticker(yf_ticker_name)
                info = ticker_obj.info
                sector = info.get('sector')
                if sector:
                    return sector
            except Exception:
                # Silently fail - return None if lookup fails
                pass
        
        return None

    def optimize_hrp(self):
        # Initialize variables to prevent UnboundLocalError
        existing_blacklist = []
        
        # CRITICAL: Load portfolio.json and extract ONLY currently held tickers (Absolute Path Fix)
        try:
            with open(PORTFOLIO_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle both new (dict) and old (list) formats
            if isinstance(data, dict) and 'holdings' in data:
                self.portfolio = data['holdings']
            elif isinstance(data, dict) and 'positions' in data: # Support ibkr_bridge format
                self.portfolio = []
                for t, info in data['positions'].items():
                    info['ticker'] = t
                    self.portfolio.append(info)
            elif isinstance(data, list):
                self.portfolio = data
            else:
                raise ValueError(f"Invalid {PORTFOLIO_PATH} structure")
            
            # CRITICAL: Filter out any entries without a 'ticker' (like cash metadata if present in list)
            self.portfolio = [item for item in self.portfolio if 'ticker' in item and item['ticker'] not in ['CASH', 'CASH.EUR']]
            
            # Extract ONLY tickers with quantity > 0 (currently owned)
            owned_tickers = [item['ticker'] for item in self.portfolio if item.get('quantity', 0) > 0]
            
            if not owned_tickers:
                print("[ERROR] No owned assets found in portfolio.json")
                return
            
            print(f"[INFO] Optimizing ONLY currently owned assets: {', '.join(owned_tickers)}")
            print(f"[INFO] Total assets to optimize: {len(owned_tickers)}\n")
            
        except Exception as e:
            print(f"[ERROR] Could not load portfolio: {e}")
            return
        
        # Load prices and filter to ONLY owned tickers
        prices = self.load_prices()
        if prices is None or prices.empty: 
            print("[ERROR] No price data loaded.")
            return
        
        # CRITICAL: Filter prices to ONLY include owned tickers
        # Apply ticker mapping to match price data columns
        ticker_mapping = self.config.get('ticker_mapping', {})
        
        # Find which columns in prices correspond to owned tickers
        # Ticker mapping: original -> normalized (e.g., "OPAP" -> "OPAP.AT")
        available_tickers = []
        price_to_portfolio_ticker = {}  # Map price column ticker -> portfolio ticker name
        
        for portfolio_ticker in owned_tickers:
            # Check if ticker exists directly in prices
            if portfolio_ticker in prices.columns:
                available_tickers.append(portfolio_ticker)
                price_to_portfolio_ticker[portfolio_ticker] = portfolio_ticker
            else:
                # Check if portfolio ticker is a normalized value, find original
                found = False
                for orig_ticker, norm_ticker in ticker_mapping.items():
                    if norm_ticker == portfolio_ticker and orig_ticker in prices.columns:
                        available_tickers.append(orig_ticker)
                        price_to_portfolio_ticker[orig_ticker] = portfolio_ticker
                        found = True
                        break
                
                if not found:
                    print(f"[WARNING] No price data found for {portfolio_ticker}")
        
        if not available_tickers:
            print(f"[ERROR] None of the owned tickers have price data available.")
            print(f"Owned tickers: {owned_tickers}")
            print(f"Available price data columns: {list(prices.columns)}")
            return
        
        # Filter prices to ONLY owned tickers (using price column names)
        prices = prices[available_tickers]
        
        # Store mapping for later use in output normalization
        self.price_to_portfolio_ticker = price_to_portfolio_ticker
        
        # --- REGIME-ADAPTIVE LOOKBACK WINDOW ---
        regime = self.load_regime()
        lookback_window = self.get_regime_lookback_window(regime)
        print(f"[REGIME] Detected regime: {regime}")
        print(f"[REGIME] Using adaptive lookback window: {lookback_window} trading days ({lookback_window/252:.1f} years)")
        
        returns = self.get_returns(prices, lookback_window=lookback_window)
        
        if len(returns) < 20:
            print(f"[WARN] Insufficient returns data after lookback window: {len(returns)} days (minimum 20 required)")
            print(f"[WARN] Proceeding with available data, but results may be unstable.")
        
        # --- SECURITY PROTOCOL (REWRITTEN) ---
        # Initialize security lists
        valid_tickers = []
        blacklisted_tickers = []
        graylisted_tickers = []
        analysis_data = None
        
        # Load analysis results (Absolute Path Fix)
        try:
            with open(RESULTS_PATH, 'r') as f:
                analysis_data = json.load(f)
        except FileNotFoundError:
            print(f"[INFO] {RESULTS_PATH} not found. Proceeding without security filters.")
            analysis_data = {}
        except Exception as e:
            print(f"[INFO] Failed to load {RESULTS_PATH}: {e}. Proceeding without security filters.")
            analysis_data = {}
        
        # Apply security protocol to each owned ticker
        print("\n[SECURITY PROTOCOL] Initiating Forensic Scan...")
        for ticker in available_tickers:
            # Map price column ticker back to portfolio ticker name for lookup
            portfolio_ticker = price_to_portfolio_ticker.get(ticker, ticker)
            
            # --- CRITICAL FIX: STATE RESET ---
            # Explicitly reset state variables for every iteration to prevent leakage
            fraud_risk = "UNKNOWN"
            status = "UNKNOWN"
            verdict = "UNKNOWN"
            
            # Get analysis data for this ticker
            holdings = analysis_data.get("holdings", {})
            holding_data = holdings.get(portfolio_ticker, {})
            if not holding_data and portfolio_ticker != ticker:
                # Try with price column ticker name as fallback
                holding_data = holdings.get(ticker, {})
            
            if holding_data:
                fraud_risk = holding_data.get("fraud_risk", "UNKNOWN")
                status = holding_data.get("status", "UNKNOWN")
                verdict = holding_data.get("verdict", "UNKNOWN")
            
            # Identify ETFs/Indexes (Whitelist bypass)
            is_etf = False
            # Check price ticker
            if ticker.endswith('.L') or ticker.startswith('SPY') or ticker.startswith('QQQ') or ticker.startswith('VUAA'):
                is_etf = True
            
            # DEBUG LOG
            print(f"  > Scanning {portfolio_ticker}: Status={status}, Risk={fraud_risk}, Verdict={verdict}")
            
            # RULE 0: ETF BYPASS
            if is_etf:
                print(f"    [BYPASS] {portfolio_ticker} is an ETF/Index. Bypassing forensic penalty -> VALID")
                if ticker not in valid_tickers:
                    valid_tickers.append(ticker)
                continue
            
            # RULE 1: EXPLICIT WHITELIST (Hyper-Growth Exception)
            # This MUST be checked FIRST to override any blacklist conditions
            if fraud_risk == "HYPER_GROWTH_WARNING" or status == "SPECULATIVE" or verdict == "SPECULATIVE" or verdict in ["SPECULATIVE BUY", "STRATEGIC BUY"]:
                if fraud_risk == "HYPER_GROWTH_WARNING":
                    print(f"    [OVERRIDE] {portfolio_ticker} Accepted -> GRAYLIST (Hyper-Growth Protocol)")
                    if ticker not in graylisted_tickers:
                        graylisted_tickers.append(ticker)
                else:
                    print(f"    [ACCEPT] {portfolio_ticker} -> VALID (AI Approved)")
                    if ticker not in valid_tickers:
                        valid_tickers.append(ticker)
                continue  # Skip further checks
            
            # RULE 2: CRITICAL FAILURE (Blacklist)
            if status in ["HARD_REJECT", "FRAUD", "FAIL"] or fraud_risk in ["CRITICAL_HIGH", "MANIPULATOR", "FRAUD_ALERT"] or verdict == "HARD REJECT":
                print(f"    [BLOCK] {portfolio_ticker} Rejected -> BLACKLIST (Critical Failure)")
                if ticker not in blacklisted_tickers:
                    blacklisted_tickers.append(ticker)
                continue
            
            # RULE 3: DEFAULT ACCEPT
            if ticker not in valid_tickers:
                valid_tickers.append(ticker)
                print(f"    [ACCEPT] {portfolio_ticker} -> VALID (No security flags)")
        
        # Summary
        print(f"\n[SECURITY PROTOCOL] Scan Complete:")
        print(f"  - Valid: {len(valid_tickers)} ticker(s)")
        print(f"  - Graylisted: {len(graylisted_tickers)} ticker(s) (Capped at 7%)")
        print(f"  - Blacklisted: {len(blacklisted_tickers)} ticker(s) (Excluded)")
        
        # Use the security lists
        blacklist = blacklisted_tickers
        graylist = graylisted_tickers
        
        # Apply blacklist filter: Remove blacklisted tickers from returns DataFrame
        # blacklist already contains price column ticker names from security protocol
        existing_blacklist = blacklist.copy()  # Already in price column format
        
        if existing_blacklist:
            print(f"\n[SECURITY PROTOCOL] Removing {len(existing_blacklist)} blacklisted asset(s) from optimization:")
            for ticker in existing_blacklist:
                portfolio_name = price_to_portfolio_ticker.get(ticker, ticker)
                print(f"  - {portfolio_name} (BLACKLISTED)")
            
            # Drop blacklisted columns from returns DataFrame
            returns = returns.drop(columns=existing_blacklist)
            
            # Ensure we still have data after filtering
            if returns.empty or len(returns.columns) == 0:
                print("[ERROR] All assets were filtered out. Cannot proceed with optimization.")
                return
            
            print(f"[INFO] Optimization proceeding with {len(returns.columns)} asset(s) ({len(valid_tickers)} valid + {len(graylist)} graylisted).\n")
        else:
            print("[INFO] No blacklisted assets detected. All assets passed security protocol.\n")
        
        # CRITICAL: Graylisted assets are WHITELISTED and remain in optimization
        # They participate in HRP allocation but will be capped at 7% post-optimization
        # DO NOT drop graylisted tickers from returns DataFrame - they are valid for optimization
        # CRITICAL: Map graylist tickers to price column ticker names for later use
        graylist_price_tickers = []
        for graylist_ticker in graylist:
            if graylist_ticker in returns.columns:
                graylist_price_tickers.append(graylist_ticker)
            else:
                # Check if graylist ticker is a normalized value, find corresponding price column ticker
                for price_ticker, portfolio_ticker in price_to_portfolio_ticker.items():
                    if portfolio_ticker == graylist_ticker:
                        if price_ticker in returns.columns:
                            graylist_price_tickers.append(price_ticker)
                        break
        graylist = graylist_price_tickers  # Use price column ticker names for graylist
        
        # Verify graylisted assets are still in returns (they should be - not dropped)
        if graylist:
            graylist_in_returns = [t for t in graylist if t in returns.columns]
            if len(graylist_in_returns) != len(graylist):
                missing = set(graylist) - set(graylist_in_returns)
                print(f"[WARN] Some graylisted tickers not found in returns: {missing}")
            else:
                print(f"[INFO] All {len(graylist)} graylisted asset(s) included in optimization (will be capped at 7%)")
        
        # --- COVARIANCE DENOISING: Ledoit-Wolf Shrinkage ---
        # This eliminates "Cluster Instability" by shrinking the covariance matrix
        # towards a well-conditioned target, reducing estimation error.
        print(f"\n[COVARIANCE] Calculating covariance matrix...")
        
        if SKLEARN_AVAILABLE and len(returns) > 0 and len(returns.columns) > 1:
            try:
                # Convert returns to numpy array for Ledoit-Wolf
                returns_array = returns.values
                
                # Apply Ledoit-Wolf shrinkage to get the empirical optimal scalar
                _, optimal_shrinkage = ledoit_wolf(returns_array)
                
                # Introduce Regime-Adaptive Shrinkage Modifier
                regime_modifier = 1.0
                if regime in ['Regime_2_Reflation', 'Regime_1_Bull', 'Regime_1_Goldilocks']:
                    regime_modifier = 0.5
                    print(f"[COVARIANCE] Regime '{regime}': Reducing constraint. HRP Shrinkage Multiplier 0.5x to favor momentum.")
                elif regime in ['Regime_3_Deflation', 'Regime_3_Stagflation', 'Regime_4_Bear', 'Regime_4_Recession']:
                    regime_modifier = 1.5
                    print(f"[COVARIANCE] Regime '{regime}': Increasing constraint. HRP Shrinkage Multiplier 1.5x to force diversification.")
                
                # Apply modifier and bound strictly between 0.01 and 0.99
                adjusted_shrinkage = optimal_shrinkage * regime_modifier
                adjusted_shrinkage = max(0.01, min(0.99, adjusted_shrinkage))
                
                # Re-calculate covariance using the adjusted shrinkage parameter
                emp_cov = empirical_covariance(returns_array)
                shrunk_cov = shrunk_covariance(emp_cov, shrinkage=adjusted_shrinkage)
                shrinkage = adjusted_shrinkage
                
                # Convert back to DataFrame
                cov = pd.DataFrame(
                    shrunk_cov,
                    index=returns.columns,
                    columns=returns.columns
                )
                
                print(f"[COVARIANCE] Ledoit-Wolf shrinkage applied: {shrinkage:.4f} (lower = more shrinkage)")
                print(f"[COVARIANCE] Shrinkage reduces estimation error and stabilizes clustering.")
            except Exception as e:
                print(f"[WARN] Ledoit-Wolf shrinkage failed: {e}. Using sample covariance.")
                cov = returns.cov()
        else:
            if not SKLEARN_AVAILABLE:
                print(f"[WARN] sklearn not available. Using sample covariance (no denoising).")
            else:
                print(f"[WARN] Insufficient data for Ledoit-Wolf. Using sample covariance.")
            cov = returns.cov()
        
        # --- SECTOR-SPECIFIC VOLATILITY CAPS WITH QUADRATIC PENALTY ---
        # Apply penalty BEFORE clustering to ensure HRP algorithm automatically reduces
        # weights for assets exceeding their sector volatility caps.
        # The penalty modifies the covariance matrix diagonal (variance), which then
        # affects correlation, clustering, and recursive bisection allocation.
        annualized_std = returns.std() * np.sqrt(252)
        penalty_applied_count = 0
        
        for price_ticker in cov.columns:
            realized_vol = annualized_std.get(price_ticker, 0.0)
            portfolio_ticker = price_to_portfolio_ticker.get(price_ticker, price_ticker)
            sector = self._get_sector_for_ticker(portfolio_ticker, analysis_data)
            
            # Get sector cap for logging
            sector_cap = self.SECTOR_RISK_CAPS.get(sector, self.DEFAULT_CAP) if sector else self.DEFAULT_CAP
            
            penalized_vol = self.apply_volatility_penalty(price_ticker, realized_vol, sector)
            
            # Log if penalty was applied (volatility exceeded cap)
            if penalized_vol > realized_vol + 1e-6:
                penalty_applied_count += 1
                excess_pct = ((realized_vol / sector_cap) - 1.0) * 100 if sector_cap > 0 else 0
                print(f"[RISK CAP] {portfolio_ticker} ({sector or 'Unknown'}): Vol {realized_vol:.1%} exceeds cap {sector_cap:.1%} (+{excess_pct:.1f}%) - Penalty applied")
            
            if penalized_vol and penalized_vol > 0:
                # Convert penalized annualized volatility back to daily variance
                penalized_var_daily = (penalized_vol / np.sqrt(252)) ** 2
                cov.at[price_ticker, price_ticker] = penalized_var_daily
        
        if penalty_applied_count > 0:
            print(f"[RISK CAP] Applied volatility penalty to {penalty_applied_count} asset(s) exceeding sector caps\n")
        
        # Recompute correlation matrix from penalized covariance
        stds = np.sqrt(np.diag(cov))
        with np.errstate(divide='ignore', invalid='ignore'):
            corr_values = cov.values / np.outer(stds, stds)
        corr = pd.DataFrame(corr_values, index=cov.index, columns=cov.columns).fillna(0)
        
        # 1. Clustering
        link = self.get_linkage(corr)
        
        # 2. Quasi-Diagonalization
        sort_ix_indices = self.get_quasi_diag(link)
        sort_ix = corr.index[sort_ix_indices].tolist()
        
        # 3. Recursive Bisection (Capital Allocation)
        hrp_weights = self.get_rec_bisection(cov, sort_ix)
        hrp_weights = hrp_weights.sort_index()
        
        # CRITICAL: Only process weights for owned tickers (no 0.0% for unowned assets)
        raw_weights = {}
        
        # Add optimized weights from HRP algorithm (only for owned tickers)
        for ticker, weight in hrp_weights.items():
            raw_weights[ticker] = float(weight)
        
        # --- UNIFIED ITERATIVE CONSTRAINT SOLVER ---
        print(f"\n[CONSTRAINT SOLVER] Applying {self.entropy_guard_max_weight:.0%} Entropy Guard and 7% Graylist Cap...")
        
        GRAYLIST_MAX_WEIGHT = 0.07
        ENTROPY_MAX_WEIGHT = 0.333
        graylisted_set = set(graylist)
        
        while True:
            capped_this_round = False
            total_excess = 0.0
            
            for ticker, weight in list(raw_weights.items()):
                current_cap = GRAYLIST_MAX_WEIGHT if ticker in graylisted_set else ENTROPY_MAX_WEIGHT
                if weight > current_cap + 1e-5:
                    excess = weight - current_cap
                    total_excess += excess
                    raw_weights[ticker] = current_cap
                    capped_this_round = True
            
            if not capped_this_round or total_excess <= 1e-5:
                break  # Equilibrium reached
                
            # Identify receivers strictly below their respective caps
            receivers = {t: w for t, w in raw_weights.items() if w < (GRAYLIST_MAX_WEIGHT if t in graylisted_set else ENTROPY_MAX_WEIGHT) - 1e-5}
            
            if not receivers:
                print(f"[WARNING] Mathematical Limit Reached. Routing overflow to explicitly unallocated CASH_BUFFER.")
                raw_weights['CASH_BUFFER'] = total_excess
                break
                
            total_receiver_weight = sum(receivers.values())
            if total_receiver_weight > 0:
                scale_factor = (total_receiver_weight + total_excess) / total_receiver_weight
                for t in receivers:
                    raw_weights[t] *= scale_factor
            else:
                split = total_excess / len(receivers)
                for t in receivers:
                    raw_weights[t] += split
                    
        # Final Exact Normalization
        current_total = sum(raw_weights.values())
        if abs(current_total - 1.0) > 0.0001:
            for ticker in raw_weights:
                raw_weights[ticker] /= current_total
                
        final_weights = raw_weights
        
        # Determine capped tickers for metadata reporting
        capped_tickers = []
        for ticker, weight in final_weights.items():
            portfolio_ticker = price_to_portfolio_ticker.get(ticker, ticker)
            if ticker in graylisted_set and weight >= GRAYLIST_MAX_WEIGHT - 0.01:
                capped_tickers.append({
                    "ticker": ticker,
                    "capped_weight": weight,
                    "reason": "Graylist Cap (Max 7% for SPECULATIVE/HYPER_GROWTH)"
                })
                print(f"  [CONSTRAINT] {portfolio_ticker}: Capped at Graylist Limit (~7%)")
            elif weight >= ENTROPY_MAX_WEIGHT - 0.01:
                capped_tickers.append({
                    "ticker": ticker,
                    "capped_weight": weight,
                    "reason": "Entropy Guard (Max 40% Base Cap)"
                })
                print(f"  [CONSTRAINT] {portfolio_ticker}: Capped at Entropy Limit (~40%)")
        
        # --- OUTPUT GENERATION ---
        
        print("\n=== SCIENTIFIC ALLOCATION (HRP) ===")
        print(f"Goal: Robust Allocation via Clustering [Source: 96]")
        print("-" * 70)
        print(f"{'Ticker':<10} {'HRP Weight':<15} {'CVaR (95%)':<15} {'Contribution'}")
        
        portfolio_cvar = 0
        
        # Calculate approximate portfolio CVaR (assuming perfect correlation for stress test)
        # Proper Portfolio CVaR requires simulation, here we sum weighted individual CVaRs as a proxy/upper bound metric
        
        # Get ticker mapping for display normalization
        ticker_mapping = self.config.get('ticker_mapping', {})
        
        # Create sets for display markers (using price column ticker names for lookup)
        # Note: blacklist/graylist now contain price column ticker names after mapping
        blacklisted_set = set(existing_blacklist)
        graylisted_set = set(graylist)
        
        # CRITICAL: Only output owned assets (final_weights only contains owned assets now)
        for ticker, weight in final_weights.items():
            # Map price column ticker back to portfolio ticker name for display
            display_ticker = self.price_to_portfolio_ticker.get(ticker, ticker)
            
            if ticker in returns.columns:
                ticker_cvar = self.get_cvar(returns[ticker])
                contrib = weight * ticker_cvar
                portfolio_cvar += contrib
                
                # Mark assets in output (check using original ticker, display normalized)
                if ticker in blacklisted_set:
                    status_marker = " [BLACKLISTED]"
                elif ticker in graylisted_set:
                    status_marker = " [GRAYLISTED]"
                else:
                    status_marker = ""
                print(f"{display_ticker:<10} {weight:.2%}          {ticker_cvar:.2%}          {contrib:.4f}{status_marker}")
            else:
                # Ticker not in returns (missing data or blacklisted)
                if ticker in blacklisted_set:
                    status_marker = " [BLACKLISTED]"
                elif ticker in graylisted_set:
                    status_marker = " [GRAYLISTED]"
                else:
                    status_marker = " [NO DATA]"
                print(f"{display_ticker:<10} {weight:.2%}          {'N/A':<15} {'N/A':<15}{status_marker}")
            
        print("-" * 70)
        print(f"Est. Portfolio Tail Risk (Weighted CVaR): {portfolio_cvar:.2%} [Source: 131]")
        print(f"Interpretation: In a worst-case (5%) scenario, expect ~{portfolio_cvar*100:.1f}% daily loss.")
        
        # --- TICKER MAPPING: Normalize tickers before saving ---
        # CRITICAL: Map price column tickers back to portfolio ticker names
        normalized_weights = {}
        for ticker, weight in final_weights.items():
            # Map price column ticker back to portfolio ticker name
            portfolio_ticker = self.price_to_portfolio_ticker.get(ticker, ticker)
            normalized_weights[portfolio_ticker] = weight
        
        # Normalize blacklist and graylist (map price column tickers back to portfolio ticker names)
        normalized_blacklist = [price_to_portfolio_ticker.get(ticker, ticker) for ticker in existing_blacklist]
        normalized_graylist = [price_to_portfolio_ticker.get(ticker, ticker) for ticker in graylist]
        
        # Normalize capped_tickers (map price column tickers back to portfolio ticker names)
        normalized_capped_tickers = []
        for capped_info in capped_tickers:
            price_ticker = capped_info['ticker']
            portfolio_ticker = price_to_portfolio_ticker.get(price_ticker, price_ticker)
            normalized_capped_info = capped_info.copy()
            normalized_capped_info['ticker'] = portfolio_ticker
            normalized_capped_tickers.append(normalized_capped_info)
        
        # Save Optimized Weights (with normalized tickers)
        result = {
            "date": datetime.now().isoformat(),
            "method": "Hierarchical Risk Parity (HRP)",
            "weights": normalized_weights,
            "security_filter": {
                "blacklisted_tickers": normalized_blacklist,
                "blacklist_count": len(normalized_blacklist),
                "graylisted_tickers": normalized_graylist,
                "graylist_count": len(normalized_graylist),
                "capped_tickers": normalized_capped_tickers,
                "capped_count": len(normalized_capped_tickers)
            },
            "metrics": {
                "portfolio_cvar_proxy": portfolio_cvar
            }
        }
        
        alloc_path = os.path.join(parent_dir, 'data', 'allocation_optimization.json')
        with open(alloc_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"[SUCCESS] Optimization results saved to 'allocation_optimization.json'")
        
        # Check Rebalancing (only for owned assets)
        # Pass price_to_portfolio_ticker mapping for correct ticker matching
        self.check_rebalancing(final_weights, price_to_portfolio_ticker)

    def check_rebalancing(self, target_weights, price_to_portfolio_ticker=None):
        """
        Threshold Rebalancing Logic [Source: 164].
        Triggers only if deviation > 5% (to save taxes/fees).
        CRITICAL: Only checks currently owned assets (quantity > 0).
        
        Args:
            target_weights: Dict with price column ticker names as keys
            price_to_portfolio_ticker: Dict mapping price column ticker -> portfolio ticker name
        """
        print("\n=== REBALANCING CHECK (Threshold: 5%) ===")
        
        try:
            # Use self.portfolio if available, otherwise load from file
            if hasattr(self, 'portfolio') and self.portfolio:
                portfolio = self.portfolio
            else:
                with open(self.config['paths']['portfolio'], 'r') as f:
                    data = json.load(f)
                
                # Handle both new (dict) and old (list) formats
                if isinstance(data, dict) and 'holdings' in data:
                    portfolio = data['holdings']
                elif isinstance(data, list):
                    portfolio = data
                else:
                    raise ValueError("Invalid portfolio.json structure")
                
                # CRITICAL: Filter out any entries without a 'ticker' (like cash metadata if present in list)
                portfolio = [item for item in portfolio if 'ticker' in item and item['ticker'] not in ['CASH', 'CASH.EUR']]
            
            # CRITICAL: Filter to ONLY owned assets (quantity > 0)
            owned_holdings = [item for item in portfolio if item.get('quantity', 0) > 0]
            
            if not owned_holdings:
                print("[WARNING] No owned assets found in portfolio.")
                return
            
            # Calculate total current value (only from owned assets)
            total_value = 0.0
            valid_holdings = []
            for item in owned_holdings:
                avg_price = item.get('avg_price')
                # If avg_price is missing, fallback to current_price, then skip
                if avg_price is None:
                    avg_price = item.get('current_price', 0.0)
                    
                if avg_price > 0:
                    total_value += item['quantity'] * avg_price
                    item['_calc_price'] = avg_price
                    valid_holdings.append(item)
                else:
                    print(f"[WARNING] Skipping {item.get('ticker', 'Unknown')} in rebalance check (missing price)")
            
            if total_value == 0:
                print("[WARNING] Portfolio value is zero.")
                return

            print(f"{'Ticker':<10} {'Current %':<12} {'Target %':<12} {'Diff':<10} {'Action'}")
            print("-" * 60)
            
            needs_rebalance = False
            
            # Create reverse mapping: portfolio ticker -> price column ticker
            portfolio_to_price_ticker = {}
            if price_to_portfolio_ticker:
                portfolio_to_price_ticker = {v: k for k, v in price_to_portfolio_ticker.items()}
            
            # CRITICAL: Only check owned assets with valid prices
            for item in valid_holdings:
                portfolio_ticker = item['ticker']
                current_val = item['quantity'] * item['_calc_price']
                current_pct = current_val / total_value
                
                # Map portfolio ticker to price column ticker to find target weight
                price_ticker = portfolio_to_price_ticker.get(portfolio_ticker, portfolio_ticker)
                target_pct = target_weights.get(price_ticker, 0.0)
                
                deviation = abs(current_pct - target_pct)
                
                action = "HOLD"
                if deviation > 0.05: # 5% Threshold [Source: 168]
                    action = "REBALANCE"
                    needs_rebalance = True
                
                print(f"{portfolio_ticker:<10} {current_pct:.1%}       {target_pct:.1%}       {deviation:.1%}      {action}")
            
            print("-" * 60)
            if needs_rebalance:
                print("[VERDICT] Portfolio requires rebalancing (Threshold > 5% exceeded). [Source: 164]")
            else:
                print("[VERDICT] Portfolio is balanced. No action needed (Minimize friction).")
                
        except Exception as e:
            print(f"[ERROR] Rebalancing check failed: {e}")

if __name__ == "__main__":
    PortfolioOptimizer().optimize_hrp()
