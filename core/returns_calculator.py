#!/usr/bin/env python3
"""
Returns Calculator Module
High-precision, research-driven investment return models for MYTRADING system.

Implements:
- CAPM (Capital Asset Pricing Model)
- Gordon Growth Model
- Portfolio Weighted Returns
- Performance Adjustments (Real Returns, CAGR, Expense Ratio Impact)
- Live Data Integration with yfinance
- Multi-ticker Interactive Analysis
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

import logging
import json
from decimal import Decimal, getcontext
from typing import List, Dict, Optional, Tuple
import math

# Set high precision for financial calculations
getcontext().prec = 28

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    logger.warning("yfinance not available. Live data fetching disabled.")


def calculate_capm(beta: float, risk_free_rate: float = 0.035, market_risk_premium: float = 0.0379) -> float:
    """
    Calculate expected return using Capital Asset Pricing Model (CAPM).
    
    Formula: E(R) = R_rf + β × ERP
    
    Where:
    - E(R) = Expected return
    - R_rf = Risk-free rate (default: 3.5% = 0.035)
    - β = Beta (systematic risk measure)
    - ERP = Equity Risk Premium (default: 3.79% = 0.0379)
    
    Args:
        beta: Beta coefficient (systematic risk measure)
        risk_free_rate: Risk-free rate (default: 0.035 = 3.5%)
        market_risk_premium: Market risk premium (default: 0.0379 = 3.79%)
    
    Returns:
        Expected return as a decimal (e.g., 0.075 = 7.5%)
    
    Raises:
        ValueError: If beta is None or invalid
    """
    try:
        if beta is None:
            raise ValueError("Beta cannot be None")
        
        beta_decimal = Decimal(str(beta))
        rf_decimal = Decimal(str(risk_free_rate))
        erp_decimal = Decimal(str(market_risk_premium))
        
        # E(R) = R_rf + β × ERP
        expected_return = rf_decimal + (beta_decimal * erp_decimal)
        
        return float(expected_return)
    
    except (ValueError, TypeError) as e:
        logger.error(f"CAPM calculation error: {e}")
        raise


def calculate_gordon_return(current_price: float, next_dividend: float, growth_rate: float) -> Tuple[float, Optional[str]]:
    """
    Calculate intrinsic return using Gordon Growth Model.
    
    Formula: r = (D₁ / P₀) + g
    
    Where:
    - r = Required return (intrinsic return)
    - D₁ = Next period dividend
    - P₀ = Current price
    - g = Growth rate (perpetual)
    
    Args:
        current_price: Current stock price (P₀)
        next_dividend: Next period dividend (D₁)
        growth_rate: Perpetual growth rate (g)
    
    Returns:
        Tuple of (intrinsic_return, warning_message)
        - intrinsic_return: Required return as decimal (e.g., 0.085 = 8.5%)
        - warning_message: None if valid, or 'Hyper-Growth Exception' if g >= r
    
    Raises:
        ValueError: If inputs are invalid or current_price <= 0
    """
    try:
        if current_price is None or current_price <= 0:
            raise ValueError("Current price must be positive")
        if next_dividend is None or next_dividend < 0:
            raise ValueError("Next dividend cannot be negative")
        if growth_rate is None:
            raise ValueError("Growth rate cannot be None")
        
        price_decimal = Decimal(str(current_price))
        dividend_decimal = Decimal(str(next_dividend))
        growth_decimal = Decimal(str(growth_rate))
        
        # Calculate dividend yield: D₁ / P₀
        dividend_yield = dividend_decimal / price_decimal
        
        # r = (D₁ / P₀) + g
        intrinsic_return = dividend_yield + growth_decimal
        
        # Safety check: if g >= r, flag as Hyper-Growth Exception
        warning_message = None
        if growth_decimal >= intrinsic_return:
            warning_message = "Hyper-Growth Exception: Growth rate exceeds or equals required return. Model may be invalid."
            logger.warning(f"Gordon Growth Model: {warning_message} (g={growth_rate:.2%}, r={float(intrinsic_return):.2%})")
        
        return float(intrinsic_return), warning_message
    
    except (ValueError, TypeError, ZeroDivisionError) as e:
        logger.error(f"Gordon Growth Model calculation error: {e}")
        raise


def calculate_portfolio_return(assets: List[Dict[str, float]]) -> float:
    """
    Calculate portfolio expected return using weighted average.
    
    Formula: E(R_p) = Σ(w_i × E(R_i))
    
    Where:
    - E(R_p) = Expected portfolio return
    - w_i = Weight of asset i (must sum to 1.0)
    - E(R_i) = Expected return of asset i
    
    Args:
        assets: List of dictionaries, each containing:
            - 'ticker': Ticker symbol (str)
            - 'weight': Portfolio weight (float, 0-1)
            - 'expected_return': Expected return (float, decimal form)
    
    Returns:
        Portfolio expected return as decimal (e.g., 0.082 = 8.2%)
    
    Raises:
        ValueError: If weights don't sum to 1.0, or if assets list is empty
    """
    try:
        if not assets:
            raise ValueError("Assets list cannot be empty")
        
        total_weight = Decimal('0')
        weighted_return_sum = Decimal('0')
        
        for asset in assets:
            if 'weight' not in asset or 'expected_return' not in asset:
                raise ValueError("Each asset must have 'weight' and 'expected_return' keys")
            
            weight = Decimal(str(asset['weight']))
            expected_return = Decimal(str(asset['expected_return']))
            
            total_weight += weight
            weighted_return_sum += weight * expected_return
        
        # Validate weights sum to 1.0 (with tolerance for floating point)
        if abs(total_weight - Decimal('1.0')) > Decimal('0.01'):
            raise ValueError(f"Weights must sum to 1.0, but sum to {float(total_weight):.4f}")
        
        portfolio_return = float(weighted_return_sum)
        
        return portfolio_return
    
    except (ValueError, TypeError, KeyError) as e:
        logger.error(f"Portfolio return calculation error: {e}")
        raise


def calculate_real_return(nominal_return: float, inflation_rate: float) -> float:
    """
    Calculate real return adjusted for inflation.
    
    Formula: R_real = [(1 + R_nom) / (1 + Inflation)] - 1
    
    Where:
    - R_real = Real return (inflation-adjusted)
    - R_nom = Nominal return
    - Inflation = Inflation rate
    
    Args:
        nominal_return: Nominal return (e.g., 0.08 = 8%)
        inflation_rate: Inflation rate (e.g., 0.03 = 3%)
    
    Returns:
        Real return as decimal (e.g., 0.0485 = 4.85%)
    
    Raises:
        ValueError: If inflation_rate <= -1 (invalid)
    """
    try:
        if inflation_rate <= -1:
            raise ValueError("Inflation rate cannot be <= -100%")
        
        nom_decimal = Decimal(str(nominal_return))
        inf_decimal = Decimal(str(inflation_rate))
        
        # R_real = [(1 + R_nom) / (1 + Inflation)] - 1
        numerator = Decimal('1') + nom_decimal
        denominator = Decimal('1') + inf_decimal
        
        if denominator == 0:
            raise ValueError("Invalid inflation rate: denominator is zero")
        
        real_return = (numerator / denominator) - Decimal('1')
        
        return float(real_return)
    
    except (ValueError, TypeError, ZeroDivisionError) as e:
        logger.error(f"Real return calculation error: {e}")
        raise


def calculate_geometric_mean(returns: List[float]) -> float:
    """
    Calculate Compound Annual Growth Rate (CAGR) using geometric mean.
    
    This avoids volatility bias inherent in arithmetic mean.
    
    Formula: CAGR = [(1 + r₁) × (1 + r₂) × ... × (1 + rₙ)]^(1/n) - 1
    
    Where:
    - r_i = Return in period i
    - n = Number of periods
    
    Args:
        returns: List of periodic returns (e.g., [0.08, 0.12, -0.05, 0.10])
    
    Returns:
        Geometric mean (CAGR) as decimal (e.g., 0.0612 = 6.12%)
    
    Raises:
        ValueError: If returns list is empty or contains invalid values
    """
    try:
        if not returns:
            raise ValueError("Returns list cannot be empty")
        
        if len(returns) == 1:
            return returns[0]
        
        # Calculate product of (1 + r_i) for all returns
        product = Decimal('1')
        for ret in returns:
            if ret <= -1:
                raise ValueError(f"Return cannot be <= -100%: {ret}")
            product *= (Decimal('1') + Decimal(str(ret)))
        
        # Calculate n-th root: product^(1/n)
        n = Decimal(str(len(returns)))
        geometric_mean = product ** (Decimal('1') / n) - Decimal('1')
        
        return float(geometric_mean)
    
    except (ValueError, TypeError) as e:
        logger.error(f"Geometric mean calculation error: {e}")
        raise


def calculate_expense_ratio_impact(annual_return: float, expense_ratio: float, years: int = 30) -> Dict[str, float]:
    """
    Calculate the impact of expense ratio on returns and terminal value.
    
    Projects the 30-year terminal value impact of subtracting expense ratio
    from annual return.
    
    Args:
        annual_return: Annual return before expenses (e.g., 0.08 = 8%)
        expense_ratio: Annual expense ratio (e.g., 0.001 = 0.1%)
        years: Number of years to project (default: 30)
    
    Returns:
        Dictionary containing:
            - 'net_return': Annual return after expenses
            - 'terminal_value_impact': Terminal value multiplier impact
            - 'cumulative_cost': Total cost as percentage of terminal value
    
    Raises:
        ValueError: If inputs are invalid
    """
    try:
        if annual_return is None or expense_ratio is None:
            raise ValueError("Annual return and expense ratio cannot be None")
        if years <= 0:
            raise ValueError("Years must be positive")
        
        return_decimal = Decimal(str(annual_return))
        expense_decimal = Decimal(str(expense_ratio))
        years_decimal = Decimal(str(years))
        
        # Net return after expenses
        net_return = return_decimal - expense_decimal
        
        # Terminal value with gross return: (1 + r)^n
        gross_terminal = (Decimal('1') + return_decimal) ** years_decimal
        
        # Terminal value with net return: (1 + (r - expense))^n
        net_terminal = (Decimal('1') + net_return) ** years_decimal
        
        # Impact: ratio of net to gross
        terminal_value_impact = float(net_terminal / gross_terminal)
        
        # Cumulative cost as percentage
        cumulative_cost = float((gross_terminal - net_terminal) / gross_terminal) * 100
        
        return {
            'net_return': float(net_return),
            'terminal_value_impact': terminal_value_impact,
            'cumulative_cost_pct': cumulative_cost
        }
    
    except (ValueError, TypeError) as e:
        logger.error(f"Expense ratio impact calculation error: {e}")
        raise


def safety_check(gordon_return: float, capm_return: float, ticker: str) -> Dict[str, any]:
    """
    Safety check: Compare Gordon Return (Forecast) vs CAPM (Required).
    
    Signal thresholds:
    - BUY: Margin > 15%
    - HOLD: Margin 0-15%
    - AVOID: Margin < 0%
    
    Args:
        gordon_return: Intrinsic return from Gordon Growth Model
        capm_return: Required return from CAPM
        ticker: Ticker symbol for reporting
    
    Returns:
        Dictionary containing:
            - 'status': 'Undervalued', 'Fairly Valued', or 'Overvalued/Avoid'
            - 'margin': Difference between Gordon and CAPM returns
            - 'margin_pct': Margin as percentage
            - 'recommendation': Investment recommendation
    """
    try:
        margin = gordon_return - capm_return
        margin_pct = margin * 100
        
        if margin_pct > 15:  # Margin > 15%
            status = "Undervalued"
            recommendation = "BUY - Intrinsic return significantly exceeds required return"
        elif margin_pct >= 0:  # Margin 0-15%
            status = "Fairly Valued"
            recommendation = "HOLD - Intrinsic return meets or slightly exceeds required return"
        else:  # Margin < 0%
            status = "Overvalued/Avoid"
            recommendation = "AVOID - Intrinsic return below required return"
        
        return {
            'ticker': ticker,
            'status': status,
            'gordon_return': gordon_return,
            'capm_return': capm_return,
            'margin': margin,
            'margin_pct': margin_pct,
            'recommendation': recommendation
        }
    
    except (ValueError, TypeError) as e:
        logger.error(f"Safety check error: {e}")
        raise


def main():
    """
    Main demonstration function showing Safety Check: Gordon Return vs CAPM.
    """
    print("=" * 80)
    print("RETURNS CALCULATOR - SAFETY CHECK DEMONSTRATION")
    print("=" * 80)
    print()
    
    # Example 1: High-growth tech stock
    print("Example 1: High-Growth Tech Stock (AAPL)")
    print("-" * 80)
    
    beta_aapl = 1.25
    risk_free = 0.035  # 3.5%
    market_premium = 0.0379  # 3.79%
    
    # Calculate CAPM (Required Return)
    capm_aapl = calculate_capm(beta_aapl, risk_free, market_premium)
    print(f"CAPM (Required Return): {capm_aapl:.4f} ({capm_aapl:.2%}) [Nominal]")
    
    # Calculate Gordon Growth (Intrinsic Return)
    current_price_aapl = 175.50
    next_dividend_aapl = 1.00
    growth_rate_aapl = 0.08  # 8% growth
    
    gordon_aapl, warning = calculate_gordon_return(current_price_aapl, next_dividend_aapl, growth_rate_aapl)
    print(f"Gordon Growth (Intrinsic Return): {gordon_aapl:.4f} ({gordon_aapl:.2%}) [Nominal]")
    if warning:
        print(f"  WARNING: {warning}")
    
    # Safety Check
    safety_result = safety_check(gordon_aapl, capm_aapl, "AAPL")
    print(f"\nSafety Check Result:")
    print(f"  Status: {safety_result['status']}")
    print(f"  Margin: {safety_result['margin']:.4f} ({safety_result['margin_pct']:.2f}%)")
    print(f"  Recommendation: {safety_result['recommendation']}")
    
    # Real Return Adjustment
    inflation = 0.03  # 3% inflation
    real_capm = calculate_real_return(capm_aapl, inflation)
    real_gordon = calculate_real_return(gordon_aapl, inflation)
    print(f"\nReal Returns (Inflation-Adjusted, Inflation = {inflation:.2%}):")
    print(f"  CAPM (Real): {real_capm:.4f} ({real_capm:.2%})")
    print(f"  Gordon (Real): {real_gordon:.4f} ({real_gordon:.2%})")
    
    print()
    print("=" * 80)
    
    # Example 2: Value stock
    print("\nExample 2: Value Stock (KO)")
    print("-" * 80)
    
    beta_ko = 0.60
    capm_ko = calculate_capm(beta_ko, risk_free, market_premium)
    print(f"CAPM (Required Return): {capm_ko:.4f} ({capm_ko:.2%}) [Nominal]")
    
    current_price_ko = 60.00
    next_dividend_ko = 1.84
    growth_rate_ko = 0.04  # 4% growth
    
    gordon_ko, warning_ko = calculate_gordon_return(current_price_ko, next_dividend_ko, growth_rate_ko)
    print(f"Gordon Growth (Intrinsic Return): {gordon_ko:.4f} ({gordon_ko:.2%}) [Nominal]")
    if warning_ko:
        print(f"  WARNING: {warning_ko}")
    
    safety_result_ko = safety_check(gordon_ko, capm_ko, "KO")
    print(f"\nSafety Check Result:")
    print(f"  Status: {safety_result_ko['status']}")
    print(f"  Margin: {safety_result_ko['margin']:.4f} ({safety_result_ko['margin_pct']:.2f}%)")
    print(f"  Recommendation: {safety_result_ko['recommendation']}")
    
    real_capm_ko = calculate_real_return(capm_ko, inflation)
    real_gordon_ko = calculate_real_return(gordon_ko, inflation)
    print(f"\nReal Returns (Inflation-Adjusted, Inflation = {inflation:.2%}):")
    print(f"  CAPM (Real): {real_capm_ko:.4f} ({real_capm_ko:.2%})")
    print(f"  Gordon (Real): {real_gordon_ko:.4f} ({real_gordon_ko:.2%})")
    
    print()
    print("=" * 80)
    
    # Example 3: Portfolio Return
    print("\nExample 3: Portfolio Weighted Return")
    print("-" * 80)
    
    portfolio_assets = [
        {'ticker': 'AAPL', 'weight': 0.40, 'expected_return': capm_aapl},
        {'ticker': 'KO', 'weight': 0.30, 'expected_return': capm_ko},
        {'ticker': 'MSFT', 'weight': 0.30, 'expected_return': 0.085}
    ]
    
    portfolio_return = calculate_portfolio_return(portfolio_assets)
    print(f"Portfolio Expected Return: {portfolio_return:.4f} ({portfolio_return:.2%}) [Nominal]")
    
    real_portfolio = calculate_real_return(portfolio_return, inflation)
    print(f"Portfolio Real Return: {real_portfolio:.4f} ({real_portfolio:.2%}) [Real]")
    
    print()
    print("=" * 80)
    
    # Example 4: Geometric Mean (CAGR)
    print("\nExample 4: Geometric Mean (CAGR) vs Arithmetic Mean")
    print("-" * 80)
    
    historical_returns = [0.15, 0.20, -0.10, 0.12, 0.08]
    arithmetic_mean = sum(historical_returns) / len(historical_returns)
    geometric_mean = calculate_geometric_mean(historical_returns)
    
    print(f"Historical Returns: {[f'{r:.2%}' for r in historical_returns]}")
    print(f"Arithmetic Mean: {arithmetic_mean:.4f} ({arithmetic_mean:.2%})")
    print(f"Geometric Mean (CAGR): {geometric_mean:.4f} ({geometric_mean:.2%})")
    print(f"  Note: Geometric mean avoids volatility bias and represents true CAGR")
    
    print()
    print("=" * 80)
    
    # Example 5: Expense Ratio Impact
    print("\nExample 5: Expense Ratio Impact (30-Year Projection)")
    print("-" * 80)
    
    annual_return = 0.08  # 8% annual return
    expense_ratio = 0.0015  # 0.15% expense ratio
    
    expense_impact = calculate_expense_ratio_impact(annual_return, expense_ratio, years=30)
    
    print(f"Annual Return (Gross): {annual_return:.4f} ({annual_return:.2%})")
    print(f"Expense Ratio: {expense_ratio:.4f} ({expense_ratio:.2%})")
    print(f"Annual Return (Net): {expense_impact['net_return']:.4f} ({expense_impact['net_return']:.2%})")
    print(f"\n30-Year Terminal Value Impact:")
    print(f"  Terminal Value Multiplier: {expense_impact['terminal_value_impact']:.4f}x")
    print(f"  Cumulative Cost: {expense_impact['cumulative_cost_pct']:.2f}% of terminal value")
    print(f"  Example: $100,000 investment → ${100000 * expense_impact['terminal_value_impact']:,.2f} vs ${100000 * ((1 + annual_return) ** 30):,.2f}")
    
    print()
    print("=" * 80)
    print("END OF DEMONSTRATION")
    print("=" * 80)


# Ticker mapping for Greek and international stocks
DEFAULT_TICKER_MAPPING = {
    "OPAP": "OPAP.AT",
    "VUAA": "VUAA.L",
    "TLN": "TLN",
    "NVDA": "NVDA",
    "AMD": "AMD"
}

# Risk-free rates (as of Dec 2025)
RISK_FREE_RATES = {
    'GR': 0.0350,  # 10Y Greek Bond: 3.50%
    'US': 0.0402,  # 10Y US Treasury: 4.02%
    'DEFAULT': 0.0350  # Default to Greek rate
}


def normalize_ticker(ticker: str, ticker_mapping: Optional[Dict[str, str]] = None) -> str:
    """
    Normalize ticker symbol using mapping (e.g., OPAP -> OPAP.AT).
    
    Args:
        ticker: Input ticker symbol
        ticker_mapping: Optional custom mapping dict
    
    Returns:
        Normalized ticker symbol
    """
    if ticker_mapping is None:
        # Try to load from config.json
        try:
            if os.path.exists('config.json'):
                with open('config.json', 'r') as f:
                    config = json.load(f)
                    ticker_mapping = config.get('ticker_mapping', DEFAULT_TICKER_MAPPING)
            else:
                ticker_mapping = DEFAULT_TICKER_MAPPING
        except Exception:
            ticker_mapping = DEFAULT_TICKER_MAPPING
    
    return ticker_mapping.get(ticker.upper(), ticker.upper())


def determine_market(ticker: str) -> str:
    """
    Determine market (GR or US) based on ticker suffix.
    
    Args:
        ticker: Ticker symbol
    
    Returns:
        'GR' for Greek stocks, 'US' for US stocks, 'DEFAULT' otherwise
    """
    ticker_upper = ticker.upper()
    if '.AT' in ticker_upper:
        return 'GR'
    elif any(suffix in ticker_upper for suffix in ['.L', '.DE', '.FR', '.IT']):
        return 'DEFAULT'  # European but not Greek
    else:
        return 'US'  # Assume US if no suffix


def fetch_live_data(ticker: str) -> Dict[str, Optional[float]]:
    """
    Fetch live data from yfinance for a given ticker.
    
    Args:
        ticker: Ticker symbol (will be normalized)
    
    Returns:
        Dictionary containing:
            - 'current_price': Current stock price
            - 'dividend_yield': Trailing annual dividend yield
            - 'beta': Beta coefficient
            - 'roe': Return on equity
            - 'market': Market identifier (GR/US)
            - 'error': Error message if any
    """
    if not YFINANCE_AVAILABLE:
        return {
            'current_price': None,
            'dividend_yield': None,
            'beta': None,
            'roe': None,
            'market': None,
            'error': 'yfinance library not available'
        }
    
    try:
        # Normalize ticker
        ticker_to_fetch = normalize_ticker(ticker)
        
        # YFinance Ticker Formatting Fix
        if ticker_to_fetch in ['BRK.B', 'BF.B']:
            normalized_ticker = ticker_to_fetch.replace('.', '-')
        else:
            normalized_ticker = ticker_to_fetch # Preserve .AT, .L, .DE, etc.
        
        market = determine_market(normalized_ticker)
        
        # Fetch data
        stock = yf.Ticker(normalized_ticker)
        info = stock.info
        
        # Extract data
        current_price = info.get('currentPrice') or info.get('regularMarketPrice') or info.get('previousClose')
        if not current_price:
            # Try to get from history
            hist = stock.history(period='1d')
            if not hist.empty:
                current_price = float(hist['Close'].iloc[-1])
        
        dividend_yield = info.get('trailingAnnualDividendYield') or info.get('dividendYield')
        beta = info.get('beta')
        roe = info.get('returnOnEquity')
        
        # Convert dividend yield from decimal to percentage if needed
        if dividend_yield and dividend_yield > 1:
            dividend_yield = dividend_yield / 100
        
        return {
            'current_price': float(current_price) if current_price else None,
            'dividend_yield': float(dividend_yield) if dividend_yield else None,
            'beta': float(beta) if beta else None,
            'roe': float(roe) if roe else None,
            'market': market,
            'error': None
        }
    
    except Exception as e:
        logger.error(f"Error fetching data for {ticker}: {e}")
        return {
            'current_price': None,
            'dividend_yield': None,
            'beta': None,
            'roe': None,
            'market': None,
            'error': str(e)
        }


def calculate_gordon_from_live_data(ticker: str, live_data: Dict) -> Tuple[Optional[float], Optional[str], Optional[float]]:
    """
    Calculate Gordon Growth return from live data.
    
    Args:
        ticker: Ticker symbol
        live_data: Dictionary from fetch_live_data()
    
    Returns:
        Tuple of (intrinsic_return, warning_message, next_dividend)
    """
    try:
        current_price = live_data.get('current_price')
        dividend_yield = live_data.get('dividend_yield')
        
        if not current_price or current_price <= 0:
            return None, "Missing current price", None
        
        if not dividend_yield or dividend_yield <= 0:
            return None, "No dividend yield available (growth stock)", None
        
        # Calculate next dividend: D₁ = P₀ × Dividend Yield
        next_dividend = current_price * dividend_yield
        
        # Estimate growth rate from ROE (conservative: assume 50% retention)
        roe = live_data.get('roe')
        if roe and roe > 0:
            # Growth = ROE × Retention Ratio (assume 50% retention)
            growth_rate = roe * 0.50
            # Cap growth at 15% for conservatism
            growth_rate = min(growth_rate, 0.15)
        else:
            # Default to 3.5% (GDP growth) if no ROE
            growth_rate = 0.035
        
        intrinsic_return, warning = calculate_gordon_return(current_price, next_dividend, growth_rate)
        
        return intrinsic_return, warning, next_dividend
    
    except Exception as e:
        logger.error(f"Error calculating Gordon return for {ticker}: {e}")
        return None, f"Calculation error: {e}", None


def _attempt_h_model_fallback(ticker: str, live_data: Dict):
    """
    Attempt H-Model valuation as fallback when DDM data is incomplete.
    Simplified version for returns calculator.
    """
    try:
        current_price = live_data.get('current_price')
        if not current_price:
            print("  H-Model fallback: Incomplete Data for DDM (missing price)")
            return
        
        # Try to get revenue growth from financials
        ticker_to_fetch = normalize_ticker(ticker)
        
        # YFinance Ticker Formatting Fix
        if ticker_to_fetch in ['BRK.B', 'BF.B']:
            normalized_ticker = ticker_to_fetch.replace('.', '-')
        else:
            normalized_ticker = ticker_to_fetch # Preserve .AT, .L, .DE, etc.
            
        stock = yf.Ticker(normalized_ticker)
        
        try:
            financials = stock.financials
            if not financials.empty and 'Total Revenue' in financials.index:
                revenue_curr = financials.loc['Total Revenue'].iloc[0] if len(financials.columns) > 0 else None
                revenue_prev = financials.loc['Total Revenue'].iloc[1] if len(financials.columns) > 1 else None
                if revenue_curr and revenue_prev and revenue_prev > 0:
                    revenue_growth = (revenue_curr - revenue_prev) / revenue_prev
                    print(f"  H-Model fallback: Revenue growth detected ({revenue_growth:.2%})")
                    print(f"  Note: Full H-Model valuation available in simulation.py")
                    return
        except Exception:
            pass
        
        print("  H-Model fallback: Incomplete Data for DDM (insufficient financial data)")
    
    except Exception as e:
        logger.error(f"H-Model fallback error: {e}")
        print(f"  H-Model fallback: Error - {e}")


def run_interactive_audit():
    """
    Interactive loop for multi-ticker scientific audit.
    """
    if not YFINANCE_AVAILABLE:
        print("ERROR: yfinance library is required for live data fetching.")
        print("Please install it with: pip install yfinance")
        return
    
    print("=" * 80)
    print("SCIENTIFIC RETURNS AUDIT - Interactive Mode")
    print("=" * 80)
    print()
    print("Enter ticker(s) to analyze (comma-separated for multiple):")
    print("Examples: AAPL, NVDA, OPAP, MSFT,KO")
    print("Type 'quit' or 'exit' to stop")
    print()
    
    while True:
        try:
            user_input = input("Ticker(s): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nExiting...")
                break
            
            if not user_input:
                continue
            
            # Parse tickers
            tickers = [t.strip().upper() for t in user_input.split(',') if t.strip()]
            
            if not tickers:
                print("No valid tickers provided. Please try again.\n")
                continue
            
            # Analyze each ticker
            for ticker in tickers:
                print()
                print("=" * 80)
                print(f"ANALYZING: {ticker}")
                print("=" * 80)
                
                # Fetch live data
                print(f"Fetching live data for {ticker}...")
                live_data = fetch_live_data(ticker)
                
                if live_data.get('error'):
                    print(f"ERROR: {live_data['error']}")
                    print("Attempting H-Model fallback...")
                    _attempt_h_model_fallback(ticker, live_data)
                    print()
                    continue
                
                # Determine risk-free rate
                market = live_data.get('market', 'DEFAULT')
                risk_free_rate = RISK_FREE_RATES.get(market, RISK_FREE_RATES['DEFAULT'])
                
                # Extract data
                current_price = live_data.get('current_price')
                beta = live_data.get('beta')
                dividend_yield = live_data.get('dividend_yield')
                roe = live_data.get('roe')
                
                # Check if we have minimum required data
                if not current_price:
                    print("ERROR: Could not fetch current price")
                    print("H-Model fallback: Incomplete Data for DDM")
                    _attempt_h_model_fallback(ticker, live_data)
                    print()
                    continue
                
                # If Gordon return calculation failed, try H-Model fallback
                if gordon_return is None and gordon_warning and "No dividend" in gordon_warning:
                    print("Attempting H-Model fallback for growth stock...")
                    _attempt_h_model_fallback(ticker, live_data)
                    print()
                    continue
                
                if not beta:
                    print("WARNING: Beta not available, using default beta = 1.0")
                    beta = 1.0
                
                # Calculate CAPM
                market_risk_premium = 0.0379  # 3.79%
                capm_return = calculate_capm(beta, risk_free_rate, market_risk_premium)
                
                # Calculate Gordon Growth
                gordon_return, gordon_warning, next_dividend = calculate_gordon_from_live_data(ticker, live_data)
                
                # Safety Check
                if gordon_return is not None:
                    safety_result = safety_check(gordon_return, capm_return, ticker)
                else:
                    safety_result = None
                
                # Calculate Real Returns
                inflation = 0.03  # 3% inflation assumption
                real_capm = calculate_real_return(capm_return, inflation)
                real_gordon = calculate_real_return(gordon_return, inflation) if gordon_return else None
                
                # Print Scientific Verdict Table
                print()
                print("SCIENTIFIC VERDICT")
                print("-" * 80)
                print(f"Ticker Profile:")
                print(f"  Current Price:     ${current_price:.2f}")
                print(f"  Beta:              {beta:.2f}")
                print(f"  Dividend Yield:    {dividend_yield:.2%}" if dividend_yield else "  Dividend Yield:    N/A (Growth Stock)")
                print(f"  ROE:               {roe:.2%}" if roe else "  ROE:               N/A")
                print(f"  Market:            {market} (Risk-Free Rate: {risk_free_rate:.2%})")
                print()
                print("Valuation Gap:")
                print(f"  Required Return (CAPM):     {capm_return:.4f} ({capm_return:.2%}) [Nominal]")
                if gordon_return:
                    print(f"  Forecasted Return (Gordon): {gordon_return:.4f} ({gordon_return:.2%}) [Nominal]")
                    if gordon_warning:
                        print(f"    WARNING: {gordon_warning}")
                else:
                    print(f"  Forecasted Return (Gordon): N/A - {gordon_warning or 'Incomplete Data for DDM'}")
                print()
                print("Real Return Status:")
                print(f"  CAPM (Real):                {real_capm:.4f} ({real_capm:.2%})")
                if real_gordon:
                    print(f"  Gordon (Real):              {real_gordon:.4f} ({real_gordon:.2%})")
                    if real_gordon < 0.03:
                        print(f"    ⚠️  WARNING: Real Return < 3% - Low real return after inflation")
                else:
                    print(f"  Gordon (Real):              N/A")
                print()
                
                if safety_result:
                    margin = safety_result['margin']
                    margin_pct = safety_result['margin_pct']
                    
                    # Determine final signal
                    if margin_pct > 15:
                        signal = "BUY"
                        signal_color = "🟢"
                    elif margin_pct >= 0:
                        signal = "HOLD"
                        signal_color = "🟡"
                    else:
                        signal = "AVOID"
                        signal_color = "🔴"
                    
                    print("Final Signal:")
                    print(f"  {signal_color} {signal} (Margin: {margin_pct:+.2f}%)")
                    print(f"  Recommendation: {safety_result['recommendation']}")
                else:
                    print("Final Signal:")
                    print(f"  ⚠️  INCOMPLETE DATA - Cannot determine signal")
                    print(f"  H-Model fallback: Incomplete Data for DDM")
                
                print()
                print("-" * 80)
                print()
        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Exiting...")
            break
        except Exception as e:
            logger.error(f"Error in interactive audit: {e}")
            print(f"ERROR: {e}")
            print()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        run_interactive_audit()
    else:
        main()

