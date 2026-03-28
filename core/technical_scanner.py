#!/usr/bin/env python3
"""
Technical Scanner - Techno-Fundamental Fusion Visual Analyzer
Multi-timeframe visualization with SMA 40 Weekly (Basement) and SMA 10 Monthly (Tactical).
Uses the shared TechnicalAnalyst engine for consistent analysis.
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

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

warnings.filterwarnings('ignore')

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance required. Install with: pip install yfinance")
    sys.exit(1)

try:
    from technical_analyst import TechnicalAnalyst
    TECHNICAL_ANALYST_AVAILABLE = True
except ImportError:
    TECHNICAL_ANALYST_AVAILABLE = False
    print("ERROR: technical_analyst module required. Ensure technical_analyst.py is in the same directory.")
    sys.exit(1)


def calculate_sma(prices: pd.Series, period: int) -> pd.Series:
    """Calculate Simple Moving Average."""
    return prices.rolling(window=period).mean()


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate RSI manually.
    
    Args:
        prices: Series of closing prices
        period: RSI period (default: 14)
        
    Returns:
        Series of RSI values
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def get_status_color(status: str) -> tuple:
    """
    Get background color for status-based zone tinting.
    
    Args:
        status: Status string from TechnicalAnalyst
    
    Returns:
        Tuple of (color_name, alpha_value) for background tinting
    """
    if status == 'STRATEGIC BUY':
        return ('green', 0.08)  # Light green tint
    elif status == 'ACCUMULATION (Value)':
        return ('yellow', 0.08)  # Light yellow tint
    elif status == 'HOLD (Extended)':
        return ('orange', 0.08)  # Light orange tint
    elif status == 'WAIT / HEDGE':
        return ('red', 0.08)  # Light red tint
    else:
        return ('gray', 0.05)  # Neutral gray


def main():
    """Main entry point."""
    # Read ticker from sys.argv[1]
    if len(sys.argv) < 2:
        print("ERROR: Ticker argument required.")
        print("Usage: python technical_scanner.py <TICKER>")
        print("Example: python technical_scanner.py NVDA")
        sys.exit(1)
    
    ticker = sys.argv[1].strip().upper()
    
    print(f"\n[INFO] Analyzing {ticker} with Techno-Fundamental Fusion Analysis...")
    print("[INFO] Initializing TechnicalAnalyst engine...")
    
    # Initialize TechnicalAnalyst
    analyst = TechnicalAnalyst()
    
    # Get official analysis result
    print("[INFO] Running Fusion Analysis...")
    analysis_result = analyst.analyze_trend(ticker)
    
    status = analysis_result.get('status', 'WAIT / HEDGE')
    trend_strength = analysis_result.get('trend_strength', 'UNKNOWN')
    rsi_monthly = analysis_result.get('rsi')
    distance_pct = analysis_result.get('distance_from_sma_pct')
    current_price = analysis_result.get('current_price')
    
    print(f"[INFO] Status: {status}")
    print(f"[INFO] Trend Strength: {trend_strength}")
    
    # Fetch data for visualization
    print("[INFO] Fetching Weekly data (1y) for SMA 40...")
    weekly_df = analyst.fetch_weekly_data(ticker)
    
    print("[INFO] Fetching Monthly data (2y) for SMA 10 and RSI...")
    monthly_df = analyst.fetch_monthly_data(ticker)
    
    if weekly_df is None and monthly_df is None:
        print(f"[ERROR] Failed to fetch data for {ticker}")
        sys.exit(1)
    
    # Use monthly data as primary if weekly unavailable
    if weekly_df is None or weekly_df.empty:
        print("[WARNING] Weekly data unavailable, using Monthly only")
        primary_df = monthly_df
        use_weekly = False
    else:
        primary_df = weekly_df
        use_weekly = True
    
    if primary_df is None or primary_df.empty:
        print(f"[ERROR] No data available for {ticker}")
        sys.exit(1)
    
    print(f"[INFO] Loaded {len(primary_df)} data points")
    print("[INFO] Calculating indicators for visualization...")
    
    # Get closing prices and dates
    closes_primary = primary_df['Close']
    dates_primary = primary_df.index
    
    # Calculate indicators
    sma_40_weekly = None
    sma_10_monthly = None
    rsi_14 = None
    dates_weekly = None
    dates_monthly = None
    
    # Calculate SMA 40 on Weekly (if available)
    if use_weekly and weekly_df is not None and len(weekly_df) >= 40:
        closes_weekly = weekly_df['Close']
        sma_40_weekly = calculate_sma(closes_weekly, period=40)
        dates_weekly = weekly_df.index
    
    # Calculate SMA 10 and RSI on Monthly
    if monthly_df is not None and len(monthly_df) >= 10:
        closes_monthly = monthly_df['Close']
        dates_monthly = monthly_df.index
        sma_10_monthly = calculate_sma(closes_monthly, period=10)
        
        if len(monthly_df) >= 14:
            rsi_14 = calculate_rsi(closes_monthly, period=14)
    
    # Get latest values for display
    latest_price = closes_primary.iloc[-1] if not closes_primary.empty else current_price
    latest_sma_40 = sma_40_weekly.iloc[-1] if sma_40_weekly is not None and not sma_40_weekly.empty else None
    latest_sma_10 = sma_10_monthly.iloc[-1] if sma_10_monthly is not None and not sma_10_monthly.empty else None
    latest_rsi = rsi_14.iloc[-1] if rsi_14 is not None and not rsi_14.empty else rsi_monthly
    
    # Build status text for title
    distance_str = f"{distance_pct:+.1f}% to SMA" if distance_pct is not None else "N/A"
    status_title = f"{ticker}: {status} ({distance_str})"
    
    print(f"\n[RESULTS]")
    print(f"  Current Price: ${latest_price:.2f}" if latest_price else "  Current Price: N/A")
    if latest_sma_40:
        print(f"  SMA 40 Weekly: ${latest_sma_40:.2f}")
    if latest_sma_10:
        print(f"  SMA 10 Monthly: ${latest_sma_10:.2f}")
    if latest_rsi:
        print(f"  RSI(14) Monthly: {latest_rsi:.2f}")
    print(f"  Status: {status}")
    print(f"  Trend Strength: {trend_strength}")
    print(f"\n[INFO] Generating visualization...")
    
    # Visualization with Matplotlib
    plt.style.use('dark_background')
    
    # Get status-based background color
    bg_color, bg_alpha = get_status_color(status)
    
    # Create figure with 2 subplots sharing X-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, 
                                    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.3})
    
    # Add background color tint to top plot
    ax1.set_facecolor(bg_color)
    ax1.patch.set_alpha(bg_alpha)
    
    # Top Plot (Price vs SMAs)
    # Price line (White/Cyan)
    ax1.plot(dates_primary, closes_primary, color='white', linewidth=2.5, label='Price', zorder=4)
    
    # SMA 40 Weekly (Blue - "Basement" Line)
    if sma_40_weekly is not None and not sma_40_weekly.empty and dates_weekly is not None:
        ax1.plot(dates_weekly, sma_40_weekly, color='#00BFFF', linewidth=2.5, 
                label='SMA 40 Weekly (Basement)', zorder=3, linestyle='-')
    
    # SMA 10 Monthly (Orange - "Tactical" Line)
    if sma_10_monthly is not None and not sma_10_monthly.empty and dates_monthly is not None:
        ax1.plot(dates_monthly, sma_10_monthly, color='#FF8C00', linewidth=2, 
                label='SMA 10 Monthly (Tactical)', zorder=2, linestyle='--')
    
    # Title with Fusion Status
    ax1.set_title(status_title, fontsize=16, fontweight='bold', color='white')
    ax1.set_ylabel('Price ($)', fontsize=12, color='white')
    ax1.legend(loc='best', fontsize=10, facecolor='black', edgecolor='white')
    ax1.grid(True, alpha=0.3, linestyle='--', color='gray')
    ax1.tick_params(axis='y', colors='white')
    
    # Bottom Plot (RSI)
    if rsi_14 is not None and not rsi_14.empty and dates_monthly is not None:
        # RSI Line (Purple)
        ax2.plot(dates_monthly, rsi_14, color='purple', linewidth=2, label='RSI(14)', zorder=3)
        
        # Horizontal Lines: 30 (Green), 70 (Red)
        ax2.axhline(y=30, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Oversold (30)', zorder=2)
        ax2.axhline(y=70, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Overbought (70)', zorder=2)
        
        # Fill RSI regions
        ax2.fill_between(dates_monthly, 0, 30, color='green', alpha=0.15, zorder=1)
        ax2.fill_between(dates_monthly, 70, 100, color='red', alpha=0.15, zorder=1)
        
        ax2.set_ylabel('RSI', fontsize=12, color='white')
        ax2.set_ylim(0, 100)
        ax2.legend(loc='best', fontsize=9, facecolor='black', edgecolor='white')
        ax2.grid(True, alpha=0.3, linestyle='--', color='gray')
        ax2.tick_params(axis='y', colors='white')
    else:
        ax2.text(0.5, 0.5, 'RSI data unavailable', ha='center', va='center', 
                transform=ax2.transAxes, color='white', fontsize=12)
        ax2.set_ylabel('RSI', fontsize=12, color='white')
    
    ax2.set_xlabel('Date', fontsize=12, color='white')
    ax2.tick_params(axis='x', colors='white', rotation=45)
    
    # Add current values as text in footer
    info_parts = [f"Price: ${latest_price:.2f}"]
    if latest_sma_40:
        info_parts.append(f"SMA 40W: ${latest_sma_40:.2f}")
    if latest_sma_10:
        info_parts.append(f"SMA 10M: ${latest_sma_10:.2f}")
    if latest_rsi:
        info_parts.append(f"RSI: {latest_rsi:.1f}")
    info_parts.append(f"Status: {status} | Trend: {trend_strength}")
    
    info_text = " | ".join(info_parts)
    fig.suptitle(info_text, fontsize=11, y=0.02, ha='center', color='white')
    
    # Set window title
    fig.canvas.manager.set_window_title(f'Techno-Fundamental Scanner - {ticker} ({status})')
    
    # Adjust layout
    plt.tight_layout()
    
    # Final Command: plt.show() - This is critical to open the window
    plt.show()


if __name__ == "__main__":
    main()
