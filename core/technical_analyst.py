#!/usr/bin/env python3
"""
Technical Analyst - Techno-Fundamental Fusion Analysis
Implements multi-timeframe analysis with SMA and RSI indicators.
Strategy: 4-Stage Decision Tree (Accumulation, Strategic Buy, Extended, Decline)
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
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("ERROR: yfinance required. Install with: pip install yfinance")


class TechnicalAnalyst:
    """
    Technical Analyst implementing Techno-Fundamental Fusion Strategy.
    
    Multi-Timeframe Analysis:
    - Weekly (1y): SMA 40 (Primary Trend / Secular)
    - Monthly (2y): SMA 10 (Tactical Trend), RSI(14) (Momentum)
    
    Decision Tree:
    - STAGE 1: ACCUMULATION (Value Buy)
    - STAGE 2: STRATEGIC BUY (Uptrend Entry)
    - STAGE 3: HOLD (Extended)
    - STAGE 4: WAIT / HEDGE (Decline)
    """
    
    def __init__(self, config_path: str = 'config.json'):
        """
        Initialize Technical Analyst with configuration.
        
        Args:
            config_path: Path to config.json file
        """
        self.config = self._load_config(config_path)
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from config.json."""
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            print(f"WARNING: Could not load config.json: {e}")
        return {}
    
    def _normalize_ticker(self, ticker: str) -> str:
        """
        Normalize ticker symbol for yfinance compatibility.
        Handles ticker mapping from config.json if available.
        """
        ticker_mapping = self.config.get('ticker_mapping', {})
        ticker_to_fetch = ticker_mapping.get(ticker, ticker)
        
        # YFinance Ticker Formatting Fix
        if ticker_to_fetch in ['BRK.B', 'BF.B']:
            return ticker_to_fetch.replace('.', '-')
        else:
            return ticker_to_fetch # Preserve .AT, .L, .DE, etc.
    
    def fetch_weekly_data(self, ticker: str) -> Optional[pd.DataFrame]:
        """
        Fetch weekly data (1 year) from Yahoo Finance.
        
        Args:
            ticker: Ticker symbol
            
        Returns:
            DataFrame with weekly OHLCV data, or None if fetch fails
        """
        if not YFINANCE_AVAILABLE:
            return None
        
        try:
            normalized_ticker = self._normalize_ticker(ticker)
            stock = yf.Ticker(normalized_ticker)
            df = stock.history(period='1y', interval='1wk')
            
            if df.empty:
                return None
            
            # Sort by date (ascending)
            df = df.sort_index()
            
            # Need at least 40 weeks for SMA 40
            if len(df) < 40:
                return None
            
            return df
            
        except Exception as e:
            return None
    
    def fetch_monthly_data(self, ticker: str) -> Optional[pd.DataFrame]:
        """
        Fetch monthly data (2 years) from Yahoo Finance.
        
        Args:
            ticker: Ticker symbol
            
        Returns:
            DataFrame with monthly OHLCV data, or None if fetch fails
        """
        if not YFINANCE_AVAILABLE:
            return None
        
        try:
            normalized_ticker = self._normalize_ticker(ticker)
            stock = yf.Ticker(normalized_ticker)
            df = stock.history(period='2y', interval='1mo')
            
            if df.empty:
                return None
            
            # Sort by date (ascending)
            df = df.sort_index()
            
            # Need at least 14 months for RSI(14) + SMA 10
            if len(df) < 14:
                return None
            
            return df
            
        except Exception as e:
            return None
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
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
    
    def calculate_indicators(self, weekly_df: Optional[pd.DataFrame], 
                            monthly_df: Optional[pd.DataFrame]) -> Dict[str, Optional[float]]:
        """
        Calculate all technical indicators from weekly and monthly data.
        
        Args:
            weekly_df: Weekly OHLCV DataFrame
            monthly_df: Monthly OHLCV DataFrame
            
        Returns:
            Dictionary with indicator values:
            {
                "sma_40_weekly": float,
                "sma_10_monthly": float,
                "rsi_monthly": float,
                "rsi_monthly_prev": float,  # Previous month RSI for direction check
                "current_price": float,
                "distance_from_sma_pct": float
            }
        """
        result = {
            "sma_40_weekly": None,
            "sma_10_monthly": None,
            "rsi_monthly": None,
            "rsi_monthly_prev": None,
            "current_price": None,
            "distance_from_sma_pct": None
        }
        
        # Get current price (prefer weekly, fallback to monthly)
        if weekly_df is not None and not weekly_df.empty:
            result["current_price"] = float(weekly_df['Close'].iloc[-1])
        elif monthly_df is not None and not monthly_df.empty:
            result["current_price"] = float(monthly_df['Close'].iloc[-1])
        
        # Calculate SMA 40 on Weekly (Primary Trend)
        if weekly_df is not None and not weekly_df.empty and len(weekly_df) >= 40:
            closes_weekly = weekly_df['Close']
            sma_40_weekly = closes_weekly.rolling(window=40).mean()
            latest_sma_40 = sma_40_weekly.iloc[-1]
            
            if not pd.isna(latest_sma_40):
                result["sma_40_weekly"] = float(latest_sma_40)
                
                # Calculate distance % from SMA 40
                if result["current_price"] is not None and result["sma_40_weekly"] is not None:
                    distance = ((result["current_price"] - result["sma_40_weekly"]) / result["sma_40_weekly"]) * 100
                    result["distance_from_sma_pct"] = float(distance)
        
        # Calculate SMA 10 on Monthly (Tactical Trend)
        if monthly_df is not None and not monthly_df.empty and len(monthly_df) >= 10:
            closes_monthly = monthly_df['Close']
            sma_10_monthly = closes_monthly.rolling(window=10).mean()
            latest_sma_10 = sma_10_monthly.iloc[-1]
            
            if not pd.isna(latest_sma_10):
                result["sma_10_monthly"] = float(latest_sma_10)
        
        # Calculate RSI(14) on Monthly (Momentum)
        if monthly_df is not None and not monthly_df.empty and len(monthly_df) >= 14:
            closes_monthly = monthly_df['Close']
            rsi_monthly = self._calculate_rsi(closes_monthly, period=14)
            
            # Get current and previous RSI values
            if len(rsi_monthly) >= 2:
                latest_rsi = rsi_monthly.iloc[-1]
                prev_rsi = rsi_monthly.iloc[-2]
                
                if not pd.isna(latest_rsi):
                    result["rsi_monthly"] = float(latest_rsi)
                if not pd.isna(prev_rsi):
                    result["rsi_monthly_prev"] = float(prev_rsi)
        
        return result
    
    def analyze_trend(self, ticker: str) -> Dict[str, any]:
        """
        Execute the Techno-Fundamental Fusion strategy logic.
        
        Implements 4-Stage Decision Tree:
        - STAGE 1: ACCUMULATION (Value Buy)
        - STAGE 2: STRATEGIC BUY (Uptrend Entry)
        - STAGE 3: HOLD (Extended)
        - STAGE 4: WAIT / HEDGE (Decline)
        
        Args:
            ticker: Ticker symbol to analyze
            
        Returns:
            Dictionary with analysis results:
            {
                "ticker": str,
                "status": str,  # "ACCUMULATION (Value)", "STRATEGIC BUY", "HOLD (Extended)", "WAIT / HEDGE"
                "trend_strength": str,  # "STRONG", "MODERATE", "WEAK", "NEGATIVE"
                "rsi": float,
                "distance_from_sma_pct": float,
                "current_price": float,
                "sma_40_weekly": float,
                "sma_10_monthly": float,
                "signal_date": str
            }
        """
        # Fetch multi-timeframe data
        weekly_df = self.fetch_weekly_data(ticker)
        monthly_df = self.fetch_monthly_data(ticker)
        
        # Calculate indicators
        indicators = self.calculate_indicators(weekly_df, monthly_df)
        
        current_price = indicators.get("current_price")
        sma_40_weekly = indicators.get("sma_40_weekly")
        sma_10_monthly = indicators.get("sma_10_monthly")
        rsi_monthly = indicators.get("rsi_monthly")
        rsi_monthly_prev = indicators.get("rsi_monthly_prev")
        distance_pct = indicators.get("distance_from_sma_pct")
        
        # Default values if data insufficient
        if current_price is None:
            return {
                "ticker": ticker,
                "status": "WAIT / HEDGE",
                "trend_strength": "UNKNOWN",
                "rsi": None,
                "distance_from_sma_pct": None,
                "current_price": None,
                "sma_40_weekly": None,
                "sma_10_monthly": None,
                "signal_date": datetime.now().strftime('%Y-%m-%d')
            }
        
        # FALLBACK: If SMA 40 Weekly unavailable, use SMA 10 Monthly only
        if sma_40_weekly is None:
            if sma_10_monthly is not None and current_price is not None:
                if current_price > sma_10_monthly:
                    status = "STRATEGIC BUY"
                    trend_strength = "MODERATE"
                else:
                    status = "WAIT / HEDGE"
                    trend_strength = "WEAK"
            else:
                status = "WAIT / HEDGE"
                trend_strength = "UNKNOWN"
            
            return {
                "ticker": ticker,
                "status": status,
                "trend_strength": trend_strength,
                "rsi": rsi_monthly,
                "distance_from_sma_pct": None,
                "current_price": current_price,
                "sma_40_weekly": None,
                "sma_10_monthly": sma_10_monthly,
                "signal_date": datetime.now().strftime('%Y-%m-%d')
            }
        
        # DECISION TREE: 4-Stage Logic
        
        # STAGE 1: ACCUMULATION (Value Buy)
        # Condition: Price < SMA 40 Weekly AND RSI_Monthly < 35 (Oversold) AND RSI is pointing UP
        if (current_price < sma_40_weekly and 
            rsi_monthly is not None and rsi_monthly < 35 and
            rsi_monthly_prev is not None and rsi_monthly > rsi_monthly_prev):
            return {
                "ticker": ticker,
                "status": "ACCUMULATION (Value)",
                "trend_strength": "WEAK",
                "rsi": rsi_monthly,
                "distance_from_sma_pct": distance_pct,
                "current_price": current_price,
                "sma_40_weekly": sma_40_weekly,
                "sma_10_monthly": sma_10_monthly,
                "signal_date": datetime.now().strftime('%Y-%m-%d')
            }
        
        # STAGE 3: EXTENDED (Hold/Trim)
        # Condition: Price > SMA 40 Weekly BUT Price is > 20% above it OR RSI_Monthly > 70
        if (current_price > sma_40_weekly and
            ((distance_pct is not None and distance_pct > 20) or
             (rsi_monthly is not None and rsi_monthly > 70))):
            return {
                "ticker": ticker,
                "status": "HOLD (Extended)",
                "trend_strength": "STRONG",
                "rsi": rsi_monthly,
                "distance_from_sma_pct": distance_pct,
                "current_price": current_price,
                "sma_40_weekly": sma_40_weekly,
                "sma_10_monthly": sma_10_monthly,
                "signal_date": datetime.now().strftime('%Y-%m-%d')
            }
        
        # STAGE 2: STRATEGIC BUY (Uptrend Entry)
        # Condition: Price > SMA 40 Weekly AND Price > SMA 10 Monthly
        # Buffer: Price must be < 10% above SMA 40 Weekly (to avoid chasing extended moves)
        if (current_price > sma_40_weekly and
            (sma_10_monthly is None or current_price > sma_10_monthly) and
            (distance_pct is None or distance_pct < 10)):
            
            # Determine trend strength
            if rsi_monthly is not None:
                if rsi_monthly > 60:
                    trend_strength = "STRONG"
                elif rsi_monthly > 50:
                    trend_strength = "MODERATE"
                else:
                    trend_strength = "WEAK"
            else:
                trend_strength = "MODERATE"
            
            return {
                "ticker": ticker,
                "status": "STRATEGIC BUY",
                "trend_strength": trend_strength,
                "rsi": rsi_monthly,
                "distance_from_sma_pct": distance_pct,
                "current_price": current_price,
                "sma_40_weekly": sma_40_weekly,
                "sma_10_monthly": sma_10_monthly,
                "signal_date": datetime.now().strftime('%Y-%m-%d')
            }
        
        # STAGE 4: DECLINE (Defensive)
        # Condition: Price < SMA 40 Weekly AND RSI is Neutral/High
        # Default case: everything else
        if current_price < sma_40_weekly:
            trend_strength = "NEGATIVE"
        else:
            trend_strength = "WEAK"
        
        return {
            "ticker": ticker,
            "status": "WAIT / HEDGE",
            "trend_strength": trend_strength,
            "rsi": rsi_monthly,
            "distance_from_sma_pct": distance_pct,
            "current_price": current_price,
            "sma_40_weekly": sma_40_weekly,
            "sma_10_monthly": sma_10_monthly,
            "signal_date": datetime.now().strftime('%Y-%m-%d')
        }


if __name__ == "__main__":
    # Test the Technical Analyst
    analyst = TechnicalAnalyst()
    
    test_tickers = ["NVDA", "AMD", "VUAA.L", "OPAP.AT"]
    
    print("=" * 80)
    print("TECHNICAL ANALYST - TECHNO-FUNDAMENTAL FUSION ANALYSIS")
    print("=" * 80)
    
    for ticker in test_tickers:
        print(f"\nAnalyzing {ticker}...")
        result = analyst.analyze_trend(ticker)
        
        print(f"  Current Price: ${result['current_price']:.2f}" if result['current_price'] else "  Current Price: N/A")
        print(f"  SMA 40 Weekly: ${result['sma_40_weekly']:.2f}" if result['sma_40_weekly'] else "  SMA 40 Weekly: N/A")
        print(f"  SMA 10 Monthly: ${result['sma_10_monthly']:.2f}" if result['sma_10_monthly'] else "  SMA 10 Monthly: N/A")
        print(f"  RSI(14) Monthly: {result['rsi']:.2f}" if result['rsi'] else "  RSI(14) Monthly: N/A")
        print(f"  Distance from SMA: {result['distance_from_sma_pct']:+.2f}%" if result['distance_from_sma_pct'] is not None else "  Distance from SMA: N/A")
        print(f"  Status: {result['status']}")
        print(f"  Trend Strength: {result['trend_strength']}")
        print(f"  Signal Date: {result['signal_date']}")
