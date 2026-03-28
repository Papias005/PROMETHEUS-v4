#!/usr/bin/env python3
"""
Financial Auditor - Local implementation for PROMETHEUS v2.1
Replaces the missing core.analytics.FinancialAuditor module.
Uses UnifiedDataProvider and returns_calculator for calculations.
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

import pandas as pd
import json
from dataclasses import dataclass
from typing import Optional
from unified_data_provider import UnifiedDataProvider
import returns_calculator as rc


@dataclass
class AuditSnapshot:
    """Snapshot of financial audit results for a ticker."""
    ticker: str
    current_price: float
    capm_return: Optional[float]
    gordon_return: Optional[float]
    margin_pct: Optional[float]
    dividend_yield: Optional[float]
    roe: Optional[float]
    payout_ratio: Optional[float]


class FinancialAuditor:
    """
    Financial Auditor using Yahoo Finance data and returns_calculator.
    Provides CAPM, Gordon Growth, and margin of safety calculations.
    """

    def __init__(self, risk_free_rate: Optional[float] = None, market_premium: Optional[float] = None):
        """
        Initialize Financial Auditor with live macro data.
        
        Args:
            risk_free_rate: Risk-free rate (optional, will fetch live if None)
            market_premium: Market risk premium (optional, will use dynamic ERP from macro_status.json if None)
        """
        self.provider = UnifiedDataProvider()
        
        # Fetch live macro data (RFR)
        macro_data = self.provider.fetch_macro_data()
        
        # Use provided RFR or live fetched value
        self.risk_free = risk_free_rate if risk_free_rate is not None else macro_data.get("risk_free_rate", 0.042)
        
        # PHASE 2: Load Dynamic ERP from macro_status.json (Regime-Adaptive)
        # Default config value (fallback)
        default_erp = 0.0379  # 3.79% from config.json
        
        # Try to load dynamic ERP from macro_status.json
        dynamic_erp = None
        regime_used = None
        try:
            if os.path.exists('macro_status.json'):
                with open('macro_status.json', 'r') as f:
                    macro_status = json.load(f)
                    regime_used = macro_status.get('regime_name', 'Unknown')
                    metrics = macro_status.get('metrics', {})
                    dynamic_erp = metrics.get('equity_risk_premium')
                    if dynamic_erp is not None:
                        dynamic_erp = float(dynamic_erp)
        except Exception as e:
            print(f"[WARN] Could not load dynamic ERP from macro_status.json: {e}")
        
        # Priority: Provided > Dynamic ERP > Config Fallback
        if market_premium is not None:
            self.market_premium = market_premium
            print(f"[FinancialAuditor] Using PROVIDED ERP: {self.market_premium:.4f} ({self.market_premium*100:.2f}%)")
        elif dynamic_erp is not None:
            self.market_premium = dynamic_erp
            print(f"[SYSTEM] Using Dynamic ERP: {self.market_premium:.4f} ({self.market_premium*100:.2f}%) (Regime-Adaptive: {regime_used})")
        else:
            self.market_premium = default_erp
            print(f"[SYSTEM] Using Static ERP: {self.market_premium:.4f} ({self.market_premium*100:.2f}%) (Config Fallback)")
        
        # Log what we're using
        print(f"[FinancialAuditor] Using RFR: {self.risk_free:.4f} ({self.risk_free*100:.2f}%), ERP: {self.market_premium:.4f} ({self.market_premium*100:.2f}%)")

    def normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker symbol for yfinance (e.g., BRK.B -> BRK-B)."""
        # YFinance Ticker Formatting Fix
        if ticker in ['BRK.B', 'BF.B']:
            return ticker.replace('.', '-')
        else:
            return ticker # Preserve .AT, .L, .DE, etc.

    def audit_ticker(self, ticker: str) -> AuditSnapshot:
        """
        Perform financial audit on a ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            AuditSnapshot with calculated metrics
        """
        # 1. Fetch Data
        normalized = self.normalize_ticker(ticker)
        data = self.provider.get_financials(normalized)
        success = data.get("price") is not None
        
        if not success or not data:
            return AuditSnapshot(
                ticker=ticker,
                current_price=0.0,
                capm_return=None,
                gordon_return=None,
                margin_pct=None,
                dividend_yield=None,
                roe=None,
                payout_ratio=None
            )

        info = data.get('info', {})
        price = data.get('price', 0.0) or 0.0
        
        # 2. Get Metrics
        beta = data.get('beta') or 1.0
        div_yield = info.get('dividendYield', 0) or 0
        
        # Growth Estimate (ROE * Retention Ratio)
        roe = data.get('roic', 0) or 0  # Using ROIC/ROE from fetcher
        payout = info.get('payoutRatio', 0) or 0
        retention = 1 - payout if payout else 1.0
        growth_rate = roe * retention
        
        # Cap growth conservatively at 15%
        growth_rate = min(growth_rate, 0.15) if growth_rate else 0.0

        # 3. Calculate Returns (Using returns_calculator)
        # CAPM
        try:
            capm = rc.calculate_capm(
                beta=beta,
                risk_free_rate=self.risk_free,
                market_risk_premium=self.market_premium
            )
        except Exception:
            capm = self.risk_free + (beta * self.market_premium)
        
        # Gordon Growth (Dividend / (k - g))
        gordon_return = None
        margin_pct = None
        
        if div_yield > 0 and price > 0:
            try:
                # Calculate next dividend
                next_div = price * div_yield * (1 + growth_rate)
                
                # Use returns_calculator's gordon function if available
                gordon_result = rc.calculate_gordon_return(
                    current_price=price,
                    next_dividend=next_div,
                    growth_rate=growth_rate
                )
                if isinstance(gordon_result, tuple):
                    gordon_return, _ = gordon_result
                else:
                    gordon_return = gordon_result
                
                # Intrinsic Value calculation
                # If Expected Return > Required Return (CAPM), it's undervalued
                if capm and capm > growth_rate:
                    intrinsic_value = next_div / (capm - growth_rate)
                    margin_pct = ((intrinsic_value - price) / price) * 100
            except Exception:
                # Fallback: simple dividend yield + growth
                gordon_return = div_yield + growth_rate

        return AuditSnapshot(
            ticker=ticker,
            current_price=price,
            capm_return=capm,
            gordon_return=gordon_return,
            margin_pct=margin_pct,
            dividend_yield=div_yield,
            roe=roe,
            payout_ratio=payout
        )

