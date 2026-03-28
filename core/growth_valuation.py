#!/usr/bin/env python3
"""
Growth Valuation Engine
Implements sophisticated 3-Stage DCF model for high-growth stocks.
Based on 'Valuing High-Growth Stocks' research methodology.

Features:
- Clean FCF calculation (SBC adjustment) - Method A
- R&D capitalization (3-year amortization)
- 3-Stage DCF with dynamic WACC (Beta Glide Path + Exponential Decay)
- Exponential Growth Decay (replaces linear interpolation)
- Winsorization for growth inputs (robustness)
- Regime-aware discounting (loads ERP and RFR from macro_status.json)
- Terminal value calculation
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

from typing import Optional, Tuple, Dict
import numpy as np
import json


class GrowthValuationEngine:
    """
    Growth-Adjusted Valuation Engine for Tech/Growth stocks.
    Implements 3-Stage DCF with SBC adjustment, R&D capitalization, and Exponential Beta Glide Path.
    Features regime-aware discounting and exponential growth decay.
    """
    
    def __init__(self, market_risk_premium: Optional[float] = None, tax_rate: float = 0.21):
        """
        Initialize Growth Valuation Engine.
        
        Args:
            market_risk_premium: Market risk premium (optional, will load from macro_status.json if None)
            tax_rate: Corporate tax rate (default: 21%)
        """
        # If not provided, will be loaded dynamically from macro_status.json
        self.market_risk_premium = market_risk_premium
        self.tax_rate = tax_rate
        
        # Growth Winsorization: Cap at 95th percentile (50% for extreme outliers)
        self.max_growth_rate = 0.50  # 50% absolute cap
    
    def get_clean_fcf(self, ocf: float, capex: float, sbc: Optional[float] = None) -> float:
        """
        Calculate Clean Free Cash Flow with SBC adjustment.
        
        Implements 'Method A' from the research: Treat SBC as a real cash expense.
        Clean_FCF = ocf - capex - sbc
        
        Args:
            ocf: Operating Cash Flow
            capex: Capital Expenditures
            sbc: Stock-Based Compensation expense (defaults to 0 if None)
        
        Returns:
            Clean Free Cash Flow
        """
        # PHASE 3: Default SBC to 0 if missing (instead of returning None)
        if sbc is None:
            sbc = 0.0
        
        # Method A: Treat SBC as a real cash expense
        clean_fcf = ocf - capex - sbc
        return clean_fcf
    
    def capitalize_rnd(self, ebit: float, rnd_expense: Optional[float] = None) -> float:
        """
        Capitalize R&D expenses and adjust EBIT.
        
        Implements R&D Capitalization with 3-year amortizable life.
        Adj_EBIT = ebit + rnd_expense - (rnd_expense / 3)
        
        Args:
            ebit: Reported EBIT (Earnings Before Interest and Taxes)
            rnd_expense: Research & Development expense (defaults to 0 if None)
        
        Returns:
            Adjusted EBIT
        """
        # PHASE 3: Default R&D to 0 if missing (instead of returning None)
        if rnd_expense is None:
            rnd_expense = 0.0
        
        # Assume 3-year amortizable life
        # Annual amortization = rnd_expense / 3
        annual_amortization = rnd_expense / 3
        
        # Adjusted EBIT = Reported EBIT + R&D Expense - Amortization
        adj_ebit = ebit + rnd_expense - annual_amortization
        
        return adj_ebit
    
    def calculate_wacc(self, beta: float, risk_free_rate: float, 
                      equity_weight: float = 1.0, debt_weight: float = 0.0,
                      cost_of_debt: Optional[float] = None) -> float:
        """
        Calculate Weighted Average Cost of Capital (WACC).
        
        Args:
            beta: Beta for the given year
            risk_free_rate: Risk-free rate
            equity_weight: Weight of equity in capital structure (default: 1.0 for all equity)
            debt_weight: Weight of debt in capital structure (default: 0.0)
            cost_of_debt: Cost of debt (default: risk_free_rate + 2%)
        
        Returns:
            WACC as decimal (e.g., 0.10 for 10%)
        """
        # Cost of Equity = Risk-Free Rate + Beta * Market Risk Premium
        cost_of_equity = risk_free_rate + (beta * self.market_risk_premium)
        
        # Cost of Debt (default: risk-free rate + 2% spread)
        if cost_of_debt is None:
            cost_of_debt = risk_free_rate + 0.02
        
        # WACC = (Equity Weight * Cost of Equity) + (Debt Weight * Cost of Debt * (1 - Tax Rate))
        wacc = (equity_weight * cost_of_equity) + (debt_weight * cost_of_debt * (1 - self.tax_rate))
        
        return wacc
    
    def get_beta_for_year(self, year: int, current_beta: float, decay_constant: float = 0.15) -> float:
        """
        Get beta for a given year using Exponential Beta Glide Path.
        
        Beta Glide Path: Exponentially reverts Beta from current_beta to 1.0 over 10 years.
        Formula: beta_t = 1.0 + (current_beta - 1.0) * exp(-decay_constant * t)
        
        Year 1 Beta = current_beta
        Year 10 Beta ≈ 1.0 (asymptotically approaches market beta)
        
        Args:
            year: Projection year (1-10)
            current_beta: Current beta of the company
            decay_constant: Exponential decay rate (default: 0.15, higher = faster reversion)
        
        Returns:
            Beta for the specified year
        """
        if year <= 1:
            return current_beta
        elif year >= 10:
            return 1.0
        else:
            # Exponential decay: Beta reverts to 1.0 (market beta)
            # Formula: beta_t = beta_terminal + (beta_initial - beta_terminal) * exp(-decay * t)
            beta_terminal = 1.0
            t = year - 1  # Years from start (0-indexed)
            beta = beta_terminal + (current_beta - beta_terminal) * np.exp(-decay_constant * t)
            return beta
    
    def winsorize_growth_rate(self, growth_rate: float) -> float:
        """
        Winsorize growth rate to prevent extreme outliers from distorting Fair Value.
        
        Caps growth rate at 95th percentile (self.max_growth_rate) to ensure robustness.
        
        Args:
            growth_rate: Raw growth rate input
        
        Returns:
            Winsorized growth rate (capped at max_growth_rate)
        """
        if growth_rate is None or np.isnan(growth_rate):
            return 0.0
        
        # Cap at maximum allowed growth rate (95th percentile equivalent)
        winsorized = min(growth_rate, self.max_growth_rate)
        
        # Floor at -50% (prevent extreme negative growth from causing issues)
        winsorized = max(winsorized, -0.50)
        
        return winsorized
    
    def load_macro_data(self) -> Dict[str, float]:
        """
        Load dynamic macro data from macro_status.json.
        
        Returns:
            Dictionary with 'equity_risk_premium' and 'ten_year_yield' (as decimals)
            Falls back to defaults if file not found or parsing fails.
        """
        default_erp = 0.0379  # 3.79% default
        default_rfr = 0.042   # 4.2% default (10Y Treasury typical)
        
        try:
            if os.path.exists('macro_status.json'):
                with open('macro_status.json', 'r') as f:
                    macro_status = json.load(f)
                    metrics = macro_status.get('metrics', {})
                    
                    # Extract equity_risk_premium (already as decimal, e.g., 0.055)
                    erp = metrics.get('equity_risk_premium')
                    if erp is not None:
                        erp = float(erp)
                    else:
                        erp = default_erp
                    
                    # Extract ten_year_yield (as percentage, e.g., 4.21 -> 0.0421)
                    ten_year = metrics.get('ten_year_yield')
                    if ten_year is not None:
                        rfr = float(ten_year) / 100.0  # Convert percentage to decimal
                    else:
                        rfr = default_rfr
                    
                    return {
                        'equity_risk_premium': erp,
                        'ten_year_yield': rfr,
                        'regime': macro_status.get('regime_name', 'Unknown')
                    }
        except Exception as e:
            print(f"[WARN] Could not load macro_status.json: {e}. Using defaults.")
        
        return {
            'equity_risk_premium': default_erp,
            'ten_year_yield': default_rfr,
            'regime': 'Unknown'
        }
    
    def get_growth_rate_exponential(self, year: int, initial_growth: float, 
                                    terminal_growth: float, decay_constant: float = 0.20) -> float:
        """
        Calculate growth rate using Exponential Decay function.
        
        Formula: g_t = g_terminal + (g_initial - g_terminal) * exp(-decay_constant * t)
        
        This replaces linear interpolation with a more realistic exponential decay,
        where growth decays faster in early years and approaches terminal growth asymptotically.
        
        Args:
            year: Projection year (1-10)
            initial_growth: Initial growth rate (Stage 1)
            terminal_growth: Terminal growth rate (Stage 3, typically RFR)
            decay_constant: Exponential decay rate (default: 0.20, higher = faster decay)
        
        Returns:
            Growth rate for the specified year
        """
        if year <= 1:
            return initial_growth
        
        # Exponential decay: g_t = g_terminal + (g_initial - g_terminal) * exp(-decay * t)
        t = year - 1  # Years from start (0-indexed)
        growth = terminal_growth + (initial_growth - terminal_growth) * np.exp(-decay_constant * t)
        
        return growth
    
    def calculate_intrinsic_value(self, ticker: str, free_cash_flow: float, 
                                 growth_rate: float, beta: float, 
                                 risk_free_rate: Optional[float] = None, 
                                 shares_outstanding: float = 0.0,
                                 debt: float = 0.0, cash: float = 0.0,
                                 equity_weight: float = 1.0, debt_weight: float = 0.0,
                                 cost_of_debt: Optional[float] = None,
                                 decay_constant_growth: float = 0.20,
                                 decay_constant_beta: float = 0.15) -> Optional[float]:
        """
        Calculate intrinsic value using 3-Stage DCF Model with Exponential Growth Decay and Beta Glide Path.
        
        3-Stage DCF Logic:
        - Stage 1 (Years 1-5): Growth at initial rate (Winsorized and capped)
        - Stage 2 (Years 6-10): Exponential decay of growth down to terminal growth (RFR)
        - Terminal Value: Growth = risk_free_rate
        
        Exponential Growth Decay:
        - Formula: g_t = g_terminal + (g_initial - g_terminal) * exp(-decay_constant * t)
        - More realistic than linear interpolation (faster decay in early years)
        
        Exponential Beta Glide Path:
        - Year 1 Beta = current_beta
        - Year 10 Beta ≈ 1.0 (exponentially reverts to market beta)
        - Formula: beta_t = 1.0 + (current_beta - 1.0) * exp(-decay_constant * t)
        
        Dynamic WACC:
        - Loads equity_risk_premium and ten_year_yield from macro_status.json
        - Regime-aware discounting (adapts to economic conditions)
        
        Discounting: Sum PV of Cash Flows + PV of Terminal Value
        Equity Value: PV_Enterprise_Value + cash - debt
        Return: Equity_Value / shares_outstanding
        
        Args:
            ticker: Ticker symbol (for logging/debugging)
            free_cash_flow: Base Free Cash Flow (Clean FCF)
            growth_rate: Initial growth rate (will be Winsorized and capped)
            beta: Current beta of the company
            risk_free_rate: Risk-free rate (optional, will load from macro_status.json if None)
            shares_outstanding: Number of shares outstanding
            debt: Total debt (default: 0.0)
            cash: Total cash (default: 0.0)
            equity_weight: Weight of equity in capital structure (default: 1.0)
            debt_weight: Weight of debt in capital structure (default: 0.0)
            cost_of_debt: Cost of debt (default: risk_free_rate + 2%)
            decay_constant_growth: Exponential decay rate for growth (default: 0.20)
            decay_constant_beta: Exponential decay rate for beta (default: 0.15)
        
        Returns:
            Intrinsic value per share, or None if calculation fails
        """
        try:
            # Load dynamic macro data (ERP and RFR from macro_status.json)
            macro_data = self.load_macro_data()
            dynamic_erp = macro_data['equity_risk_premium']
            dynamic_rfr = macro_data['ten_year_yield']
            regime = macro_data['regime']
            
            # Use provided RFR or dynamic RFR from macro_status.json
            if risk_free_rate is None:
                risk_free_rate = dynamic_rfr
            
            # Use dynamic ERP if not set in __init__
            if self.market_risk_premium is None:
                self.market_risk_premium = dynamic_erp
                print(f"[GrowthValuation] Using Dynamic ERP: {self.market_risk_premium:.4f} ({self.market_risk_premium*100:.2f}%) (Regime: {regime})")
            else:
                print(f"[GrowthValuation] Using Provided ERP: {self.market_risk_premium:.4f} ({self.market_risk_premium*100:.2f}%)")
            
            print(f"[GrowthValuation] Using RFR: {risk_free_rate:.4f} ({risk_free_rate*100:.2f}%)")
            
            # Winsorize growth rate to prevent extreme outliers
            growth_rate_winsorized = self.winsorize_growth_rate(growth_rate)
            if growth_rate_winsorized != growth_rate:
                print(f"[GrowthValuation] Winsorized growth rate: {growth_rate:.2%} → {growth_rate_winsorized:.2%}")
            
            # Cap growth rate at 20% for Stage 1 (conservative cap)
            growth_rate_stage1 = min(growth_rate_winsorized, 0.20)
            
            # Terminal growth = risk_free_rate
            terminal_growth = risk_free_rate
            
            # Project FCF for 10 years using Exponential Growth Decay
            fcf_projections = []
            discount_factors = []
            
            for year in range(1, 11):
                # Calculate growth rate using Exponential Decay function
                # This replaces linear interpolation with more realistic exponential decay
                growth = self.get_growth_rate_exponential(
                    year=year,
                    initial_growth=growth_rate_stage1,
                    terminal_growth=terminal_growth,
                    decay_constant=decay_constant_growth
                )
                
                # Project FCF
                if year == 1:
                    projected_fcf = free_cash_flow * (1 + growth)
                else:
                    projected_fcf = fcf_projections[-1] * (1 + growth)
                
                fcf_projections.append(projected_fcf)
                
                # Calculate WACC for this year using Exponential Beta Glide Path
                year_beta = self.get_beta_for_year(year, beta, decay_constant=decay_constant_beta)
                wacc = self.calculate_wacc(year_beta, risk_free_rate, equity_weight, debt_weight, cost_of_debt)
                discount_factors.append(wacc)
            
            # Discount FCFs to present value
            pv_fcf = []
            
            for year, fcf in enumerate(fcf_projections, 1):
                # Discount each FCF using cumulative WACC
                # For year 1, discount by (1 + wacc_1)
                # For year 2, discount by (1 + wacc_1) * (1 + wacc_2), etc.
                discount_factor = 1.0
                for y in range(1, year + 1):
                    wacc_y = discount_factors[y - 1]
                    discount_factor *= (1 + wacc_y)
                pv = fcf / discount_factor
                pv_fcf.append(pv)
            
            # Terminal value calculation
            # Terminal Value: Growth = risk_free_rate
            last_fcf = fcf_projections[-1] if fcf_projections else free_cash_flow
            
            # Terminal FCF = Last FCF * (1 + terminal_growth)
            terminal_fcf = last_fcf * (1 + terminal_growth)
            
            # Calculate terminal WACC (using market beta = 1.0)
            terminal_beta = 1.0
            terminal_wacc = self.calculate_wacc(terminal_beta, risk_free_rate, equity_weight, debt_weight, cost_of_debt)
            
            # Terminal value = Terminal FCF / (WACC_terminal - g)
            if terminal_wacc > terminal_growth:
                terminal_value = terminal_fcf / (terminal_wacc - terminal_growth)
            else:
                # Fallback if WACC <= growth (use 1% spread)
                terminal_value = terminal_fcf / 0.01
            
            # Discount terminal value to present (discount by all 10 years)
            discount_factor_terminal = 1.0
            for y in range(1, 11):
                wacc_y = discount_factors[y - 1]
                discount_factor_terminal *= (1 + wacc_y)
            terminal_pv = terminal_value / discount_factor_terminal
            
            # Total enterprise value (PV of Cash Flows + PV of Terminal Value)
            pv_enterprise_value = sum(pv_fcf) + terminal_pv
            
            # Equity Value = PV_Enterprise_Value + cash - debt
            equity_value = pv_enterprise_value + cash - debt
            
            # Return: Equity_Value / shares_outstanding
            intrinsic_value_per_share = equity_value / shares_outstanding if shares_outstanding > 0 else None
            
            return intrinsic_value_per_share
        
        except Exception as e:
            print(f"[ERROR] Growth valuation calculation failed for {ticker}: {e}")
            import traceback
            traceback.print_exc()
            return None


if __name__ == "__main__":
    # Example usage
    engine = GrowthValuationEngine()
    
    # Example: Clean FCF calculation
    clean_fcf = engine.get_clean_fcf(
        ocf=1000000000,  # $1B Operating Cash Flow
        capex=200000000,  # $200M CapEx
        sbc=100000000  # $100M Stock-Based Compensation
    )
    print(f"Clean FCF: ${clean_fcf:,.0f}")
    
    # Example: R&D Capitalization
    adjusted_ebit = engine.capitalize_rnd(
        ebit=500000000,  # $500M EBIT
        rnd_expense=200000000  # $200M R&D
    )
    print(f"Adjusted EBIT: ${adjusted_ebit:,.0f}")
    print(f"  (R&D Expense: $200M, Amortization: $66.67M)")
    
    # Example: Intrinsic Value Calculation (with dynamic macro data loading)
    # Note: risk_free_rate is now optional - will load from macro_status.json if None
    intrinsic_value = engine.calculate_intrinsic_value(
        ticker="AAPL",
        free_cash_flow=clean_fcf,
        growth_rate=0.15,  # 15% growth (will be Winsorized if > 50%)
        beta=1.2,
        risk_free_rate=None,  # Will load from macro_status.json dynamically
        shares_outstanding=15000000000,  # 15B shares
        debt=100000000000,  # $100B debt
        cash=50000000000  # $50B cash
        # decay_constant_growth=0.20 (default)
        # decay_constant_beta=0.15 (default)
    )
    
    if intrinsic_value:
        print(f"\nIntrinsic Value per Share: ${intrinsic_value:.2f}")
        print(f"  (Using Exponential Growth Decay and Beta Glide Path)")
        print(f"  (Dynamic ERP and RFR loaded from macro_status.json)")
