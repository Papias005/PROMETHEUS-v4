#!/usr/bin/env python3
"""
Risk Monitor: Volatility Targeting & Simulation
Implements 'Volatility Managed Portfolio' logic [Source: Long-Term Portfolios PDF].
NEW: Compares Current Risk vs. Optimized (HRP) Risk.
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
import warnings

warnings.filterwarnings('ignore')

class RiskMonitor:
    def __init__(self):
        self.target_volatility = 0.15  # 15% Annualized Volatility Target
        self.load_data()

    def load_data(self):
        try:
            with open('portfolio.json', 'r') as f:
                self.portfolio = json.load(f)
            with open('market_data_history.json', 'r') as f:
                self.history_data = json.load(f)
            
            # Load HRP Targets for comparison
            try:
                with open('allocation_optimization.json', 'r') as f:
                    self.optimized_targets = json.load(f)['weights']
            except FileNotFoundError:
                self.optimized_targets = None
            
            self.prices_df = pd.DataFrame.from_dict(self.history_data, orient='index')
            self.prices_df.index = pd.to_datetime(self.prices_df.index)
            self.prices_df = self.prices_df.sort_index()
            
        except FileNotFoundError:
            print("[ERROR] Data files missing. Run 'price_fetcher.py' first.")
            sys.exit(1)

    def calculate_volatility(self, weights_dict):
        """Calculates annualized volatility for a given set of weights."""
        returns = self.prices_df.pct_change().dropna()
        
        # Align weights with available market data
        valid_tickers = [t for t in weights_dict.keys() if t in returns.columns]
        
        if not valid_tickers:
            return 0.0
            
        # Normalize weights to sum to 1 (in case of partial data)
        w_vector = np.array([weights_dict[t] for t in valid_tickers])
        w_vector = w_vector / w_vector.sum()
        
        # Calculate portfolio returns series
        port_returns = returns[valid_tickers].dot(w_vector)
        
        # Annualized Volatility (Max of 20d and 60d for robustness)
        vol_20d = port_returns.tail(20).std() * np.sqrt(252)
        vol_60d = port_returns.tail(60).std() * np.sqrt(252)
        
        return max(vol_20d, vol_60d)

    def get_current_weights(self):
        total_val = 0
        weights = {}
        for item in self.portfolio:
            # Approximate using avg_price (cost basis)
            val = item['quantity'] * item['avg_price'] 
            weights[item['ticker']] = val
            total_val += val
            
        if total_val == 0: return {}
        return {k: v/total_val for k, v in weights.items()}

    def analyze(self):
        print("\n=== RISK MONITOR: VOLATILITY CONTROL LAYER ===")
        print(f"Target Volatility: {self.target_volatility:.1%} (Scientific Benchmark)")
        print("-" * 65)
        
        # 1. Calculate Current Risk
        curr_weights = self.get_current_weights()
        current_vol = self.calculate_volatility(curr_weights)
        
        print(f"Current Portfolio Volatility:   {current_vol:.1%}", end=" ")
        
        if current_vol > self.target_volatility:
            print("[HIGH STRESS]")
        else:
            print("[SAFE]")

        # 2. Calculate Projected Risk (if optimized)
        if self.optimized_targets:
            opt_vol = self.calculate_volatility(self.optimized_targets)
            print(f"Projected Volatility (HRP):     {opt_vol:.1%} [OPTIMIZED]")
            
            diff = opt_vol - current_vol
            print(f"Potential Risk Reduction:      {diff:+.1%}")
            
            if current_vol > 0.25 and opt_vol < 0.20:
                print("\n>> INSIGHT: Diversification would move you from 'Casino' to 'Investment' zone.")

        print("-" * 65)

        # 3. Allocation Advice (Based on CURRENT Volatility)
        # Exposure = Target / Current
        exposure_ratio = self.target_volatility / current_vol if current_vol > 0 else 0
        
        # Cap leverage at 1.0
        recommended_exposure = min(1.0, exposure_ratio)
        recommended_cash = 1.0 - recommended_exposure
        
        print("SCIENTIFIC ALLOCATION ADVICE (Current State):")
        print(f"-> Equity Exposure: {recommended_exposure:.1%}")
        print(f"-> Cash Buffer:     {recommended_cash:.1%}")
        
        if recommended_cash > 0.05:
            print("\n[ACTION REQUIRED] Market too volatile for your current concentration.")
            if self.optimized_targets:
                print("OPTION A: Sell assets to raise Cash (Defensive).")
                print("OPTION B: Rebalance to HRP Targets to lower Volatility naturally.")
        else:
            print("\n[NO ACTION] Volatility is within limits.")

if __name__ == "__main__":
    RiskMonitor().analyze()
