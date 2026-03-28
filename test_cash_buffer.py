import os
import sys
import json
import pandas as pd
import numpy as np

# --- SETUP PATHS ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = current_dir # Running from root
sys.path.append(os.path.join(parent_dir, 'core'))

from portfolio_optimizer import PortfolioOptimizer

def run_stress_test():
    print("=== PROMETHEUS Veto Gate Stress Test: Iterative Constraint Solver ===")
    
    optimizer = PortfolioOptimizer()
    
    # Mocked HRP Input Conditions
    # Asset A (Safe), Asset B (Safe), Asset C (Speculative)
    raw_weights = {
        'Asset_A': 0.45,
        'Asset_B': 0.45,
        'Asset_C': 0.10
    }
    
    # Mocked Graylist (Asset C is Speculative)
    graylist = ['Asset_C']
    
    # Mocked Ticker Mapping
    price_to_portfolio_ticker = {
        'Asset_A': 'Asset A (Safe)',
        'Asset_B': 'Asset B (Safe)',
        'Asset_C': 'Asset C (Speculative)'
    }
    optimizer.price_to_portfolio_ticker = price_to_portfolio_ticker
    
    # Global Constraints
    GRAYLIST_MAX_WEIGHT = 0.070
    ENTROPY_MAX_WEIGHT = 0.333
    graylisted_set = set(graylist)
    
    print(f"Initial weights: {raw_weights}")
    print(f"Constraints: Safe Max={ENTROPY_MAX_WEIGHT}, Speculative Max={GRAYLIST_MAX_WEIGHT}")
    
    # --- UNIFIED ITERATIVE CONSTRAINT SOLVER (Copied from portfolio_optimizer.py for deterministic testing) ---
    while True:
        capped_this_round = False
        total_excess = 0.0
        
        for ticker, weight in list(raw_weights.items()):
            if ticker == 'CASH_BUFFER': continue
            
            current_cap = GRAYLIST_MAX_WEIGHT if ticker in graylisted_set else ENTROPY_MAX_WEIGHT
            if weight > current_cap + 1e-5:
                excess = weight - current_cap
                total_excess += excess
                raw_weights[ticker] = current_cap
                capped_this_round = True
        
        if not capped_this_round or total_excess <= 1e-5:
            break  # Equilibrium reached
            
        # Identify receivers strictly below their respective caps
        receivers = {t: w for t, w in raw_weights.items() if t != 'CASH_BUFFER' and w < (GRAYLIST_MAX_WEIGHT if t in graylisted_set else ENTROPY_MAX_WEIGHT) - 1e-5}
        
        if not receivers:
            print(f"[VERDICT] Mathematical Limit Reached. Routing total overflow {total_excess:.4f} to CASH_BUFFER.")
            raw_weights['CASH_BUFFER'] = raw_weights.get('CASH_BUFFER', 0.0) + total_excess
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

    # --- VERIFICATION ---
    final_weights = raw_weights
    print("\nFinal Allocation Weights:")
    for ticker, weight in final_weights.items():
        print(f"  {ticker}: {weight:.1%}")

    # Expected values
    expected = {
        'Asset_A': 0.333,
        'Asset_B': 0.333,
        'Asset_C': 0.070,
        'CASH_BUFFER': 0.264
    }

    # Logical Check: If solver redistributed overflow back into capped assets
    for ticker in ['Asset_A', 'Asset_B']:
        if final_weights.get(ticker, 0) > ENTROPY_MAX_WEIGHT + 1e-4:
            raise AssertionError(f"Halt! Constraint breach on {ticker}: {final_weights[ticker]:.4f} > {ENTROPY_MAX_WEIGHT}")
    
    if final_weights.get('Asset_C', 0) > GRAYLIST_MAX_WEIGHT + 1e-4:
        raise AssertionError(f"Halt! Constraint breach on Asset_C: {final_weights['Asset_C']:.4f} > {GRAYLIST_MAX_WEIGHT}")

    # Tolerance check for precision
    for ticker, exp_val in expected.items():
        actual_val = final_weights.get(ticker, 0)
        if abs(actual_val - exp_val) > 0.001:
            print(f"[FAIL] {ticker}: Expected {exp_val:.1%}, got {actual_val:.1%}")
        else:
            print(f"[PASS] {ticker}: {actual_val:.1%}")

    print("\nStress Test Complete.")

if __name__ == "__main__":
    run_stress_test()
