import sys
import os
import json
import numpy as np
import pandas as pd
from unittest.mock import patch, mock_open, MagicMock

# Ensure the PROMETHEUS_v4 module can be found
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from PROMETHEUS_v4.core.portfolio_optimizer import PortfolioOptimizer, PORTFOLIO_PATH, RESULTS_PATH

def mock_file_open(file_path, *args, **kwargs):
    fp_str = str(file_path)
    if fp_str.endswith('portfolio.json'):
        return mock_open(read_data=json.dumps([
            {"ticker": "NVDA", "quantity": 10, "avg_price": 100},
            {"ticker": "XOM", "quantity": 10, "avg_price": 50},
            {"ticker": "PG", "quantity": 10, "avg_price": 100}
        ]))()
    elif fp_str.endswith('analysis_results.json'):
        return mock_open(read_data=json.dumps({
            "holdings": {
                "NVDA": {"sector": "Technology", "status": "VALID", "fraud_risk": "LOW", "verdict": "BUY"},
                "XOM": {"sector": "Energy", "status": "VALID", "fraud_risk": "LOW", "verdict": "BUY"},
                "PG": {"sector": "Consumer Staples", "status": "VALID", "fraud_risk": "LOW", "verdict": "BUY"}
            }
        }))()
    elif 'allocation_optimization.json' in fp_str:
        return mock_open()()
    return mock_open(read_data='{}')()

def run_test():
    optimizer = PortfolioOptimizer()
    
    dates = pd.date_range(start="2023-01-01", periods=100)
    # Generate high volatility for NVDA (approx 5% daily std -> ~80% annualized)
    # This will easily breach the 45% Tech cap
    # XOM will have approx 2% daily std -> ~32% annualized (Should be below Energy 35% cap)
    # PG will have approx 1.5% daily std -> ~24% annualized (Should breach Staples 20% cap)
    # Fixed random seed for reproducible testing
    np.random.seed(42)
    returns_data = {
        "NVDA": np.random.normal(0, 0.05, 100),
        "XOM": np.random.normal(0, 0.02, 100),
        "PG": np.random.normal(0, 0.015, 100)
    }
    mock_returns = pd.DataFrame(returns_data, index=dates)
    
    mock_prices = pd.DataFrame(np.random.normal(100, 10, size=(100, 3)), columns=["NVDA", "XOM", "PG"], index=dates)
    
    with patch('builtins.open', new_callable=MagicMock) as m_open:
        m_open.side_effect = mock_file_open
        with patch.object(optimizer, 'load_prices', return_value=mock_prices):
            with patch.object(optimizer, 'get_returns', return_value=mock_returns):
                with patch.object(optimizer, 'load_regime', return_value="Regime_1_Bull"): 
                    try:
                        print("--- RUNNING TRACE FOR REGIME_1_BULL (EXPECT 0.5x SHRINKAGE) ---")
                        optimizer.optimize_hrp()
                    except Exception as e:
                        print(f"Error during optimization: {e}")

                print("\n======================================================\n")
                
                with patch.object(optimizer, 'load_regime', return_value="Regime_4_Bear"): 
                    try:
                        print("--- RUNNING TRACE FOR REGIME_4_BEAR (EXPECT 1.5x SHRINKAGE) ---")
                        optimizer.optimize_hrp()
                    except Exception as e:
                        print(f"Error during optimization: {e}")

if __name__ == "__main__":
    run_test()
