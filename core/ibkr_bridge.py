import os
import json
from ib_insync import IB, util

def fetch_ibkr_portfolio(host='127.0.0.1', port=7497, client_id=1):
    """
    Connects to local IBKR TWS/Gateway, fetches current portfolio positions,
    and updates portfolio.json for the PROMETHEUS workflow.
    Note: Port 7497 is default for TWS Paper Trading. Use 7496 for Live.
    """
    ib = IB()
    try:
        print(f"[ACTION] Connecting to IBKR TWS/Gateway at {host}:{port}...")
        ib.connect(host, port, clientId=client_id)
        
        print("[ACTION] Fetching portfolio positions...")
        positions = ib.positions()
        
        portfolio_data = {"positions": {}}
        total_value = 0.0
        
        TARGET_ACCOUNT = os.environ.get("IBKR_ACCOUNT", "UNKNOWN")
        
        for pos in positions:
            # Strictly isolate target account and ignore cash balances
            if pos.account == TARGET_ACCOUNT and pos.contract.secType != 'CASH':
                raw_symbol = pos.contract.symbol
                
                # Yahoo Finance / OpenBB Routing Map
                SYMBOL_MAP = {
                    "OPAP": "OPAP.AT",
                    "VUAA": "VUAA.L"
                }
                
                ticker = SYMBOL_MAP.get(raw_symbol, raw_symbol)
                quantity = float(pos.position)
                avg_cost = float(pos.avgCost)
                
                if quantity > 0:  # Only track long positions
                    portfolio_data["positions"][ticker] = {
                        "quantity": quantity,
                        "average_cost": avg_cost,
                        "asset_class": pos.contract.secType
                    }
        
        # Save to portfolio.json
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        portfolio_path = os.path.join(parent_dir, 'config', 'portfolio.json')
        
        os.makedirs(os.path.dirname(portfolio_path), exist_ok=True)
        with open(portfolio_path, 'w', encoding='utf-8') as f:
            json.dump(portfolio_data, f, indent=4)
            
        print(f"[SUCCESS] Dynamic Portfolio synchronized. Extracted {len(portfolio_data['positions'])} active assets.")
        
    except ConnectionRefusedError:
        print("[CRITICAL ERROR] Connection refused. Ensure IBKR TWS or Gateway is running locally, logged in, and API connections are enabled on the specified port.")
    except Exception as e:
        print(f"[CRITICAL ERROR] IBKR Data Fetch failed: {e}")
    finally:
        if ib.isConnected():
            ib.disconnect()

if __name__ == "__main__":
    # Default execution connects to paper trading port
    fetch_ibkr_portfolio()
