import os
import sys
from datetime import datetime, timedelta

# Import PROMETHEUS_v4 context
sys.path.append(os.path.join(os.path.dirname(__file__), 'core'))
try:
    from unified_data_provider import UnifiedDataProvider
except ImportError as e:
    print(f"[ERROR] Failed to import UnifiedDataProvider: {e}")
    sys.exit(1)

def run_dry_run():
    print("==================================================================")
    print(" PROMETHEUS V4: DRY RUN VERIFICATION (ALPACA V2 + SEC EDGAR)      ")
    print("==================================================================")
    
    # Optional setup for local .env testing if keys aren't exported
    # For a true dry-run without revealing secrets, if keys are missing we will catch it.
    key_id = os.environ.get("APCA_API_KEY_ID")
    secret_key = os.environ.get("APCA_API_SECRET_KEY")
    if not key_id or not secret_key:
        print("[NOTICE] Alpaca API keys not found in environment. Injecting generic test keys for the request matrix to see network failure...")
        os.environ["APCA_API_KEY_ID"] = "PKTEST_DUMMY_KEY"
        os.environ["APCA_API_SECRET_KEY"] = "SKTEST_DUMMY_SECRET"

    provider = UnifiedDataProvider()
    
    print("\n--- TEST PHASE 1: ALPACA MARKET DATA V2 (VECTORIZED HISTORY) ---")
    start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
    end_date = datetime.now().strftime('%Y-%m-%d')
    symbols_batch = "AAPL,MSFT"
    
    print(f"[ACTION] Fetching 5-year data ({start_date} to {end_date}) for batch: {symbols_batch}")
    hist_df = provider.get_price_history(symbols_batch, start=start_date, end=end_date)
    
    if not hist_df.empty:
        print("[SUCCESS] Alpaca Vectorized JSON Deserialization Complete!")
        print(hist_df.head(4))
        print(f"Total Rows Extracted: {len(hist_df)}")
    else:
        print("[INFO] DataFrame empty (expected if dummy keys were injected or API returned 401 Unauthorized)")
        
    print("\n--- TEST PHASE 2: SEC EDGAR FUNDAMENTAL ISOLATION (LAYER 0) ---")
    print(f"[ACTION] Initiating Fundamental Protocol for AAPL")
    financials = provider.get_financials("AAPL")
    
    # Asserting fundamental variables are populated from Beneish module
    beneish = financials.get('beneish_m_score', {})
    cy_data = beneish.get('current_year', {})
    sales = cy_data.get('sales_revenue')
    net_inc = cy_data.get('net_income')
    
    if sales is not None or net_inc is not None:
        print("[SUCCESS] Intact SEC Fundamental Connectivity Confirmed!")
        print(f"  > AAPL Extracted Sales : {sales}")
        print(f"  > AAPL Extracted NetInc: {net_inc}")
        print(f"  > Source : {financials.get('_source', financials.get('metadata', {}).get('source', 'Unknown'))}")
    else:
        print("[WARNING] SEC Pipeline Data Vacuum Detected.")
        
    print("==================================================================")
    print(" DRY RUN COMPLETE                                                 ")
    print("==================================================================")

if __name__ == "__main__":
    run_dry_run()
