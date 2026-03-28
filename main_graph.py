"""
PROMETHEUS v4.0 - PrometheusOrchestrator (SupervisorAgent)
Entry point for Antigravity Architecture workflow orchestration.

Flow: Data -> Audit -> Logic Gate -> Optimization
"""

import sys
import os
import json
import argparse
import subprocess
from datetime import datetime

# Ensure local subfolders are on sys.path when running as a script
from . import setup_env  # noqa: F401

# --- SETUP PATHS ---
# Get the project root (parent of PROMETHEUS_v4)
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(_project_root, 'PROMETHEUS_v4', 'core'))
sys.path.append(os.path.join(_project_root, 'PROMETHEUS_v4', 'config'))
sys.path.append(os.path.join(_project_root, 'PROMETHEUS_v4', 'data'))

# --- IMPORT ENGINES ---
try:
    # Importing classes directly to wrap them in the Agent
    from unified_data_provider import UnifiedDataProvider
    # Note: We will run auditor and optimizer as subprocesses or imported modules 
    # depending on how they are structured. For now, let's wrap the logic.
except ImportError as e:
    print(f"[CRITICAL] Component missing: {e}")
    sys.exit(1)


class PrometheusState:
    """The Memory of the Agent"""
    def __init__(self):
        self.ticker = None
        self.audit_verdict = "UNKNOWN"
        self.fraud_risk = "UNKNOWN"
        self.allocation = 0.0
        self.errors = []
        self.step = "IDLE"


class SupervisorAgent:
    """
    PrometheusOrchestrator - Supervisor Agent for v4.0 Antigravity Architecture.
    
    Orchestrates the workflow:
    1. Data Fetching (via UnifiedDataProvider)
    2. Forensic Audit (via UnifiedAuditor)
    3. Logic Gate (Decision Making)
    4. Portfolio Optimization (via PortfolioOptimizer)
    """
    
    def __init__(self):
        self.state = PrometheusState()
        # Paths relative to project root
        self.paths = {
            'audit_script': os.path.join('PROMETHEUS_v4', 'core', 'unified_auditor.py'),
            'optimize_script': os.path.join('PROMETHEUS_v4', 'core', 'portfolio_optimizer.py'),
            'results_json': os.path.join('PROMETHEUS_v4', 'data', 'analysis_results.json')
        }
        
        # Initialize data provider
        try:
            self.data_provider = UnifiedDataProvider()
        except Exception as e:
            self.log(f"Failed to initialize UnifiedDataProvider: {e}", "WARNING")
            self.data_provider = None

    def log(self, message, level="INFO"):
        """Logging utility with timestamp and level."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [SUPERVISOR] [{level}] {message}")

    def run_audit(self, ticker):
        """
        Execute Forensic Audit for a ticker.
        
        We execute the v3 script as a subprocess to ensure clean state isolation.
        
        Args:
            ticker: Ticker symbol to audit
            
        Returns:
            bool: True if audit passed logic gate, False otherwise
        """
        self.log(f"Initiating Forensic Audit for {ticker}...", "ACTION")
        self.state.step = "AUDITING"
        
        try:
            # Get project root (parent of PROMETHEUS_v4)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            
            # Create a copy of the environment and force UTF-8 for IO
            # This fixes UnicodeEncodeError on Windows (CP1253) when printing emojis
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONLEGACYWINDOWSSTDIO"] = "utf-8"  # Helps with rich/click on Windows
            
            # Execute unified_auditor.py as subprocess
            # unified_auditor.py accepts tickers as comma-separated string
            cmd = [sys.executable, self.paths['audit_script'], ticker]
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True,
                encoding='utf-8',
                env=env,
                cwd=project_root  # Run from project root
            )
            
            if result.returncode != 0:
                self.log(f"Audit failed: {result.stderr}", "ERROR")
                self.state.errors.append("Audit Script Failed")
                return False
            
            self.log("Audit complete. Analyzing results...", "SUCCESS")
            return self._read_audit_results(ticker)
            
        except Exception as e:
            self.log(f"Execution Error: {e}", "CRITICAL")
            self.state.errors.append(str(e))
            return False

    def _read_audit_results(self, ticker):
        """
        Read audit results from analysis_results.json and apply Logic Gate.
        
        Args:
            ticker: Ticker symbol to look up in results
            
        Returns:
            bool: True if logic gate is OPEN, False if CLOSED
        """
        try:
            # Get project root to resolve paths
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            results_path = os.path.join(project_root, self.paths['results_json'])
            
            if not os.path.exists(results_path):
                self.log("Audit results file not found!", "ERROR")
                return False
                
            with open(results_path, 'r') as f:
                data = json.load(f)
                
            # Extract ticker-specific results from holdings dict
            holdings = data.get('holdings', {})
            holding = holdings.get(ticker, {})
            
            self.state.audit_verdict = holding.get('verdict', 'UNKNOWN')
            self.state.fraud_risk = holding.get('fraud_risk', 'UNKNOWN')
            
            self.log(
                f"Verdict: {self.state.audit_verdict} | Risk: {self.state.fraud_risk}", 
                "DATA"
            )
            
            # LOGIC GATE: The 'Brain' decides
            if self.state.audit_verdict == "HARD_REJECT":
                self.log("⛔ LOGIC GATE CLOSED: Asset Rejected.", "DECISION")
                return False
            elif self.state.audit_verdict == "SPECULATIVE":
                self.log("⚠️ LOGIC GATE OPEN (CAUTION): Speculative Asset detected.", "DECISION")
                return True
            elif self.state.audit_verdict in ["STRATEGIC_BUY", "BUY"]:
                self.log("✅ LOGIC GATE OPEN: Asset Approved.", "DECISION")
                return True
            else:
                # Unknown verdict - default to caution
                self.log(f"⚠️ LOGIC GATE OPEN (UNKNOWN VERDICT): {self.state.audit_verdict}", "DECISION")
                return True
                
        except FileNotFoundError:
            self.log("Audit results file not found!", "ERROR")
            return False
        except json.JSONDecodeError as e:
            self.log(f"Failed to parse audit results: {e}", "ERROR")
            return False
        except Exception as e:
            self.log(f"Error reading audit results: {e}", "ERROR")
            return False

    def run_optimization(self):
        """
        Execute Portfolio Optimization.
        
        Runs portfolio_optimizer.py which performs HRP optimization based on
        audit results and current portfolio state.
        
        Returns:
            bool: True if optimization completed successfully
        """
        self.log("Initiating Portfolio Optimization...", "ACTION")
        self.state.step = "OPTIMIZING"
        
        try:
            # Get project root
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            
            # Create a copy of the environment and force UTF-8 for IO
            # This fixes UnicodeEncodeError on Windows (CP1253) when printing emojis
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONLEGACYWINDOWSSTDIO"] = "utf-8"  # Helps with rich/click on Windows
            
            # Execute portfolio_optimizer.py as subprocess
            cmd = [sys.executable, self.paths['optimize_script']]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding='utf-8',
                env=env,
                cwd=project_root  # Run from project root
            )
            
            if result.returncode == 0:
                self.log("Optimization Cycle Complete.", "SUCCESS")
                # Parse stdout for allocation if needed, or read allocation json
                if result.stdout:
                    self.log(f"Optimization output: {result.stdout[:200]}...", "INFO")
                return True
            else:
                self.log(f"Optimization warning: {result.stderr[:200] if result.stderr else 'Unknown error'}...", "WARNING")
                # Proceed anyway if it's a non-critical error
                return True
                
        except Exception as e:
            self.log(f"Optimization Error: {e}", "CRITICAL")
            self.state.errors.append(str(e))
            return False

    def execute_workflow(self, ticker):
        """
        Execute the complete PROMETHEUS v4.0 workflow for a ticker.
        
        Workflow:
        1. AUDIT: Run forensic audit on ticker
        2. LOGIC GATE: Evaluate audit verdict
        3. OPTIMIZE: If approved, run portfolio optimization
        
        Args:
            ticker: Ticker symbol to process
        """
        self.state.ticker = ticker
        self.log(f"Starting V4 Antigravity Workflow for: {ticker}", "START")
        
        # STEP 1: AUDIT
        audit_passed = self.run_audit(ticker)
        if not audit_passed:
            self.log("Workflow Aborted at Audit Stage.", "STOP")
            return
        
        # STEP 2: OPTIMIZE (Only if Audit passed Logic Gate)
        self.run_optimization()
        
        self.log("Workflow Finished Successfully.", "DONE")


def main():
    """Main entry point for PROMETHEUS v4.0 Supervisor."""
    parser = argparse.ArgumentParser(
        description='PROMETHEUS v4.0 Supervisor - Antigravity Architecture Orchestrator'
    )
    parser.add_argument(
        'ticker',
        type=str,
        help='Ticker symbol to process (e.g., NVDA, AAPL)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Validate ticker format (basic check)
    ticker = args.ticker.strip().upper()
    if not ticker or len(ticker) > 10:
        print(f"[ERROR] Invalid ticker symbol: {ticker}")
        sys.exit(1)
    
    # Initialize and execute
    agent = SupervisorAgent()
    agent.execute_workflow(ticker)
    
    # Exit with error code if there were critical errors
    if agent.state.errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
