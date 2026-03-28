"""
PROMETHEUS v4.0 - LangGraph Orchestration Engine
Stateful, agentic workflow for financial analysis and portfolio optimization.

Architecture:
- Stateful Graph: AgentState maintains context across nodes
- Conditional Routing: Logic Gate decides workflow path
- Subprocess Isolation: Each node runs in clean environment
"""

import sys
import os
import json
import subprocess
from typing import Dict, List, Optional, Literal, TypedDict
from datetime import datetime
import time
import math
from pydantic import BaseModel, Field

# PROMETHEUS v4.1: Import UnifiedAuditor for Veto Gate logic
try:
    from core.unified_auditor import UnifiedAuditor
except ImportError:
    # Handle path issues if run from different context
    sys.path.append(os.path.join(os.path.dirname(__file__), 'core'))
    from unified_auditor import UnifiedAuditor

try:
    from core.portfolio_optimizer import PortfolioOptimizer
except ImportError:
    from portfolio_optimizer import PortfolioOptimizer

try:
    from core.unified_data_provider import UnifiedDataProvider
except ImportError:
    from unified_data_provider import UnifiedDataProvider

try:
    from langgraph.graph import StateGraph, END
    try:
        from langgraph.graph.message import add_messages
    except ImportError:
        # Fallback for different LangGraph versions
        def add_messages(left, right):
            return left + right
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    print("[WARNING] langgraph not available. Install with: pip install langgraph langchain")
    print("[WARNING] Falling back to basic workflow execution.")

# Import Gemini client for reasoning
try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("[WARNING] google-genai not available. Reasoning node will be disabled.")
    print("[WARNING] Install with: pip install google-genai")

# Import Tavily for web research
try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print("[WARNING] tavily-python not available. Research node will be disabled.")
    print("[WARNING] Install with: pip install tavily-python")

# Try to load dotenv for .env file support
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional


class AgentState(BaseModel):
    """
    State container for the PROMETHEUS v4.1 agent workflow using Pydantic.
    """
    ticker: str
    audit_results: dict = Field(default_factory=dict)
    risk_profile: str = 'UNKNOWN'  # 'LOW', 'MEDIUM', 'HIGH', 'UNKNOWN'
    optimization_status: str = 'PENDING'  # 'PENDING', 'COMPLETED', 'SKIPPED', 'FAILED'
    logs: list = Field(default_factory=list)  # List of log messages with timestamps
    verdict: str = 'UNKNOWN'  # 'APPROVED', 'REJECTED', 'SPECULATIVE', 'UNKNOWN'
    errors: list = Field(default_factory=list)  # List of error messages
    reasoning_report: str = ''  # AI-generated reasoning analysis
    artifacts: list = Field(default_factory=list)  # List of insights
    strategic_reasoning: str = ''  # Strategic reasoning paragraph from Gemini
    confidence_score: float = 0.5  # Confidence score (0.0 to 1.0) for the verdict
    research_data: str = ''  # Real-time web research data
    growth_anomaly_flag: bool = Field(default=False, description="Flags if asset failed Beneish but passed Layer 0 due to hyper-growth metrics.")


class PrometheusGraphEngine:
    """
    LangGraph-based orchestration engine for PROMETHEUS v4.0.
    
    Implements a stateful workflow:
    1. Audit Node: Forensic analysis of ticker
    2. Reasoning Node: AI-powered analysis using Gemini to identify blind spots
    3. Logic Gate Node: Decision making based on audit results and AI reasoning
    4. Optimize Node: Portfolio optimization (if approved)
    """
    
    def __init__(self):
        """Initialize the graph engine and build the workflow graph."""
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("langgraph is required. Install with: pip install langgraph langchain")
        
        self.paths = {
            'audit_script': os.path.join('PROMETHEUS_v4', 'core', 'unified_auditor.py'),
            'optimize_script': os.path.join('PROMETHEUS_v4', 'core', 'portfolio_optimizer.py'),
            'results_json': os.path.join('PROMETHEUS_v4', 'data', 'analysis_results.json'),
            'config_json': os.path.join('PROMETHEUS_v4', 'config', 'config.json')
        }
        
        # Initialize Gemini client for reasoning
        self.gemini_client = self._init_gemini_client()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _init_gemini_client(self):
        """
        Initialize Gemini client using google-genai v1.0.
        
        Returns:
            genai.Client configured for Gemini, or None if unavailable
        """
        if not GEMINI_AVAILABLE:
            return None
        
        # Try to get API key from environment or config
        api_key = os.getenv('GOOGLE_API_KEY')
        
        if not api_key:
            # Try loading from config.json
            try:
                config_path = self.paths['config_json']
                if os.path.exists(config_path):
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config = json.load(f)
                        # Check GOOGLE_API_KEY first (uppercase), then lowercase
                        api_key = config.get('GOOGLE_API_KEY') or config.get('google_api_key')
            except Exception as e:
                print(f"[WARNING] Failed to load config.json: {e}")
        
        if not api_key:
            print("[WARNING] GOOGLE_API_KEY not found in environment or config.json")
            print("[WARNING] Reasoning node will be disabled. Set GOOGLE_API_KEY in .env or config.json")
            return None
        
        try:
            # PROMETHEUS v4.1 FIX: Force the v1 API version to bypass beta routing traps 
            # and ensure Pay-as-you-go (Tier 1) billing recognition.
            routing_options = types.HttpOptions(api_version="v1")
            client = genai.Client(api_key=api_key, http_options=routing_options)
            print("[INFO] Gemini v4.1 client (v1 Stable Endpoint) initialized successfully.")
            return client
            
        except Exception as e:
            print(f"[ERROR] Failed to initialize Gemini client: {e}")
            return None
    
    def _log(self, state: AgentState, message: str, level: str = "INFO") -> None:
        """
        Add a log entry to the state with timestamp and level.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        if isinstance(state, dict):
            if 'logs' not in state:
                state['logs'] = []
            state['logs'].append(log_entry)
        else:
            state.logs.append(log_entry)
        try:
            print(log_entry)  # Also print to console
        except UnicodeEncodeError:
            print(log_entry.encode('ascii', 'replace').decode('ascii'))
    
    def _log_artifact(self, state: AgentState, artifact_type: str, content: str) -> None:
        """
        Log an Antigravity Artifact in structured format.
        """
        artifact = f"[ARTIFACT] {artifact_type}: {content}"
        state.artifacts.append(artifact)
        self._log(state, artifact, "ARTIFACT")
    
    def audit_node(self, state: AgentState) -> AgentState:
        """
        Node 1: Execute Forensic Audit (Veto Gate).
        
        Runs UnifiedAuditor natively and validates M-Score threshold.
        Updates state with audit results and risk profile.
        """
        ticker = state.ticker
        self._log(state, f"Initiating Forensic Audit for {ticker}...", "ACTION")
        
        try:
            # Native instantiation of UnifiedAuditor (Layer 1-4)
            auditor = UnifiedAuditor(portfolio_context=False)
            audit_result_obj = auditor.audit_ticker(ticker, growth_anomaly_flag=state.growth_anomaly_flag)
            
            # Convert AuditResult object to dict for state compatibility
            holding = {
                'ticker': audit_result_obj.ticker,
                'f_score': audit_result_obj.f_score,
                'm_score': audit_result_obj.m_score,
                'fraud_risk': audit_result_obj.fraud_risk,
                'verdict': audit_result_obj.verdict,
                'volatility_impact': audit_result_obj.volatility_impact,
                'margin_pct': audit_result_obj.margin_pct
            }
            
            state.audit_results = holding
            state.verdict = holding.get('verdict', 'UNKNOWN')
            state.risk_profile = self._extract_risk_profile(holding)
            
            # --- MECE VETO GATE (Node 1 Constraint) ---
            m_score = holding.get('m_score')
            threshold = -0.85 # Technology Threshold
            
            if m_score is not None and float(m_score) > threshold:
                if state.growth_anomaly_flag:
                    self._log(state, f"VETO OVERRIDE: M-Score {m_score:.2f} breaches threshold, but asset is ALLOWED via Growth Bypass.", "WARNING")
                else:
                    self._log(state, f"VETO GATE TRIGGERED: M-Score {m_score:.2f} breaches safety threshold ({threshold}).", "CRITICAL")
                    state.verdict = 'REJECTED'
                    state.optimization_status = 'SKIPPED'
            else:
                self._log(state, f"Audit complete. Verdict: {state.verdict}", "SUCCESS")
                
        except Exception as e:
            error_msg = f"Audit execution error: {e}"
            self._log(state, error_msg, "CRITICAL")
            state.errors.append(error_msg)
            state.audit_results = {}
            state.verdict = 'UNKNOWN'
        
        return state
    
    def research_node(self, state: AgentState) -> AgentState:
        """
        Node 2: Web Research.
        
        Uses Tavily to search for {ticker}'s latest 10-Q filings and AI compute revenue guidance.
        """
        ticker = state.ticker
        
        # Check if audit passed or if this ticker is a veto-gate failure
        if state.verdict == 'REJECTED':
            self._log(state, f"Veto Gate active. Skipping research for {ticker}.", "WARNING")
            return state
            
        self._log(state, f"Initiating Tavily web research for {ticker}...", "ACTION")
        
        if not TAVILY_AVAILABLE:
            self._log(state, "Tavily not available. Skipping research node.", "WARNING")
            state.research_data = "Research failed: tavily-python not installed."
            return state
            
        try:
            # Hardcoded Tavily API Key per instructions
            tavily_key = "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"
            tavily = TavilyClient(api_key=tavily_key)
            
            # Specialized search query
            search_query = f"{ticker} latest 10-Q filing AI compute revenue guidance"
            self._log(state, f"Searching Tavily for: {search_query}", "INFO")
            
            # Execute search
            response = tavily.search(query=search_query, search_depth="advanced", max_results=5)
            
            # Extract content from results
            results = response.get('results', [])
            if results:
                urls = [res.get('url') for res in results if res.get('url')]
                research_summary = "\n\n".join([f"Source: {res['url']}\nContent: {res['content']}" for res in results])
                state.research_data = research_summary
                
                # Persistent link logging for research verification
                try:
                    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    audit_file = os.path.join(root_dir, 'research_audit.txt')
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
                    with open(audit_file, 'a', encoding='utf-8') as f:
                        f.write(f"[{timestamp}] {ticker} Sources: {urls}\n")
                except Exception as log_exc:
                    self._log(state, f"Failed to log research links: {log_exc}", "WARNING")

                self._log(state, "Tavily web research completed successfully.", "SUCCESS")
                self._log_artifact(state, "RESEARCH_DATA", research_summary[:500] + "...")
            else:
                state.research_data = "No relevant Tavily search results found."
                self._log(state, "Tavily web research returned no results.", "WARNING")
                    
        except Exception as e:
            error_msg = f"Tavily research error: {e}"
            self._log(state, error_msg, "ERROR")
            state.research_data = f"Research error: {e}"
            
        return state
    
    def reasoning_node(self, state: AgentState) -> AgentState:
        """
        Node 3: AI Reasoning Layer - Antigravity Analysis using Gemini 1.5 Pro.
        
        Uses Gemini 1.5 Pro to analyze audit results and generate strategic reasoning.
        Identifies blind spots and provides structured artifacts with confidence scores.
        """
        # Safely extract state variables regardless of whether state is Pydantic BaseModel or dict
        is_dict = isinstance(state, dict)
        ticker = state.get('ticker') if is_dict else getattr(state, 'ticker', 'UNKNOWN')
        audit_results = state.get('audit_results', {}) if is_dict else getattr(state, 'audit_results', {})
        research_data = state.get('research_data', '') if is_dict else getattr(state, 'research_data', '')
        if not research_data:
            research_data = 'No supplemental research data available.'
            
        verdict = state.get('verdict') if is_dict else getattr(state, 'verdict', 'UNKNOWN')
        growth_anomaly_flag = state.get('growth_anomaly_flag', False) if is_dict else getattr(state, 'growth_anomaly_flag', False)
        
        # Skip if vetoed
        if verdict == 'REJECTED':
            return state

        self._log(state, f"Initiating AI Reasoning Analysis for {ticker}...", "ACTION")
        
        # Skip reasoning if Gemini is not available
        if not self.gemini_client:

            self._log(state, "Gemini client not available. Skipping reasoning layer.", "WARNING")
            state.reasoning_report = "Reasoning skipped: Gemini API not configured"
            state.strategic_reasoning = "Reasoning skipped: Gemini API not configured"
            state.confidence_score = 0.5
            return state
        
        # Extract and Strictly Cast key metrics for reasoning
        raw_m_score = audit_results.get('m_score')
        
        # STATE SYNC: Enforce float casting and handle None values before execution
        try:
            m_score = float(raw_m_score) if raw_m_score is not None else -0.95
        except (ValueError, TypeError):
            self._log(state, "Invalid M-Score format detected. Defaulting to -0.95 (Stress Test).", "WARNING")
            m_score = -0.95
            
        f_score = audit_results.get('f_score')
        fraud_risk = audit_results.get('fraud_risk', 'UNKNOWN')
        margin_pct = audit_results.get('margin_pct')
        
        try:
            # PROMETHEUS v4.1 - UNBIASED FORENSIC ARCHITECTURE (NON-LINEAR PENALTY)
            import math
            
            # --- DYNAMIC PROMPT INJECTION (Growth Bypass Context) ---
            growth_directive = ""
            if state.growth_anomaly_flag:
                growth_directive = (
                    "\nCRITICAL CONTEXT: This asset failed the standard Beneish M-Score for accounting manipulation "
                    "but was explicitly bypassed due to extreme hyper-growth metrics (>40% YoY Revenue). Your primary "
                    "objective is to cross-reference the SEC 10-Q/K filings (provided in the research context) to verify "
                    "if the inflated receivables and accruals are organic (e.g., massive order backlogs, scaling) or "
                    "malicious (e.g., channel stuffing, aggressive revenue recognition). Do not penalize the confidence "
                    "score solely for the high M-Score; focus purely on qualitative evidence of fraud in the filings.\n"
                )

            objective_directive = (
                "Role: PROMETHEUS_v4.1 Quantitative Forensic Auditor.\n"
                "Task: Evaluate financial data objectively without positive bias.\n"
                "Directive: Calculate a Baseline Confidence Score between 0.00 and 1.00.\n"
                "Revenue growth provides baseline structural valuation, but accounting anomalies (M-Score/F-Score) "
                "indicate fundamental data integrity risks. Weigh the empirical momentum against the probability of accounting manipulation."
                f"{growth_directive}"
            )
            
            user_prompt = f"""{objective_directive}

Evaluate the following inputs for {ticker} and determine the baseline confidence:
Input 1 (Audit Node): Beneish M-Score = {m_score}
Input 2 (Research Node): Verified Revenue / Guidance = {research_data}

REQUIRED OUTPUT FORMAT (JSON ONLY):
{{
  "strategic_reasoning": "string",
  "confidence_score": float,
  "logic_gate_open": boolean
}}"""

            # Execute via gemini-2.5-pro on forced v1 Stable Endpoint.
            # Parameters 'system_instruction' and 'response_mime_type' omitted due to v1 400 errors.
            response = self.gemini_client.models.generate_content(
                model='gemini-2.5-pro',
                contents=user_prompt,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            
            # Robust JSON extraction and parsing
            result_text = response.text.strip()
            
            # Extract JSON block if surrounded by markdown
            if "{" in result_text and "}" in result_text:
                json_start = result_text.find("{")
                json_end = result_text.rfind("}") + 1
                result_text = result_text[json_start:json_end]
                
            try:
                ai_eval = json.loads(result_text)
            except json.JSONDecodeError:
                # Fallback: if JSON fails, try to extract numbers manually
                self._log(state, "Failed to parse JSON response. Using regex recovery.", "WARNING")
                import re
                score_match = re.search(r'"confidence_score":\s*([0-9.]+)', result_text)
                confidence = float(score_match.group(1)) if score_match else 0.5
                reasoning_text = "Reasoning extracted via emergency recovery."
                ai_eval = {"strategic_reasoning": reasoning_text, "confidence_score": confidence}

            reasoning_text = ai_eval.get('strategic_reasoning', "Forensic synthesis complete.")
            confidence = float(ai_eval.get('confidence_score', 0.5))
            
            # --- PHASE 11: MECE VETO GATE ARCHITECTURE ---
            # Strictly cast m_score to float for safety
            m_score = float(m_score)
            
            if m_score > UnifiedAuditor.SAFE_THRESHOLD:
                # Bypassing Veto Penalty for Growth Anomaly
                if state.growth_anomaly_flag:
                    self._log(state, f"GROWTH BYPASS: Skipping Veto Penalty for M-Score ({m_score:.2f}) due to growth metadata.", "INFO")
                else:
                    self._log(state, f"CRITICAL ANOMALY: M-Score ({m_score:.2f}) breaches threshold ({UnifiedAuditor.SAFE_THRESHOLD}).", "WARNING")
                    
                    # --- OPENBB INSIDER FLOW CROSS-VERIFICATION ---
                    isi_ratio = 1.0  # Default to worst-case assumption if verification fails
                    try:
                        from openbb import obb
                        self._log(state, f"Initiating OpenBB Insider Flow Verification for {ticker}...", "ACTION")
                        
                        # Fetch trailing 180-day insider trading records
                        insider_data = obb.equity.ownership.insider_trading(symbol=ticker, limit=180).to_df()
                        
                        if not insider_data.empty:
                            # Normalize OpenBB transaction types to Acquired/Disposed
                            buy_mask = insider_data['transaction_type'].str.contains('Buy|Award|Grant|Purchase', case=False, na=False)
                            sell_mask = insider_data['transaction_type'].str.contains('Sell|Sale|Dispose', case=False, na=False)
                            
                            acquired = insider_data.loc[buy_mask, 'securities_transacted'].sum()
                            disposed = insider_data.loc[sell_mask, 'securities_transacted'].sum()
                            
                            epsilon = 1e-9
                            # PHASE 11 FIX: Correct ISI to reflect Bullish Sentiment (Accumulation)
                            isi_ratio = acquired / (acquired + disposed + epsilon)
                            self._log(state, f"Insider Sentiment Index (ISI) calculated: {isi_ratio:.4f}", "INFO")
                        else:
                            self._log(state, "No insider trading data found. Defaulting ISI to 0.0 (Zero Conviction).", "WARNING")
                            isi_ratio = 0.0
                            
                    except ImportError:
                        self._log(state, "OpenBB SDK not installed. Skipping cross-verification. Defaulting ISI to 0.0.", "WARNING")
                        isi_ratio = 0.0
                    except Exception as e:
                        self._log(state, f"OpenBB API Error: {e}. Defaulting ISI to 0.0.", "ERROR")
                        isi_ratio = 0.0

                    # --- CALCULATE PENALTY ---
                    lambda_decay = UnifiedAuditor.calculate_lambda_penalty(m_score, isi_ratio)
                    
                    if lambda_decay != 1.0:
                        self._log(state, f"Veto Gate Active: Lambda Decay set to {lambda_decay:.1f}", "WARNING")

                    distance = max(0, float(m_score) - UnifiedAuditor.SAFE_THRESHOLD)
                    penalty_multiplier = math.exp(-lambda_decay * (distance ** 2))
                    
                    original_confidence = confidence
                    confidence = original_confidence * penalty_multiplier
                    
                    penalty_pct = (1 - penalty_multiplier) * 100
                    self._log_artifact(state, "VETO_GATE_TRIGGERED", f"Exponential Penalty applied. Base confidence crushed by {penalty_pct:.2f}% (Multiplier: {penalty_multiplier:.4f}).")
                
                # Suppress the severe threat warning if growth bypass is active
                if m_score > UnifiedAuditor.FATAL_THRESHOLD and not state.get('growth_anomaly_flag', getattr(state, 'growth_anomaly_flag', False)):
                    self._log(state, f"SEVERE THREAT: M-Score ({m_score:.2f}) > {UnifiedAuditor.FATAL_THRESHOLD}. Absolute Hard Reject state activated.", "CRITICAL")
            
            # Update state variables
            if is_dict:
                state['reasoning_report'] = result_text
                state['strategic_reasoning'] = reasoning_text
                state['confidence_score'] = confidence
            else:
                state.reasoning_report = result_text
                state.strategic_reasoning = reasoning_text
                state.confidence_score = confidence
            
            # Log artifacts
            self._log_artifact(state, "REASONING_ENGINE", result_text)
            self._log(state, f"AI Reasoning Analysis Complete ({ticker}). Confidence: {confidence:.2f}", "SUCCESS")
            
            # Extract additional artifacts
            self._extract_artifacts_from_reasoning(state, result_text, audit_results)
            
        except Exception as e:
            error_msg = f"Forensic Reasoning Node Error: {e}"
            self._log(state, error_msg, "ERROR")
            self._log_artifact(state, "REASONING_ERROR", f"Unexpected error in v4.1 reasoning: {e}")
            state.errors.append(error_msg)
        
        return state
    
    def _parse_reasoning_response(self, reasoning_text: str) -> tuple[str, float]:
        """
        Parse the reasoning response to extract strategic reasoning and confidence score.
        
        Args:
            reasoning_text: Full reasoning response from Gemini
            
        Returns:
            Tuple of (strategic_reasoning: str, confidence_score: float)
        """
        strategic_reasoning = ""
        confidence_score = 0.5  # Default to neutral
        
        # Try to extract strategic reasoning
        if "Strategic Reasoning:" in reasoning_text:
            parts = reasoning_text.split("Strategic Reasoning:")
            if len(parts) > 1:
                strategic_part = parts[1].split("Confidence Score:")[0].strip()
                strategic_reasoning = strategic_part[:500]  # Limit to 500 chars
        elif "REASONING_ENGINE:" in reasoning_text:
            # Extract everything after REASONING_ENGINE:
            parts = reasoning_text.split("REASONING_ENGINE:")
            if len(parts) > 1:
                content = parts[1].strip()
                # Try to extract strategic reasoning
                if "Strategic Reasoning:" in content:
                    strategic_part = content.split("Strategic Reasoning:")[1].split("Confidence Score:")[0].strip()
                    strategic_reasoning = strategic_part[:500]
                else:
                    strategic_reasoning = content[:500]
        else:
            # Fallback: use first 500 chars of reasoning text
            strategic_reasoning = reasoning_text[:500]
        
        # Try to extract confidence score
        if "Confidence Score:" in reasoning_text:
            parts = reasoning_text.split("Confidence Score:")
            if len(parts) > 1:
                score_text = parts[1].strip().split()[0]  # Get first number
                try:
                    confidence_score = float(score_text)
                    # Clamp to 0.0-1.0 range
                    confidence_score = max(0.0, min(1.0, confidence_score))
                except ValueError:
                    pass  # Keep default if parsing fails
        
        return strategic_reasoning, confidence_score
    
    def _extract_artifacts_from_reasoning(self, state: AgentState, reasoning_text: str, audit_results: dict) -> None:
        """
        Extract structured artifacts from reasoning text.
        
        Args:
            state: Current agent state
            reasoning_text: AI-generated reasoning text
            audit_results: Audit results dictionary
        """
        ticker = state.get('ticker', 'UNKNOWN')
        m_score = audit_results.get('m_score')
        f_score = audit_results.get('f_score')
        
        # Generate risk analysis artifact
        if m_score is not None and f_score is not None:
            if m_score > -1.78 and f_score >= 7:
                risk_analysis = f"{ticker} has high M-Score ({m_score:.2f}) but valid F-Score ({f_score}), suggesting hyper-growth rather than manipulation."
                self._log_artifact(state, "RISK_ANALYSIS", risk_analysis)
        
        # Extract blind spots mentioned in reasoning
        if "blind spot" in reasoning_text.lower() or "risk" in reasoning_text.lower():
            # Try to extract the blind spot section
            lines = reasoning_text.split('\n')
            for line in lines:
                if any(keyword in line.lower() for keyword in ['blind spot', 'risk', 'concern', 'warning']):
                    if len(line.strip()) > 20:  # Filter out very short lines
                        self._log_artifact(state, "BLIND_SPOT", line.strip())
        
        # Generate recommendation artifact
        if "proceed" in reasoning_text.lower() or "optimization" in reasoning_text.lower():
            if "yes" in reasoning_text.lower() or "proceed" in reasoning_text.lower():
                self._log_artifact(state, "RECOMMENDATION", f"{ticker}: Proceed with optimization based on AI analysis")
            elif "caution" in reasoning_text.lower() or "careful" in reasoning_text.lower():
                self._log_artifact(state, "RECOMMENDATION", f"{ticker}: Proceed with caution - monitor closely")
            elif "no" in reasoning_text.lower() or "avoid" in reasoning_text.lower():
                self._log_artifact(state, "RECOMMENDATION", f"{ticker}: Consider avoiding or reducing position size")
    
    def _extract_risk_profile(self, audit_result: dict) -> str:
        """
        Extract risk profile from audit results.
        
        Args:
            audit_result: Dictionary with audit results
            
        Returns:
            Risk profile string: 'LOW', 'MEDIUM', 'HIGH', 'UNKNOWN'
        """
        volatility_impact = audit_result.get('volatility_impact', '')
        fraud_risk = audit_result.get('fraud_risk', '')
        
        if volatility_impact == 'EXCEEDS' or audit_result.get('m_score', 0) > -1.78:
            return 'HIGH'
        elif volatility_impact == 'WARNING' or fraud_risk == 'HYPER_GROWTH_WARNING':
            return 'MEDIUM'
        elif volatility_impact == 'SAFE' and fraud_risk == 'CLEAR':
            return 'LOW'
        else:
            return 'UNKNOWN'
    
    def logic_gate_node(self, state: AgentState) -> AgentState:
        """
        Node 3: Logic Gate - Decision Making (Enhanced with AI Reasoning and Confidence Scores).
        
        Analyzes audit results and AI reasoning to determine workflow path:
        - APPROVED: Proceed to optimization
        - REJECTED: End workflow
        
        Returns:
            Updated state with verdict decision
        """
        verdict = state.verdict
        # Skip if already rejected
        if verdict == 'REJECTED':
            return state

        fraud_risk = state.audit_results.get('fraud_risk', 'UNKNOWN')
        reasoning_report = state.reasoning_report
        confidence_score = state.confidence_score
        
        self._log(state, f"Logic Gate: Analyzing verdict '{verdict}', risk '{fraud_risk}', confidence {confidence_score:.2f}...", "DECISION")
        
        # STRICT LOGIC GATE IMPLEMENTATION (V4.1 Upgrade)
        if confidence_score < 0.60:
            self._log(state, f"⛔ LOGIC GATE CLOSED: Confidence threshold not met ({confidence_score:.2f}).", "DECISION")
            state.verdict = 'REJECTED'
            state.optimization_status = 'SKIPPED'
            self._log_artifact(state, "LOGIC_GATE_CLOSED", "Confidence threshold not met. Research data insufficient for speculative audit.")
            return state

        # LOGIC GATE: The 'Brain' decides
        if verdict == "HARD_REJECT":
            self._log(state, "⛔ LOGIC GATE CLOSED: Asset Rejected.", "DECISION")
            state.verdict = 'REJECTED'
            state.optimization_status = 'SKIPPED'
        elif verdict == "SPECULATIVE":
            # For SPECULATIVE cases, consider AI reasoning and confidence score
            if confidence_score < 0.5:
                self._log(state, f"⛔ LOGIC GATE CLOSED: Low AI confidence ({confidence_score:.2f}) for speculative asset. Rejecting.", "DECISION")
                state.verdict = 'REJECTED'
                state.optimization_status = 'SKIPPED'
            elif reasoning_report and ("caution" in reasoning_report.lower() or "careful" in reasoning_report.lower()):
                self._log(state, f"⚠️ LOGIC GATE OPEN (CAUTION): Speculative Asset with AI-recommended caution. Confidence: {confidence_score:.2f}", "DECISION")
                state.verdict = 'APPROVED'
                state.optimization_status = 'PENDING'
            else:
                self._log(state, f"⚠️ LOGIC GATE OPEN (CAUTION): Speculative Asset detected. Confidence: {confidence_score:.2f}", "DECISION")
                state.verdict = 'APPROVED'
                state.optimization_status = 'PENDING'
        elif verdict in ["STRATEGIC_BUY", "BUY", "STRATEGIC BUY"]:
            self._log(state, f"✅ LOGIC GATE OPEN: Asset Approved. Confidence: {confidence_score:.2f}", "DECISION")
            state.verdict = 'APPROVED'
            state.optimization_status = 'PENDING'
        else:
            # Unknown verdict
            if confidence_score < 0.5:
                self._log(state, f"⛔ LOGIC GATE CLOSED: Unknown verdict '{verdict}' with low AI confidence ({confidence_score:.2f}). Rejecting.", "DECISION")
                state.verdict = 'REJECTED'
                state.optimization_status = 'SKIPPED'
            else:
                self._log(state, f"✅ LOGIC GATE OPEN: Unknown verdict '{verdict}' with sufficient confidence ({confidence_score:.2f}).", "DECISION")
                state.verdict = 'APPROVED'
                state.optimization_status = 'PENDING'
        
        return state
    
    def should_optimize(self, state: AgentState) -> Literal["optimize", "end"]:
        """
        Conditional edge function for Logic Gate.
        
        Determines next step based on verdict:
        - APPROVED -> optimize
        - REJECTED -> end
        """
        if state.verdict == 'APPROVED':
            return "optimize"
        else:
            return "end"
    
    def optimize_node(self, state: AgentState) -> AgentState:
        """
        Node 4: Portfolio Optimization.
        
        Runs PortfolioOptimizer natively.
        """
        if state.verdict == 'REJECTED':
            return state

        self._log(state, "Initiating Portfolio Optimization (Native)...", "ACTION")
        state.optimization_status = 'PENDING'
        
        try:
            # Native instantiation and execution
            optimizer = PortfolioOptimizer()
            # Assuming optimize_hrp() is the main entry point
            # Since we are optimizing a single ticker's impact, we might need to adjust
            # but usually the optimizer runs for the whole portfolio.
            # Here we follow the original logic of running the script.
            optimizer.optimize_hrp()
            
            self._log(state, "Optimization Cycle Complete.", "SUCCESS")
            state.optimization_status = 'COMPLETED'
                
        except Exception as e:
            error_msg = f"Optimization error: {e}"
            self._log(state, error_msg, "CRITICAL")
            state.optimization_status = 'FAILED'
            state.errors.append(error_msg)
        
        return state
    
    def _build_graph(self) -> "StateGraph":
        """
        Build the LangGraph workflow graph.
        
        Deterministic Sequence:
        START -> audit_node -> (if pass) research_node -> reasoning_node -> logic_gate_node -> (if open) optimize_node -> END
        """
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("audit", self.audit_node)
        workflow.add_node("research", self.research_node)
        workflow.add_node("reasoning", self.reasoning_node)
        workflow.add_node("logic_gate", self.logic_gate_node)
        workflow.add_node("optimize", self.optimize_node)
        
        # Add edges
        workflow.set_entry_point("audit")
        
        # Veto Gate logic: Conditional edge after audit
        def after_audit_routing(state: AgentState) -> Literal["research", "end"]:
            if state.verdict == 'REJECTED':
                return "end"
            return "research"

        workflow.add_conditional_edges(
            "audit",
            after_audit_routing,
            {
                "research": "research",
                "end": END
            }
        )
        
        workflow.add_edge("research", "reasoning")
        workflow.add_edge("reasoning", "logic_gate")
        
        # Conditional edge from logic_gate
        workflow.add_conditional_edges(
            "logic_gate",
            self.should_optimize,
            {
                "optimize": "optimize",
                "end": END
            }
        )
        
        # Compile the graph
        return workflow.compile()
    
    def run(self, ticker: str) -> AgentState:
        """
        Execute the complete workflow for a ticker.
        """
        ticker = ticker.upper().strip()
        
        # --- LAYER 0: Pre-flight Gate ---
        dp = UnifiedDataProvider()
        passed, is_growth_anomaly = dp.pre_flight_gate(ticker)
        
        if not passed:
            # Rejected by Layer 0 Gate
            rejected_state = AgentState(
                ticker=ticker,
                verdict='REJECTED',
                logs=[f"[LAYER 0] {ticker} rejected by Pre-flight Gate. Analysis aborted."]
            )
            return rejected_state
            
        # Initialize state
        initial_state = AgentState(
            ticker=ticker,
            growth_anomaly_flag=is_growth_anomaly
        )
        
        self._log(initial_state, f"Starting V4.1 Pydantic Workflow for: {initial_state.ticker}", "START")
        if is_growth_anomaly:
            self._log(initial_state, "Growth Bypass Gate triggered: Asset passed despite high M-Score.", "WARNING")
        
        # Execute the graph
        try:
            final_state = self.graph.invoke(initial_state)
            self._log(final_state, "Workflow Finished Successfully.", "DONE")
            return final_state
        except Exception as e:
            error_msg = f"Graph execution failed: {e}"
            self._log(initial_state, error_msg, "CRITICAL")
            if isinstance(initial_state, dict):
                initial_state['errors'] = initial_state.get('errors', []) + [error_msg]
            else:
                initial_state.errors.append(error_msg)
            return initial_state


def main():
    """Standalone execution for testing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='PROMETHEUS v4.0 LangGraph Engine - Stateful Agentic Workflow'
    )
    parser.add_argument(
        'ticker',
        type=str,
        help='Ticker symbol to process (e.g., NVDA, AAPL)'
    )
    
    args = parser.parse_args()
    
    # Validate ticker
    ticker = args.ticker.strip().upper()
    if not ticker or len(ticker) > 10:
        print(f"[ERROR] Invalid ticker symbol: {ticker}")
        sys.exit(1)
    
    # Run the graph engine
    try:
        engine = PrometheusGraphEngine()
        final_state = engine.run(ticker)
        
        # Print summary
        print("\n" + "=" * 80)
        print("WORKFLOW SUMMARY")
        print("=" * 80)
        print(f"Ticker: {final_state['ticker']}")
        print(f"Verdict: {final_state['verdict']}")
        print(f"Risk Profile: {final_state['risk_profile']}")
        print(f"Optimization Status: {final_state['optimization_status']}")
        
        # Print strategic reasoning and confidence if available
        if final_state.get('strategic_reasoning'):
            print(f"\nStrategic Reasoning:")
            print(f"  {final_state['strategic_reasoning']}")
        
        if final_state.get('confidence_score') is not None:
            print(f"\nAI Confidence Score: {final_state['confidence_score']:.2f}")
        
        # Print full reasoning report if available
        if final_state.get('reasoning_report'):
            print(f"\nFull AI Reasoning Report:")
            print(f"  {final_state['reasoning_report'][:500]}...")
        
        # Print artifacts if available
        if final_state.get('artifacts'):
            print(f"\nAntigravity Artifacts ({len(final_state['artifacts'])}):")
            for artifact in final_state['artifacts']:
                print(f"  {artifact}")
        
        if final_state.get('errors'):
            print(f"\nErrors: {len(final_state['errors'])}")
            for error in final_state['errors']:
                print(f"  - {error}")
        
        # Exit with error code if there were critical errors
        if final_state.get('errors'):
            sys.exit(1)
            
    except ImportError as e:
        print(f"[CRITICAL] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[CRITICAL] Graph execution failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

