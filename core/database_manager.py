#!/usr/bin/env python3
"""
Database Manager - SQLite-based persistence layer
Replaces fragile JSON files with ACID-compliant database storage.

Features:
- ACID compliance for data integrity
- Connection pooling and transaction management
- Migration from JSON to SQLite
- Thread-safe operations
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

import sqlite3
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from contextlib import contextmanager
import threading


class DatabaseManager:
    """
    Database Manager for financial system data persistence.
    Uses SQLite with proper connection management and ACID compliance.
    """
    
    _instance = None
    _lock = threading.Lock()

    @staticmethod
    def _resolve_db_path(db_path: Optional[str]) -> str:
        """
        Resolve DB path in a way that works for both v3.x (repo-root execution)
        and v4.0 (PROMETHEUS_v4/* layout).

        Resolution order:
        1) Explicit argument
        2) PROMETHEUS_DB_PATH env var
        3) finance_system.db in current working directory (only if it already exists)
        4) PROMETHEUS_v4/data/finance_system.db (relative to this file)
        """
        if db_path:
            return db_path

        env_path = os.getenv("PROMETHEUS_DB_PATH")
        if env_path:
            return env_path

        cwd_candidate = os.path.abspath("finance_system.db")
        if os.path.exists(cwd_candidate):
            return cwd_candidate

        here = os.path.dirname(__file__)
        v4_candidate = os.path.abspath(os.path.join(here, "..", "data", "finance_system.db"))
        return v4_candidate
    
    def __new__(cls, db_path: Optional[str] = None):
        """Singleton pattern with thread safety."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(DatabaseManager, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: Optional[str] = None):
        """Initialize database manager and create tables if needed."""
        if self._initialized:
            return

        self.db_path = self._resolve_db_path(db_path)
        self._local = threading.local()
        self._initialize_tables()
        self._initialized = True
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection."""
        if not hasattr(self._local, 'connection') or self._local.connection is None:
            self._local.connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                timeout=30.0  # 30 second timeout for locks
            )
            self._local.connection.row_factory = sqlite3.Row  # Enable dict-like access
            # Enable foreign keys and WAL mode for better concurrency
            self._local.connection.execute("PRAGMA foreign_keys = ON")
            self._local.connection.execute("PRAGMA journal_mode = WAL")
        return self._local.connection
    
    @contextmanager
    def _transaction(self):
        """Context manager for database transactions (ACID compliance)."""
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
    
    def _initialize_tables(self):
        """Create database tables if they don't exist."""
        with self._transaction() as conn:
            # Portfolio table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio (
                    ticker TEXT PRIMARY KEY,
                    quantity REAL NOT NULL DEFAULT 0,
                    avg_price REAL DEFAULT 0,
                    currency TEXT DEFAULT 'USD',
                    role TEXT,
                    sector TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Market data table (replaces market_data_history.json)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS market_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    volume INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, date)
                )
            """)
            
            # Create index for fast lookups
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_market_data_ticker_date 
                ON market_data(ticker, date)
            """)
            
            # Fundamentals cache table (replaces fundamentals_real_data.json)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fundamentals (
                    ticker TEXT NOT NULL,
                    report_date TEXT NOT NULL,
                    m_score REAL,
                    f_score INTEGER,
                    financial_data_json TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (ticker, report_date)
                )
            """)
            
            # Audit logs table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ticker TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT,
                    metadata TEXT
                )
            """)
            
            # Create index for audit logs
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_audit_logs_ticker_timestamp 
                ON audit_logs(ticker, timestamp)
            """)
            
            # Sector metrics table (for Z-Score calculations)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sector_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    report_date TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(ticker, metric_name, report_date)
                )
            """)
            
            # Create index for fast sector metric lookups
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_sector_metrics_sector_metric 
                ON sector_metrics(sector, metric_name, report_date)
            """)
    
    # ==================== Portfolio Methods ====================
    
    def upsert_portfolio_position(
        self, 
        ticker: str, 
        quantity: float, 
        sector: Optional[str] = None,
        avg_price: Optional[float] = None,
        currency: str = "USD",
        role: Optional[str] = None
    ):
        """
        Insert or update a portfolio position.
        
        Args:
            ticker: Stock ticker symbol
            quantity: Number of shares
            sector: Sector classification (optional)
            avg_price: Average purchase price (optional)
            currency: Currency code (default: USD)
            role: Position role (e.g., 'core', 'satellite')
        """
        with self._transaction() as conn:
            conn.execute("""
                INSERT INTO portfolio (ticker, quantity, sector, avg_price, currency, role, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(ticker) DO UPDATE SET
                    quantity = excluded.quantity,
                    sector = COALESCE(excluded.sector, sector),
                    avg_price = COALESCE(excluded.avg_price, avg_price),
                    currency = COALESCE(excluded.currency, currency),
                    role = COALESCE(excluded.role, role),
                    last_updated = CURRENT_TIMESTAMP
            """, (ticker, quantity, sector, avg_price, currency, role))
    
    def get_portfolio(self) -> List[Dict[str, Any]]:
        """
        Get all portfolio positions.
        
        Returns:
            List of dictionaries with portfolio position data
        """
        conn = self._get_connection()
        cursor = conn.execute("""
            SELECT ticker, quantity, avg_price, currency, role, sector, last_updated
            FROM portfolio
            ORDER BY ticker
        """)
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_portfolio_dict(self) -> Dict[str, Any]:
        """
        Get portfolio as dictionary format (compatible with existing code).
        
        Returns:
            Dictionary with 'cash' and 'holdings' keys
        """
        holdings = self.get_portfolio()
        # Convert to format compatible with existing portfolio.json structure
        holdings_list = [
            {
                "ticker": h["ticker"],
                "quantity": h["quantity"],
                "avg_price": h["avg_price"] or 0.0,
                "currency": h["currency"] or "USD",
                "role": h["role"]
            }
            for h in holdings
            if h.get("role")  # Only include if role is set
        ]
        
        # Get cash from a separate table or default
        # For now, return 0.0 as default (can be extended)
        return {
            "cash": 0.0,  # TODO: Add cash tracking table
            "holdings": holdings_list
        }
    
    def delete_portfolio_position(self, ticker: str):
        """Delete a portfolio position."""
        with self._transaction() as conn:
            conn.execute("DELETE FROM portfolio WHERE ticker = ?", (ticker,))
    
    # ==================== Market Data Methods ====================
    
    def log_market_data(self, ticker: str, price: float, date: str, volume: Optional[int] = None):
        """
        Log market data for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            price: Close price
            date: Date in YYYY-MM-DD format
            volume: Trading volume (optional)
        """
        with self._transaction() as conn:
            conn.execute("""
                INSERT INTO market_data (ticker, date, close_price, volume)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    close_price = excluded.close_price,
                    volume = COALESCE(excluded.volume, volume)
            """, (ticker, date, price, volume))
    
    def get_latest_price(self, ticker: str) -> Optional[float]:
        """
        Get the latest price for a ticker.
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Latest close price or None if not found
        """
        conn = self._get_connection()
        cursor = conn.execute("""
            SELECT close_price
            FROM market_data
            WHERE ticker = ?
            ORDER BY date DESC
            LIMIT 1
        """, (ticker,))
        
        row = cursor.fetchone()
        return row[0] if row else None
    
    def get_market_data_history(self, ticker: Optional[str] = None) -> Dict[str, Dict[str, float]]:
        """
        Get market data history (compatible with market_data_history.json format).
        
        Args:
            ticker: Optional ticker to filter by (if None, returns all)
        
        Returns:
            Dictionary with format {date: {ticker: price}}
        """
        conn = self._get_connection()
        
        if ticker:
            cursor = conn.execute("""
                SELECT date, ticker, close_price
                FROM market_data
                WHERE ticker = ?
                ORDER BY date
            """, (ticker,))
        else:
            cursor = conn.execute("""
                SELECT date, ticker, close_price
                FROM market_data
                ORDER BY date, ticker
            """)
        
        result = {}
        for row in cursor.fetchall():
            date = row["date"]
            ticker_symbol = row["ticker"]
            price = row["close_price"]
            
            if date not in result:
                result[date] = {}
            result[date][ticker_symbol] = price
        
        return result
    
    # ==================== Fundamentals Methods ====================
    
    def cache_fundamentals(
        self,
        ticker: str,
        report_date: str,
        financial_data: Dict[str, Any],
        m_score: Optional[float] = None,
        f_score: Optional[int] = None
    ):
        """
        Cache fundamental data for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            report_date: Report date (e.g., "2024-01-01")
            financial_data: Dictionary with financial data (will be JSON-encoded)
            m_score: Beneish M-Score (optional)
            f_score: Piotroski F-Score (optional)
        """
        with self._transaction() as conn:
            conn.execute("""
                INSERT INTO fundamentals (ticker, report_date, m_score, f_score, financial_data_json, last_updated)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(ticker, report_date) DO UPDATE SET
                    m_score = COALESCE(excluded.m_score, m_score),
                    f_score = COALESCE(excluded.f_score, f_score),
                    financial_data_json = excluded.financial_data_json,
                    last_updated = CURRENT_TIMESTAMP
            """, (ticker, report_date, m_score, f_score, json.dumps(financial_data, default=str)))
    
    def get_fundamentals(self, ticker: str, report_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get cached fundamental data for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            report_date: Optional report date (if None, returns latest)
        
        Returns:
            Dictionary with financial data or None if not found
        """
        conn = self._get_connection()
        
        if report_date:
            cursor = conn.execute("""
                SELECT financial_data_json
                FROM fundamentals
                WHERE ticker = ? AND report_date = ?
            """, (ticker, report_date))
        else:
            cursor = conn.execute("""
                SELECT financial_data_json
                FROM fundamentals
                WHERE ticker = ?
                ORDER BY report_date DESC
                LIMIT 1
            """, (ticker,))
        
        row = cursor.fetchone()
        if row:
            return json.loads(row["financial_data_json"])
        return None
    
    # ==================== Sector Metrics Methods ====================
    
    def store_sector_metric(
        self,
        ticker: str,
        sector: str,
        metric_name: str,
        metric_value: float,
        report_date: str
    ):
        """
        Store a sector metric (e.g., PE, EV/EBITDA) for Z-Score calculations.
        
        Args:
            ticker: Stock ticker symbol
            sector: Sector classification
            metric_name: Name of the metric (e.g., 'pe', 'ev_ebitda')
            metric_value: Value of the metric
            report_date: Report date in YYYY-MM-DD format
        """
        with self._transaction() as conn:
            conn.execute("""
                INSERT INTO sector_metrics (ticker, sector, metric_name, metric_value, report_date)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticker, metric_name, report_date) DO UPDATE SET
                    metric_value = excluded.metric_value,
                    sector = excluded.sector
            """, (ticker, sector, metric_name, metric_value, report_date))
    
    def get_sector_metrics(
        self,
        sector: str,
        metric_name: str,
        min_date: Optional[str] = None,
        max_date: Optional[str] = None
    ) -> List[float]:
        """
        Get all metric values for a sector (for Z-Score calculations).
        
        Args:
            sector: Sector classification
            metric_name: Name of the metric (e.g., 'pe', 'ev_ebitda')
            min_date: Optional minimum date filter (YYYY-MM-DD)
            max_date: Optional maximum date filter (YYYY-MM-DD)
        
        Returns:
            List of metric values for the sector
        """
        conn = self._get_connection()
        
        query = """
            SELECT metric_value
            FROM sector_metrics
            WHERE sector = ? AND metric_name = ?
        """
        params = [sector, metric_name]
        
        if min_date:
            query += " AND report_date >= ?"
            params.append(min_date)
        
        if max_date:
            query += " AND report_date <= ?"
            params.append(max_date)
        
        query += " ORDER BY report_date DESC"
        
        cursor = conn.execute(query, params)
        return [row["metric_value"] for row in cursor.fetchall() if row["metric_value"] is not None]
    
    # ==================== Audit Log Methods ====================
    
    def log_audit_event(
        self,
        ticker: str,
        action: str,
        reason: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log an audit event.
        
        Args:
            ticker: Stock ticker symbol
            action: Action type (e.g., 'BUY', 'SELL', 'REJECT', 'HARD_REJECT')
            reason: Reason for the action
            metadata: Additional metadata (will be JSON-encoded)
        """
        with self._transaction() as conn:
            metadata_json = json.dumps(metadata, default=str) if metadata else None
            conn.execute("""
                INSERT INTO audit_logs (ticker, action, reason, metadata)
                VALUES (?, ?, ?, ?)
            """, (ticker, action, reason, metadata_json))
    
    def get_audit_logs(
        self,
        ticker: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get audit logs with optional filtering.
        
        Args:
            ticker: Optional ticker to filter by
            action: Optional action type to filter by
            limit: Maximum number of records to return
        
        Returns:
            List of audit log dictionaries
        """
        conn = self._get_connection()
        
        query = "SELECT * FROM audit_logs WHERE 1=1"
        params = []
        
        if ticker:
            query += " AND ticker = ?"
            params.append(ticker)
        
        if action:
            query += " AND action = ?"
            params.append(action)
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor = conn.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]
    
    # ==================== Migration Methods ====================
    
    def migrate_json_to_db(self):
        """
        One-off migration: Import data from JSON files to database.
        Backs up original JSON files after successful migration.
        """
        print("[MIGRATION] Starting JSON to SQLite migration...")
        
        # Migrate portfolio.json
        portfolio_file = "portfolio.json"
        if os.path.exists(portfolio_file):
            try:
                with open(portfolio_file, 'r') as f:
                    portfolio_data = json.load(f)
                
                holdings = portfolio_data.get("holdings", [])
                for holding in holdings:
                    self.upsert_portfolio_position(
                        ticker=holding.get("ticker"),
                        quantity=holding.get("quantity", 0),
                        avg_price=holding.get("avg_price"),
                        currency=holding.get("currency", "USD"),
                        role=holding.get("role")
                    )
                
                # Backup original file
                backup_file = f"{portfolio_file}.bak"
                if not os.path.exists(backup_file):
                    os.rename(portfolio_file, backup_file)
                    print(f"[MIGRATION] Migrated {len(holdings)} portfolio positions. Backed up to {backup_file}")
                else:
                    print(f"[MIGRATION] Portfolio already migrated (backup exists)")
            except Exception as e:
                print(f"[MIGRATION ERROR] Failed to migrate portfolio.json: {e}")
        
        # Migrate market_data_history.json
        market_data_file = "market_data_history.json"
        if os.path.exists(market_data_file):
            try:
                with open(market_data_file, 'r') as f:
                    market_data = json.load(f)
                
                count = 0
                for date, ticker_prices in market_data.items():
                    for ticker, price in ticker_prices.items():
                        self.log_market_data(ticker, price, date)
                        count += 1
                
                # Backup original file
                backup_file = f"{market_data_file}.bak"
                if not os.path.exists(backup_file):
                    os.rename(market_data_file, backup_file)
                    print(f"[MIGRATION] Migrated {count} market data points. Backed up to {backup_file}")
                else:
                    print(f"[MIGRATION] Market data already migrated (backup exists)")
            except Exception as e:
                print(f"[MIGRATION ERROR] Failed to migrate market_data_history.json: {e}")
        
        # Migrate fundamentals_real_data.json (if exists)
        fundamentals_file = "fundamentals_real_data.json"
        if os.path.exists(fundamentals_file):
            try:
                with open(fundamentals_file, 'r') as f:
                    fundamentals_data = json.load(f)
                
                count = 0
                for ticker, data in fundamentals_data.items():
                    # Use current date as report_date if not available
                    report_date = datetime.now().strftime("%Y-%m-%d")
                    
                    # Extract m_score and f_score if available
                    m_score = None
                    f_score = None
                    if isinstance(data, dict):
                        beneish_data = data.get("beneish_m_score", {})
                        if beneish_data:
                            # Try to extract from nested structure
                            pass  # Will be stored in JSON
                    
                    self.cache_fundamentals(ticker, report_date, data, m_score, f_score)
                    count += 1
                
                # Backup original file
                backup_file = f"{fundamentals_file}.bak"
                if not os.path.exists(backup_file):
                    os.rename(fundamentals_file, backup_file)
                    print(f"[MIGRATION] Migrated {count} fundamental records. Backed up to {backup_file}")
                else:
                    print(f"[MIGRATION] Fundamentals already migrated (backup exists)")
            except Exception as e:
                print(f"[MIGRATION ERROR] Failed to migrate fundamentals_real_data.json: {e}")
        
        print("[MIGRATION] Migration complete!")
    
    def close(self):
        """Close database connection (cleanup)."""
        if hasattr(self._local, 'connection') and self._local.connection:
            self._local.connection.close()
            self._local.connection = None


# Convenience function for migration
def migrate_json_to_db():
    """Standalone migration function."""
    db = DatabaseManager()
    db.migrate_json_to_db()


if __name__ == "__main__":
    # Run migration if executed directly
    migrate_json_to_db()

