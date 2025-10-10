"""
core/risk.py

Risk management: position sizing, daily PnL tracking, stop/TP sizing, expiration/timeouts, and order sizing.
Functions are pure where possible; stateful manager provided for runtime tracking.
"""
from __future__ import annotations
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
from datetime import datetime, timezone, timedelta
import math

class RiskConfig(BaseModel):
    symbol: str
    tick_value: float  # $ per tick
    entry_sizes: List[int]
    max_pos: int
    max_risk_pts_per_contract: float
    daily_stop_usd: float
    daily_target_usd: float
    sl_pts: float
    tp_pts: List[float]
    trail_pts: float
    max_hold_sec: int

class RiskManager:
    """
    Stateful manager for tracking daily PnL, open positions, lockouts, and position sizing.
    Side effects (orders) must be executed by adapter. This class only computes and enforces.
    """
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.daily_pnl = 0.0
        self.open_trades: List[Dict] = []  # simple list of open trades
        self.locked_out = False
        self.day_open = datetime.now(timezone.utc).date()

    def _roll_if_new_day(self):
        today = datetime.now(timezone.utc).date()
        if today != self.day_open:
            self.day_open = today
            self.daily_pnl = 0.0
            self.locked_out = False
            self.open_trades = []

    def record_fill(self, pnl: float):
        """
        Called by runner/adapter when a trade is closed or PnL realized.
        """
        self._roll_if_new_day()
        self.daily_pnl += pnl
        # Check lockouts
        if self.daily_pnl <= self.cfg.daily_stop_usd:
            self.locked_out = True
        if self.daily_pnl >= self.cfg.daily_target_usd:
            self.locked_out = True

    def can_enter(self) -> bool:
        self._roll_if_new_day()
        if self.locked_out:
            return False
        if len(self.open_trades) >= self.cfg.max_pos:
            return False
        return True

    def choose_size(self, entry_price: float, stop_price: float) -> int:
        """
        Choose number of contracts given max risk per trade in pts.
        Risk per contract (USD) = abs(entry-stop) * tick_value
        Limit size in entry_sizes and max_pos leftover.
        """
        risk_pts = abs(entry_price - stop_price)
        if risk_pts <= 0:
            return 0
        risk_per_contract_usd = risk_pts * self.cfg.tick_value
        max_contracts_by_risk = int(self.cfg.max_risk_pts_per_contract * self.cfg.tick_value and (self.cfg.max_risk_pts_per_contract * self.cfg.tick_value) / max(risk_per_contract_usd, 1e-9))
        # However config uses max_risk_pts_per_contract in pts (e.g., 15 pts). We'll compute from pts:
        max_contracts = int((self.cfg.max_risk_pts_per_contract) / max(risk_pts, 1e-9))
        # Respect allowed sizes
        allowed = [s for s in sorted(self.cfg.entry_sizes) if s <= max_contracts]
        if not allowed:
            # fallback to smallest
            return self.cfg.entry_sizes[0]
        # Also respect remaining max_pos capacity
        remaining_capacity = self.cfg.max_pos - len(self.open_trades)
        chosen = min(allowed[-1], remaining_capacity)
        return max(0, chosen)

    def open_trade(self, trade: Dict):
        """
        Register an open trade: trade contains symbol, qty, entry, stop, tp, ts, side
        """
        self.open_trades.append(trade)

    def close_trade(self, trade_id: str, pnl: float):
        """
        Remove trade and record pnl.
        """
        before = len(self.open_trades)
        self.open_trades = [t for t in self.open_trades if t.get("id") != trade_id]
        self.record_fill(pnl)
        return before - len(self.open_trades)

    def should_flatten_on_time(self, open_ts: float) -> bool:
        """
        If a trade has exceeded max_hold_sec, it should be flattened.
        """
        age = datetime.now(timezone.utc).timestamp() - open_ts
        return age >= self.cfg.max_hold_sec

    def enforce_daily_lockouts(self) -> bool:
        self._roll_if_new_day()
        return self.locked_out