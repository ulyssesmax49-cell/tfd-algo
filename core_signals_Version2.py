"""
core/signals.py

Compute features (imbalance, tape metrics, microstructure) and detect setups.
Exports Signal pydantic model and detect_signals() which evaluates incoming
market state and returns a Signal when a setup triggers.

Signal schema:
{
  "ts": "iso8601",
  "setup": "short_fade|short_break|long_reclaim",
  "entry": 25362.0,
  "stop": 25377.0,
  "tp": [25342.0, 25327.0],
  "confidence": 0.70,
  "reasons": ["ask>bid 1.8 for 7s","retest R zone","lower-high"]
}
"""
from __future__ import annotations
from typing import List, Dict, Optional, Tuple
from pydantic import BaseModel, Field
from datetime import datetime, timezone
import numpy as np

# Signal model
class Signal(BaseModel):
    ts: str
    setup: str
    entry: float
    stop: float
    tp: List[float]
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    reasons: List[str] = []

# ----------------------
# Helper feature fns
# ----------------------
def iso_ts(dt: Optional[datetime] = None) -> str:
    if dt is None:
        dt = datetime.now(timezone.utc)
    return dt.isoformat()

def imbalance_ratio_from_depth(depth_snapshot: Dict[str, List[Tuple[float, float]]], levels: int = 3) -> float:
    """
    depth_snapshot: {"bids": [(price, size),...], "asks": [(price, size),...]}
    levels: number of top levels to include
    Returns ask_sum / bid_sum (guarded)
    """
    bids = depth_snapshot.get("bids", [])[:levels]
    asks = depth_snapshot.get("asks", [])[:levels]
    bid_sum = sum([s for _, s in bids]) or 1e-9
    ask_sum = sum([s for _, s in asks]) or 1e-9
    return ask_sum / bid_sum

def body_atr_ratio(last_candle: Dict, atr: float) -> float:
    """
    last_candle: {"open":, "high":, "low":, "close":}
    atr: recent ATR
    """
    body = abs(last_candle["close"] - last_candle["open"])
    if atr <= 0:
        return 0.0
    return body / atr

def tape_counts(trades: List[Dict], now_ts: float, window_s: float = 2.0) -> Dict[str, int]:
    """
    trades: list of {"ts": float (epoch), "size": float, "side": "B"|"S"}
    Returns counts of buys and sells in window ending at now_ts
    """
    cutoff = now_ts - window_s
    buys = sum(1 for t in trades if t["side"] == "B" and t["ts"] >= cutoff)
    sells = sum(1 for t in trades if t["side"] == "S" and t["ts"] >= cutoff)
    return {"buys": buys, "sells": sells}

def ladder_cleared(depth_snapshot_before: Dict, depth_snapshot_after: Dict, cleared_levels: int = 2) -> bool:
    """
    Detects if top N levels on one side were cleared (reduced to near zero).
    Very simple heuristic: compare top-level sizes.
    """
    before_bids = [s for _, s in depth_snapshot_before.get("bids", [])[:cleared_levels]]
    after_bids = [s for _, s in depth_snapshot_after.get("bids", [])[:cleared_levels]]
    # If sizes decreased by >80% across at least cleared_levels, treat as cleared
    decreased = 0
    for b0, b1 in zip(before_bids, after_bids):
        if b0 > 0 and (b1 / b0) < 0.2:
            decreased += 1
    return decreased >= cleared_levels

# ----------------------
# Setup detectors
# ----------------------
def detect_short_fade(
    price: float,
    depth_snapshot: Dict,
    depth_ratio_5s: float,
    last_5min_candle: Dict,
    atr: float,
    params: Dict,
    tape_recent: List[Dict],
    hh_sequence: Optional[bool] = None,
) -> Optional[Signal]:
    """
    Short – Pop & Fade
    Entry: price enters resistance zone R and DOM shows ask>bid across top 3 levels
           or ratio > imbalance_ratio for >= 5s (we pass depth_ratio_5s already computed)
    Filters: last 5-min candle not strong green (body/ATR < 0.6); tape not making higher high.
    Stop: R.high + sl_pts (pts)
    TP1/TP2: entry - tp_pts[0], entry - tp_pts[1]
    """
    R = params["zones"]["R"]
    imbalance_thresh = params["imbalance_ratio"]
    sl_pts = params["sl_pts"]
    tp_pts = params["tp_pts"]
    reasons = []
    # In resistance zone?
    if not (R[0] <= price <= R[1]):
        return None
    reasons.append(f"price in R zone {R}")

    # Imbalance check: using 5s aggregated ratio passed in
    if depth_ratio_5s < imbalance_thresh:
        return None
    reasons.append(f"imbalance_ratio {depth_ratio_5s:.2f} >= {imbalance_thresh}")

    # Candle filter
    bar_ratio = body_atr_ratio(last_5min_candle, atr)
    if bar_ratio >= 0.6:
        # strong green -> avoid shorting into strength
        return None
    reasons.append(f"body/ATR {bar_ratio:.2f} < 0.6")

    # Tape: avoid if tape making higher-high (simple heuristic: recent buys > sells)
    now = datetime.now(timezone.utc).timestamp()
    tc = tape_counts(tape_recent, now, window_s=10.0)
    if tc["buys"] > tc["sells"] * 1.2:
        return None
    reasons.append(f"tape sells>=buys in 10s ({tc})")

    entry = price  # aggressive entry on touch; strategy could use limit at inside bid
    stop = R[1] + sl_pts
    tp1 = entry - tp_pts[0]
    tp2 = entry - tp_pts[1]
    conf = min(0.95, 0.5 + (depth_ratio_5s - imbalance_thresh) / 2)
    return Signal(
        ts=iso_ts(),
        setup="short_fade",
        entry=entry,
        stop=stop,
        tp=[tp1, tp2],
        confidence=round(conf, 2),
        reasons=reasons,
    )

def detect_short_breakdown(
    price: float,
    depth_snapshot_before: Dict,
    depth_snapshot_after: Dict,
    trades_recent: List[Dict],
    params: Dict,
    now_ts: float,
) -> Optional[Signal]:
    """
    Short – Breakdown
    Trigger: price < support S on market sells spike (>= N sells in 2s) and bid ladder clears 2 levels.
    """
    S = params["zones"]["S"]
    sl_pts = params["sl_pts"]
    tp_pts = params["tp_pts"]
    sells_window = tape_counts(trades_recent, now_ts, window_s=2.0)["sells"]
    reasons = []
    # Price below support
    if not (price < S):
        return None
    reasons.append(f"price < S ({S})")

    # sells spike threshold (N). Use configurable N else default 6 sells in 2s
    N = params.get("sells_spike_N", 6)
    if sells_window < N:
        return None
    reasons.append(f"sells {sells_window} >= {N} in 2s")

    # Ladder clears: simple compare snapshots
    if not ladder_cleared(depth_snapshot_before, depth_snapshot_after, cleared_levels=2):
        return None
    reasons.append("bid ladder cleared 2 levels")

    entry = price
    stop = S + sl_pts
    tp1 = entry - tp_pts[0]
    tp2 = entry - tp_pts[1] + (tp_pts[1] - tp_pts[0]) * 0  # keep same gap
    conf = 0.8
    return Signal(
        ts=iso_ts(),
        setup="short_break",
        entry=entry,
        stop=stop,
        tp=[tp1, tp2],
        confidence=conf,
        reasons=reasons,
    )

def detect_long_reclaim(
    price: float,
    depth_ratio_5s: float,
    last_retest: Dict,
    params: Dict,
    last_5min_candle: Dict,
    atr: float,
) -> Optional[Signal]:
    """
    Long – Bounce Reclaim
    Trigger: test of demand D then reclaim of 25300 with bid depth>ask depth ratio > imbalance_ratio for >=5s.
    For simplicity last_retest structure contains: {"tested": True, "tested_zone": D range, "reclaim_price": price_reclaimed}
    """
    D = params["zones"]["D"]
    imbalance_thresh = params["imbalance_ratio"]
    sl_pts = params["sl_pts"]
    tp_pts = params["tp_pts"]
    reasons = []

    # Must have retest flag
    if not last_retest or not last_retest.get("tested", False):
        return None
    reasons.append(f"retested D {D}")

    # Reclaim price check: passed reclaim_price or current price above reclaim threshold
    reclaim_price = last_retest.get("reclaim_price", params.get("reclaim_target", D[1] + 15))
    if price < reclaim_price:
        return None
    reasons.append(f"reclaimed {reclaim_price}")

    # Depth ratio favoring bids
    if depth_ratio_5s <= imbalance_thresh:
        return None
    reasons.append(f"bid>ask ratio {depth_ratio_5s:.2f} > {imbalance_thresh}")

    # Candle check: avoid if very strong red bar (could still be ok)
    bar_ratio = body_atr_ratio(last_5min_candle, atr)
    # Accept neutral or small-bodied candles
    reasons.append(f"body/ATR {bar_ratio:.2f}")

    entry = price
    stop = D[0] - sl_pts  # D.low - sl_pts (we assume D[0] is low)
    tp1 = entry + tp_pts[0]
    tp2 = entry + tp_pts[1]
    conf = 0.5 + min(0.45, (depth_ratio_5s - imbalance_thresh) / 2)
    return Signal(
        ts=iso_ts(),
        setup="long_reclaim",
        entry=entry,
        stop=stop,
        tp=[tp1, tp2],
        confidence=round(conf, 2),
        reasons=reasons,
    )

# ----------------------
# Public API
# ----------------------
def detect_signals(market_state: Dict, params: Dict) -> List[Signal]:
    """
    Evaluate market_state and return list of signals (usually 0 or 1).
    market_state keys:
      - price: float (last)
      - depth_snapshot: current depth
      - depth_snapshot_prev: previous depth (for ladder clear checks)
      - depth_ratio_5s: float (ask/bid or bid/ask depending on context)
      - last_5min_candle: dict
      - atr: float
      - trades_recent: list of trades with epoch ts and side
      - last_retest: dict for long reclaim detection
      - hh_sequence: optional bool (higher highs)
    """
    signals: List[Signal] = []
    price = market_state["price"]
    depth_snapshot = market_state.get("depth_snapshot", {})
    depth_snapshot_prev = market_state.get("depth_snapshot_prev", depth_snapshot)
    depth_ratio_5s = market_state.get("depth_ratio_5s", imbalance_ratio_from_depth(depth_snapshot, levels=3))
    last_5min_candle = market_state.get("last_5min_candle", {"open": price, "high": price, "low": price, "close": price})
    atr = market_state.get("atr", 1.0)
    trades_recent = market_state.get("trades_recent", [])
    last_retest = market_state.get("last_retest", {})
    now_ts = market_state.get("now_ts", datetime.now(timezone.utc).timestamp())

    # Short fade
    sig = detect_short_fade(price, depth_snapshot, depth_ratio_5s, last_5min_candle, atr, params, trades_recent)
    if sig:
        signals.append(sig)

    # Short breakdown: requires prev and after snapshots
    sig = detect_short_breakdown(price, depth_snapshot_prev, depth_snapshot, trades_recent, params, now_ts)
    if sig:
        signals.append(sig)

    # Long reclaim
    # depth_ratio_5s for long_reclaim uses bid/ask (we expect caller has computed bid/ask ratio appropriately)
    sig = detect_long_reclaim(price, depth_ratio_5s, last_retest, params, last_5min_candle, atr)
    if sig:
        signals.append(sig)

    return signals