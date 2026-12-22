"""Realism parameters, the three pre-registered scenarios and the ladders (pre-registration section 1).  Nothing here is ever tuned on results."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

SEGMENTS = ("open", "regular", "last15", "overnight")
ORDERS = ("current", "stop_first", "target_first")
OPEN_LO, OPEN_HI = 570, 575          # ET minute of the bar: open window = 09:30..09:34 (minute < 575)
LAST15_LO, LAST15_HI = 945, 960      # 15:45..15:59
RTH_LO, RTH_HI = 570, 960


def uniform_spread(m: float) -> dict:
    return {s: float(m) for s in SEGMENTS}


@dataclass(frozen=True)
class Realism:
    """One realism setting.  The default is the BASE scenario: every adjustment OFF, K = 1 tick through (Round 52 T2, the current primary fill rule)."""

    name: str = "BASE"
    order: str = "current"                 # current | stop_first | target_first
    stop_ticks: float = 0.0                # stop-order slippage beyond the stop level (ticks), stops filled at the level only
    open_extra_ticks: float = 0.0          # extra stop slippage when the exit bar is in the open window (09:30..09:34)
    spread_mult: dict = field(default_factory=lambda: uniform_spread(1.0))     # per-segment multiplier of the one-tick spread assumption
    latency_s: float = 0.0                 # seconds
    k_entry: int = 1                       # limit entry fills only when price trades through by k ticks (0 = touch, Round 47)
    k_target: int = 1                      # limit target likewise (0 = touch)

    def __post_init__(self):
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        if self.stop_ticks < 0 or self.open_extra_ticks < 0 or self.latency_s < 0 or self.k_entry < 0 or self.k_target < 0:
            raise ValueError("realism parameters must be non-negative")

    def off(self) -> bool:
        """True when no PRICE adjustment is active (the layer then returns the engine's prices untouched)"""
        return (self.stop_ticks == 0.0 and self.open_extra_ticks == 0.0 and self.latency_s == 0.0
                and all(abs(v - 1.0) < 1e-15 for v in self.spread_mult.values()))

    def with_(self, **kw) -> "Realism":
        return replace(self, **kw)


BASE = Realism("BASE")
REALISTIC = Realism("REALISTIC", "stop_first", 1.0, 2.0, uniform_spread(1.5), 1.0, 1, 1)
STRESS = Realism("STRESS", "stop_first", 2.0, 4.0, uniform_spread(2.0), 3.0, 2, 2)
SCENARIOS = {"BASE": BASE, "REALISTIC": REALISTIC, "STRESS": STRESS}

#: one-factor-at-a-time ladders on top of BASE (pre-registration section 1)
LADDERS = {
    "order": [("current", dict(order="current")), ("stop_first", dict(order="stop_first")), ("target_first", dict(order="target_first"))],
    "stop_ticks": [(f"N={n}", dict(stop_ticks=float(n))) for n in (0, 1, 2, 4)],
    "spread": [(f"{m}x", dict(spread_mult=uniform_spread(m))) for m in (1.0, 1.5, 2.0, 3.0)],
    "latency": [(f"D={d}s", dict(latency_s=float(d))) for d in (0, 1, 3, 5)],
    "limit_K": [(f"K={k}", dict(k_entry=k, k_target=k)) for k in (1, 2, 3)],
}
WIDE_EDGES = {"open": 2.0, "regular": 1.0, "last15": 1.5, "overnight": 2.0}      # reported sensitivity on BASE

#: Monte Carlo distributions (pre-registration section 1(6))
MC_DRAWS = 2000
MC_STOP = (np.array([0.0, 1.0, 2.0, 4.0]), np.array([0.20, 0.35, 0.30, 0.15]))
MC_OPEN = (np.array([0.0, 2.0, 4.0]), np.array([0.25, 0.50, 0.25]))
MC_SPREAD = (np.array([1.0, 1.5, 2.0, 3.0]), np.array([0.25, 0.40, 0.25, 0.10]))
MC_LAT = (np.array([0.0, 1.0, 3.0, 5.0]), np.array([0.20, 0.40, 0.30, 0.10]))


def segment_of(minute) -> np.ndarray:
    """segment code (index into SEGMENTS) of the ET minute-of-day of a bar"""
    m = np.asarray(minute)
    out = np.full(m.shape, 3, dtype=np.int8)                       # overnight
    out[(m >= RTH_LO) & (m < RTH_HI)] = 1                          # regular
    out[(m >= OPEN_LO) & (m < OPEN_HI)] = 0                        # open
    out[(m >= LAST15_LO) & (m < LAST15_HI)] = 2                    # last15
    return out
