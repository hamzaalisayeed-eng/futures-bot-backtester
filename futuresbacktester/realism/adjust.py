"""Price adjustments of the realism layer (pre-registration section 1, items 2-4): stop-order slippage, spread by time of day and latency, applied to the
entry and exit fill prices of a trade record.  Vectorised; with every adjustment OFF the prices come back UNTOUCHED (no arithmetic is done), so the gross return
recomputed from them is bit-identical to the engine's.

Record fields (numpy arrays, one entry per trade):
  side (+1/-1), ep, xp (adjusted-scale fill prices), fb / xb (entry / exit bar index), why_stop (bool: the exit is a stop order), gap (bool: stop filled as a gap at the open),
  ekind / xkind: fill type of each side, one of  "limit" (resting limit: no latency), "mkt_open" (market order at a bar open), "mkt_close" (market on close: no latency), "stop" (stop order).
Bar arrays: o, h, l, c, minute (ET minute-of-day of each bar)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from futuresbacktester.realism.params import Realism, SEGMENTS, segment_of

K_LIMIT, K_MKT_OPEN, K_MKT_CLOSE, K_STOP = 0, 1, 2, 3
KIND_CODE = {"limit": K_LIMIT, "mkt_open": K_MKT_OPEN, "mkt_close": K_MKT_CLOSE, "stop": K_STOP}


@dataclass
class Rec:
    side: np.ndarray
    ep: np.ndarray
    xp: np.ndarray
    fb: np.ndarray
    xb: np.ndarray
    ekind: np.ndarray          # int codes (KIND_CODE)
    xkind: np.ndarray
    gap: np.ndarray            # stop filled at the open (gap)

    def __len__(self):
        return len(self.side)


def adjust_prices(rec: Rec, bars, tick: float, rz: Realism):
    """-> (ep_adj, xp_adj, parts).  ``parts`` holds the per-trade adverse price moves of each component (price units) for the diagnostics."""
    n = len(rec)
    z = np.zeros(n)
    parts = {"spread_entry": z, "spread_exit": z, "stop_slip": z, "lat_entry": z, "lat_exit": z}
    if n == 0 or rz.off():
        return rec.ep.copy(), rec.xp.copy(), parts
    side = rec.side.astype(float)
    # ---- spread: an adverse half tick x (m - 1) on every fill
    mult = np.array([rz.spread_mult[s] for s in SEGMENTS], float)
    seg_e = segment_of(bars.minute[rec.fb]); seg_x = segment_of(bars.minute[rec.xb])
    sp_e = 0.5 * tick * (mult[seg_e] - 1.0)
    sp_x = 0.5 * tick * (mult[seg_x] - 1.0)
    # ---- stop slippage: stops filled at the level only (a gap fill is already an open price)
    is_stop = (rec.xkind == K_STOP) & ~rec.gap
    open_x = seg_x == 0
    st = np.where(is_stop, (rz.stop_ticks + np.where(open_x, rz.open_extra_ticks, 0.0)) * tick, 0.0)
    # ---- latency: market fills at an open, and stop exits: adverse move of D/60 of the way to the bar's adverse extreme
    f = rz.latency_s / 60.0
    lat_e = np.zeros(n); lat_x = np.zeros(n)
    if f > 0.0:
        me = rec.ekind == K_MKT_OPEN
        # a buy (side > 0) suffers upward, a sell downward
        adv_e = np.where(side > 0, np.maximum(bars.h[rec.fb] - rec.ep, 0.0), np.maximum(rec.ep - bars.l[rec.fb], 0.0))
        lat_e = np.where(me, f * adv_e, 0.0)
        mx = (rec.xkind == K_MKT_OPEN) | (rec.xkind == K_STOP)          # a gap fill is a market fill at the open: latency runs from the open
        # exit of a long is a sell (extreme = bar low), exit of a short is a buy (extreme = bar high)
        adv_x = np.where(side > 0, np.maximum(rec.xp - bars.l[rec.xb], 0.0), np.maximum(bars.h[rec.xb] - rec.xp, 0.0))
        lat_x = np.where(mx, f * adv_x, 0.0)
    ep_adj = rec.ep + side * (sp_e + lat_e)                # a buyer pays more, a short seller receives less
    xp_adj = rec.xp - side * (sp_x + st + lat_x)           # a long seller receives less, a short buyer pays more
    parts = {"spread_entry": sp_e, "spread_exit": sp_x, "stop_slip": st, "lat_entry": lat_e, "lat_exit": lat_x}
    return ep_adj, xp_adj, parts


def gross_from(side, ep, xp):
    """the research engines' gross return: side * (xp / ep - 1)"""
    return side * (xp / ep - 1.0)
