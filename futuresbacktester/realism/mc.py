"""Monte Carlo random stress (pre-registration section 1, item 6): per trade randomised stop slippage, open-window extra ticks, spread multiplier and latency drawn from the pre-set ladder
distributions; trade order shuffled by whole calendar months (permutation) or months resampled with replacement (confidence band of the edge).  Seeds from crc32 of the tag: reproducible."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from futuresbacktester.realism import params as P
from futuresbacktester.realism.adjust import K_MKT_OPEN, K_STOP, Rec, segment_of


@dataclass
class Units:
    """per-trade quantities that do not depend on the random draw"""
    side: np.ndarray
    ep: np.ndarray
    xp: np.ndarray
    stop_level: np.ndarray       # bool: stop filled at the level (slippage applies)
    open_x: np.ndarray           # bool: exit bar in the open window
    adv_e: np.ndarray            # adverse distance to the entry bar's extreme for a market entry at the open (0 otherwise)
    adv_x: np.ndarray            # adverse distance to the exit bar's extreme for a market/stop exit (0 otherwise)
    tick: float
    gross0: np.ndarray           # the layer's gross with every adjustment OFF
    una: np.ndarray
    cost_usd: float
    pv: float
    month: np.ndarray            # int year*12+month of the entry date


def units(rec: Rec, bars, tick: float, una, dates, pv: float, cost_usd: float) -> Units:
    side = rec.side.astype(float)
    seg_x = segment_of(bars.minute[rec.xb])
    me = rec.ekind == K_MKT_OPEN
    adv_e = np.where(side > 0, np.maximum(bars.h[rec.fb] - rec.ep, 0.0), np.maximum(rec.ep - bars.l[rec.fb], 0.0)) * me
    mx = (rec.xkind == K_MKT_OPEN) | (rec.xkind == K_STOP)
    adv_x = np.where(side > 0, np.maximum(rec.xp - bars.l[rec.xb], 0.0), np.maximum(bars.h[rec.xb] - rec.xp, 0.0)) * mx
    g0 = side * (rec.xp / rec.ep - 1.0)
    month = np.array([d.year * 12 + d.month for d in dates])
    return Units(side, rec.ep, rec.xp, (rec.xkind == K_STOP) & ~rec.gap, seg_x == 0, adv_e, adv_x, tick, g0, np.asarray(una, float), cost_usd, pv, month)


def _pick(rng, dist, shape):
    vals, p = dist
    return vals[rng.choice(len(vals), size=shape, p=p)]


def draw_gross(u: Units, rng: np.random.Generator, nd: int) -> np.ndarray:
    """gross returns [nd, n] under nd independent draws of the per-trade realism parameters"""
    n = len(u.side)
    stop = _pick(rng, P.MC_STOP, (nd, n)); opn = _pick(rng, P.MC_OPEN, (nd, n))
    spr = _pick(rng, P.MC_SPREAD, (nd, n)); lat = _pick(rng, P.MC_LAT, (nd, n)) / 60.0
    half = 0.5 * u.tick * (spr - 1.0)
    st = np.where(u.stop_level[None, :], (stop + np.where(u.open_x[None, :], opn, 0.0)) * u.tick, 0.0)
    ep = u.ep[None, :] + u.side[None, :] * (half + lat * u.adv_e[None, :])
    xp = u.xp[None, :] - u.side[None, :] * (half + st + lat * u.adv_x[None, :])
    return u.side[None, :] * (xp / ep - 1.0)


def _blocks(month: np.ndarray):
    order = np.argsort(month, kind="stable")
    ms = month[order]
    cuts = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True])
    return [order[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)]


def max_dd(pnl_seq: np.ndarray) -> float:
    eq = np.r_[0.0, np.cumsum(pnl_seq)]
    return float((np.maximum.accumulate(eq) - eq).max())


def run(u: Units, cost_bp: np.ndarray, tag: str, nd: int = P.MC_DRAWS, chunk: int = 250) -> dict:
    """distributions over `nd` draws: net bp per trade, total net USD at one micro, maximum drawdown USD (month-permuted order); and the with-replacement band of the net edge.  `cost_bp`: per-trade cost in bp"""
    seed = zlib.crc32(tag.encode()) % 10 ** 6
    rng = np.random.default_rng(seed)
    n = len(u.side)
    blocks = _blocks(u.month)
    edge, tot, dd, edge_rs = [], [], [], []
    done = 0
    while done < nd:
        m = min(chunk, nd - done)
        g = draw_gross(u, rng, m)                                              # [m, n]
        net_bp = g * 1e4 - cost_bp[None, :]
        usd = g * u.una[None, :] * u.pv - u.cost_usd
        for d in range(m):
            perm = rng.permutation(len(blocks))
            seq = np.concatenate([blocks[i] for i in perm])
            edge.append(float(net_bp[d].mean())); tot.append(float(usd[d].sum())); dd.append(max_dd(usd[d][seq]))
            rs = rng.integers(0, len(blocks), len(blocks))
            idx = np.concatenate([blocks[i] for i in rs])
            edge_rs.append(float(net_bp[d][idx].mean()))
        done += m
    q = lambda x: {k: float(v) for k, v in zip(("p5", "p25", "p50", "p75", "p95"), np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95]))}
    return dict(draws=nd, n_trades=int(n), net_bp=q(edge), total_net_usd=q(tot), max_dd_usd=q(dd), net_bp_resampled_months=q(edge_rs),
                share_draws_net_positive=float((np.array(edge) > 0).mean()), share_draws_resampled_positive=float((np.array(edge_rs) > 0).mean()))
