"""Swing backtester (T9, plan 3.12). Daily bars, overnight holds, gap-through-stop fills, roll, commission, financing, sizing in the loop.

PLUMBING, NOT RESEARCH: nothing here selects or tunes anything. Cost scenario numbers that are not taken from ``futuresbacktester.realism.params`` or a fee profile
are MODEL PLACEHOLDERS (marked below), fixed before any strategy is judged.

Timeline (no same-bar fill, ever)
  * decision at the CLOSE of day D from the completed history ``frame[:D+1]`` (the ADJUSTED series: ``open high low close``);
  * the order is a market order that fills at the OPEN of day D+1 (plus spread/slippage); the last day's decision is dropped;
  * every non-flat position carries a server-side STOP-MARKET (plan D7). It is checked from the day it is working: a bar that OPENS through the
    stop fills at the OPEN (``gap_stop``, never at the stop); else a bar whose low/high crosses it fills at the stop level minus slippage (daily
    bars are always stop-first: the stop is assumed hit before any favourable move of the same bar);
  * a stop already through the market at the open of an entry bar REJECTS the entry (plan 3.5: a stop through the market is refused);
  * a strategy may only TIGHTEN a working stop (plan 3.5 default policy); a looser stop target is ignored.
Prices and money
  * signals use the adjusted series; P&L, stops and margin use the UNADJUSTED ``u_*`` columns when present (else the same columns) and a stop
    is converted at the decision day's ratio ``u_close / close``;
  * ``roll_gap`` (frame column, points to ADD to the previous close to express it in the new contract's level, see ``futuresbacktester.data.roll_table``)
    is never booked as profit. A position that survives the open of a roll day pays ``roll_cost_ticks`` plus two sides of fees. Known limit: on a
    "mixed" Globex day (roll inside the day) the move of the old contract before the switch is not booked; a hole of at most a part of one day;
  * equity is marked to market at every daily close (the repo's B2 lesson: closed-trade drawdown understates risk; both are reported);
  * financing/carry accrues for every calendar day a position is held at a close: ``(financing_apr x notional + margin_carry_apr x initial
    margin) x days/365``.
Sizing in the loop: ``futuresbacktester.sizing.size_position`` with the marked equity of the decision close; zero lots is a REJECTION with the sizer's reason
(recorded in ``SwingResult.rejections``), never rounded up. ``fixed_qty`` bypasses the sizer (used by the fixtures and the vectorised reference).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from futuresbacktester.realism.mc import max_dd
from futuresbacktester.realism.params import SCENARIOS
from futuresbacktester.config import RiskBudget
from futuresbacktester.sizing import AccountSnapshot, SizingSpec, size_position
from futuresbacktester.strategy import FLAT, PositionState, SwingStrategy

__all__ = ["SwingRealism", "AccountSpec", "SwingResult", "run_swing", "run_scenarios", "block_bootstrap_mc", "exec_frame_from_daily", "SEGMENTS"]

SEGMENTS = ("open", "regular")
GAP_FILLS = ("open", "worse_of_open_and_stop")

#: MODEL PLACEHOLDERS (not vendor facts, not tuned): carry on posted margin and roll cost per scenario. BASE = 0 so BASE is the costs-only ladder rung.
_CARRY_APR = {"BASE": 0.0, "REALISTIC": 0.04, "STRESS": 0.06}
_ROLL_TICKS = {"BASE": 0.0, "REALISTIC": 1.0, "STRESS": 2.0}


@dataclass(frozen=True)
class SwingRealism:
    name: str = "OFF"
    gap_fill: str = "open"
    entry_slippage_ticks: float = 0.0          # market fill at the open, beyond half the spread
    stop_slippage_ticks: float = 0.0           # stop-market fill beyond the stop level
    open_extra_ticks: float = 0.0              # extra slippage when a stop gaps through at the open
    spread_ticks: dict = field(default_factory=lambda: {"open": 0.0, "regular": 0.0})     # FULL spread per segment; each fill pays half
    commission_per_side: float = 0.0           # USD per contract per side
    exchange_fee_per_side: float = 0.0         # USD per contract per side (exchange + NFA + other per-side fees)
    financing_apr: float = 0.0
    margin_carry_apr: float = 0.0
    roll_cost_ticks: float = 0.0               # per roll, both legs (spread of the calendar roll)
    stop_order_type: str = "stop_market"

    def __post_init__(self):
        if self.gap_fill not in GAP_FILLS:
            raise ValueError(f"gap_fill must be one of {GAP_FILLS}")
        if self.stop_order_type != "stop_market":
            raise ValueError("only stop_market is modelled (a stop fills at the next available price, not the stop price)")
        if set(self.spread_ticks) - set(SEGMENTS):
            raise ValueError(f"spread_ticks keys must be within {SEGMENTS}")
        for k in ("entry_slippage_ticks", "stop_slippage_ticks", "open_extra_ticks", "commission_per_side", "exchange_fee_per_side", "financing_apr",
                  "margin_carry_apr", "roll_cost_ticks"):
            if getattr(self, k) < 0:
                raise ValueError(f"{k} must be >= 0")
        if any(v < 0 for v in self.spread_ticks.values()):
            raise ValueError("spread_ticks must be >= 0")

    @property
    def fee_per_side(self) -> float:
        return self.commission_per_side + self.exchange_fee_per_side

    def is_off(self) -> bool:
        return (self.entry_slippage_ticks == 0 and self.stop_slippage_ticks == 0 and self.open_extra_ticks == 0 and all(v == 0 for v in self.spread_ticks.values())
                and self.fee_per_side == 0 and self.financing_apr == 0 and self.margin_carry_apr == 0 and self.roll_cost_ticks == 0)

    @classmethod
    def off(cls) -> "SwingRealism":
        return cls()

    @classmethod
    def from_scenario(cls, scenario: str, profile=None, kind: str = "micro") -> "SwingRealism":
        """BASE / REALISTIC / STRESS from ``futuresbacktester.realism.params.SCENARIOS`` (stop ticks, open extra ticks, spread multiplier of a ONE-tick spread)
        plus the fee profile (``futuresbacktester.fees.FeeProfile``; its values may be UNVERIFIED placeholders, the caller owns that label).
        entry slippage = half the stop slippage ticks (derivation, not a tuned number); carry and roll ticks are the placeholders above."""
        r = SCENARIOS[scenario]
        comm = exch = 0.0
        if profile is not None:
            comm = profile.value(f"commission_per_side_usd.{kind}")
            exch = profile.value(f"exchange_fee_per_side_usd.{kind}") + profile.value(f"nfa_per_side_usd.{kind}")
        return cls(name=scenario, gap_fill="open" if scenario == "BASE" else "worse_of_open_and_stop", entry_slippage_ticks=0.5 * r.stop_ticks,
                   stop_slippage_ticks=r.stop_ticks, open_extra_ticks=r.open_extra_ticks,
                   spread_ticks={"open": r.spread_mult["open"], "regular": r.spread_mult["regular"]}, commission_per_side=comm, exchange_fee_per_side=exch,
                   financing_apr=0.0, margin_carry_apr=_CARRY_APR[scenario], roll_cost_ticks=_ROLL_TICKS[scenario])


@dataclass(frozen=True)
class AccountSpec:
    equity0: float
    spec: SizingSpec
    budget: RiskBudget | None = None          # required unless fixed_qty is given to run_swing
    gap_k: float = 0.0
    typical_gap_points: float = 0.0


@dataclass
class SwingResult:
    model: str
    strategy: str
    marks: pd.DataFrame                       # index day: equity, daily_pnl, position (signed lots at the close), drawdown_mtm
    trades: list                              # one dict per closed trade (+ the open trade at the end with exit_reason "open")
    fills: list                               # every fill: (day, kind, side, qty, price, reason)
    rejections: list                          # (day, reason, detail)
    equity0: float
    net_usd: float
    gross_usd: float                          # net + slippage + fees + financing + roll (price P&L at un-slipped reference prices)
    costs: dict                               # slippage, fees, financing, roll (USD, positive = cost)
    max_dd_mtm: float                         # USD, from the daily marks
    max_dd_closed: float                      # USD, from the closed-trade equity (understates risk)
    n_days: int

    def daily_pnl(self) -> np.ndarray:
        return self.marks["daily_pnl"].to_numpy(float)


# ---------------------------------------------------------------------------------------------------------------------- input frame
def exec_frame_from_daily(dframe) -> pd.DataFrame:
    """``futuresbacktester.data.DailyFrame`` -> the engine's frame (adjusted OHLC + unadjusted ``u_*`` + ``contract`` + ``roll_gap``)."""
    df = dframe.df[["open", "high", "low", "close", "volume", "u_open", "u_high", "u_low", "u_close", "contract"]].copy()
    gap = pd.Series(0.0, index=df.index)
    if dframe.rolls is not None and len(dframe.rolls):
        for r in dframe.rolls.itertuples():
            if r.first_day in gap.index:
                gap.loc[r.first_day] += float(r.gap_points)
    df["roll_gap"] = gap
    return df


def _prep(frame) -> pd.DataFrame:
    if hasattr(frame, "df") and hasattr(frame, "rolls"):
        frame = exec_frame_from_daily(frame)
    df = frame
    for k in ("open", "high", "low", "close"):
        if k not in df.columns:
            raise ValueError(f"frame needs column {k!r}")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("frame index must be strictly increasing days")
    if df[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("NaN in the signal OHLC")
    return df


# ---------------------------------------------------------------------------------------------------------------------- engine
@dataclass
class _Pos:
    side: int
    qty: int
    ref: float                 # carried reference price (unadjusted, in the CURRENT contract's level)
    stop_u: float
    stop_adj: float
    entry_idx: int
    entry_adj: float
    trade: dict


def run_swing(frame, strategy: SwingStrategy, model: SwingRealism, acct: AccountSpec, *, fixed_qty: int | None = None) -> SwingResult:
    df = _prep(frame)
    n = len(df)
    days = list(df.index)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    has_u = "u_close" in df.columns
    uo, uh, ul, uc = ((df[k].to_numpy(float) for k in ("u_open", "u_high", "u_low", "u_close")) if has_u else (o, h, l, c))
    contract = df["contract"].astype(str).to_numpy() if "contract" in df.columns else np.full(n, "", dtype=object)
    gap = df["roll_gap"].to_numpy(float) if "roll_gap" in df.columns else np.zeros(n)
    spec = acct.spec
    tick, mult = spec.tick, spec.multiplier
    if fixed_qty is None and acct.budget is None:
        raise ValueError("AccountSpec.budget is required unless fixed_qty is given")
    sig = df[["open", "high", "low", "close"] + (["volume"] if "volume" in df.columns else [])]
    half = {s: 0.5 * model.spread_ticks.get(s, 0.0) for s in SEGMENTS}

    equity = float(acct.equity0)
    closed_equity = equity
    marks_equity, marks_pnl, marks_pos = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    closed_curve = np.zeros(n)
    trades, fills, rejections = [], [], []
    cost = {"slippage": 0.0, "fees": 0.0, "financing": 0.0, "roll": 0.0}
    pos: _Pos | None = None
    pending: dict | None = None

    def new_trade(side, qty, i, px, raw):
        return {"entry_day": days[i], "exit_day": None, "side": side, "qty": qty, "entry_px": px, "exit_px": None, "exit_reason": None,
                "stop_px": None, "price_pnl_usd": 0.0, "slippage_usd": 0.0, "fees_usd": 0.0, "financing_usd": 0.0, "roll_usd": 0.0, "net_usd": 0.0}

    def add_cost(trade, key, usd, bucket):
        nonlocal equity
        trade[key] += usd
        cost[bucket] += usd
        if bucket != "slippage":                       # slippage is already inside the fill price
            equity -= usd

    def close_trade(p: _Pos, i: int, px: float, reason: str, kind: str, slip_usd: float):
        nonlocal equity, pos, closed_equity
        delta = p.side * p.qty * mult * (px - p.ref)
        equity += delta
        t = p.trade
        t["price_pnl_usd"] += delta
        t["slippage_usd"] += slip_usd
        cost["slippage"] += slip_usd
        add_cost(t, "fees_usd", model.fee_per_side * p.qty, "fees")
        t["exit_day"], t["exit_px"], t["exit_reason"] = days[i], px, reason
        t["net_usd"] = t["price_pnl_usd"] - t["fees_usd"] - t["financing_usd"] - t["roll_usd"]
        trades.append(t)
        fills.append((days[i], kind, -p.side, p.qty, px, reason))
        closed_equity += t["net_usd"]
        pos = None

    for i in range(n):
        eq_before = equity
        rolled = i > 0 and contract[i] != contract[i - 1] and contract[i] != "" and contract[i - 1] != ""
        g = float(gap[i]) if i > 0 else 0.0
        if g != 0.0:
            if pos is not None:
                pos.ref += g
                pos.stop_u += g
                pos.trade["stop_px"] = pos.stop_u
            if pending is not None and pending.get("enter") is not None:
                pending["enter"]["stop_u"] += g
        # financing / carry on the position held at the previous close
        if pos is not None and i > 0:
            dt = (days[i] - days[i - 1]).days
            notional = pos.qty * uc[i - 1] * mult
            margin = pos.qty * spec.initial_margin
            add_cost(pos.trade, "financing_usd", (model.financing_apr * notional + model.margin_carry_apr * margin) * dt / 365.0, "financing")
        entered_today = False
        # ---- open stage: orders decided at the previous close
        if pending is not None:
            if pos is not None and pending["exit"]:
                px = uo[i] - pos.side * (half["open"] + model.entry_slippage_ticks) * tick
                close_trade(pos, i, px, "signal", "exit_open", pos.qty * mult * (half["open"] + model.entry_slippage_ticks) * tick)
            en = pending["enter"]
            if en is not None and pos is None:
                s = en["side"]
                if (s == 1 and uo[i] <= en["stop_u"]) or (s == -1 and uo[i] >= en["stop_u"]):
                    rejections.append((days[i], "stop_through_at_fill", f"open {uo[i]} vs stop {en['stop_u']}"))
                else:
                    slip = (half["open"] + model.entry_slippage_ticks) * tick
                    px = uo[i] + s * slip
                    t = new_trade(s, en["qty"], i, px, uo[i])
                    t["slippage_usd"] += en["qty"] * mult * slip
                    cost["slippage"] += en["qty"] * mult * slip
                    add_cost(t, "fees_usd", model.fee_per_side * en["qty"], "fees")
                    ratio = c[i] / uc[i] if uc[i] else 1.0
                    pos = _Pos(s, en["qty"], px, en["stop_u"], en["stop_adj"], i, px * ratio, t)
                    t["stop_px"] = en["stop_u"]
                    fills.append((days[i], "entry_open", s, en["qty"], px, "signal"))
                    entered_today = True
            pending = None
        # ---- roll: a position that survived the open of a roll day is rolled
        if pos is not None and rolled and not entered_today:
            add_cost(pos.trade, "roll_usd", model.roll_cost_ticks * tick * mult * pos.qty + 2.0 * model.fee_per_side * pos.qty, "roll")
        # ---- stops
        if pos is not None:
            s, st = pos.side, pos.stop_u
            gapped = (not entered_today) and ((s == 1 and uo[i] < st) or (s == -1 and uo[i] > st))      # strict, as the causal sim: open == stop is an in-bar stop fill
            crossed = (s == 1 and ul[i] <= st) or (s == -1 and uh[i] >= st)
            if gapped:
                gslip = (half["open"] + model.open_extra_ticks) * tick
                px = uo[i] - s * gslip
                if model.gap_fill == "worse_of_open_and_stop":
                    alt = st - s * (model.stop_slippage_ticks + half["regular"]) * tick
                    px = min(px, alt) if s == 1 else max(px, alt)
                close_trade(pos, i, px, "gap_stop", "stop", pos.qty * mult * abs(px - uo[i]))
            elif crossed:
                sl = (model.stop_slippage_ticks + half["regular"]) * tick
                px = st - s * sl
                close_trade(pos, i, px, "stop", "stop", pos.qty * mult * sl)
        # ---- mark to market at the close
        if pos is not None:
            delta = pos.side * pos.qty * mult * (uc[i] - pos.ref)
            equity += delta
            pos.trade["price_pnl_usd"] += delta
            pos.ref = uc[i]
        marks_equity[i] = equity
        marks_pnl[i] = equity - eq_before
        marks_pos[i] = 0 if pos is None else pos.side * pos.qty
        closed_curve[i] = closed_equity
        # ---- decision at the close (completed bar), executed at the next open
        if i == n - 1:
            break
        state = FLAT if pos is None else PositionState(pos.side, pos.entry_adj, days[pos.entry_idx], i - pos.entry_idx, pos.stop_adj)
        tp = strategy.target(sig.iloc[: i + 1], state)
        cur = 0 if pos is None else pos.side
        if tp.side == cur:
            if cur != 0:                                                  # same side: tighten-only stop update
                new_u = tp.stop * uc[i] / c[i]
                valid = new_u < uc[i] if cur == 1 else new_u > uc[i]
                tighter = new_u > pos.stop_u if cur == 1 else new_u < pos.stop_u
                if tighter and valid:
                    pos.stop_u, pos.stop_adj = new_u, tp.stop
                    pos.trade["stop_px"] = new_u
                elif tighter and not valid:
                    rejections.append((days[i], "stop_through_market", f"stop {new_u} vs close {uc[i]}"))
            continue
        if tp.side == 0:
            pending = {"exit": True, "enter": None}
            continue
        stop_u = tp.stop * uc[i] / c[i]
        if fixed_qty is not None:
            qty, why = int(fixed_qty), None
        else:
            sz = size_position(acct.budget, AccountSnapshot(net_liq=equity), spec, float(uc[i]), float(stop_u), tp.side,
                               gap_k=acct.gap_k, typical_gap_points=acct.typical_gap_points)
            qty, why = sz.qty, sz.reason_if_zero
        if qty <= 0:
            rejections.append((days[i], why or "zero_qty", f"side {tp.side} entry~{uc[i]} stop {stop_u}"))
            pending = {"exit": pos is not None, "enter": None} if pos is not None else None
        else:
            pending = {"exit": pos is not None, "enter": {"side": tp.side, "qty": qty, "stop_u": float(stop_u), "stop_adj": float(tp.stop)}}

    if pos is not None:                                                    # still open at the end of the data: reported, not closed
        t = pos.trade
        t["net_usd"] = t["price_pnl_usd"] - t["fees_usd"] - t["financing_usd"] - t["roll_usd"]
        t["exit_reason"] = "open"
        trades.append(t)
    marks = pd.DataFrame({"equity": marks_equity, "daily_pnl": marks_pnl, "position": marks_pos}, index=df.index)
    marks["drawdown_mtm"] = np.maximum.accumulate(np.r_[acct.equity0, marks_equity])[1:] - marks_equity
    net = equity - acct.equity0
    gross = net + cost["slippage"] + cost["fees"] + cost["financing"] + cost["roll"]
    dd_mtm = float(marks["drawdown_mtm"].max()) if n else 0.0
    cc = np.r_[acct.equity0, closed_curve]
    dd_closed = float((np.maximum.accumulate(cc) - cc).max())
    return SwingResult(model.name, getattr(strategy, "name", type(strategy).__name__), marks, trades, fills, rejections, float(acct.equity0), float(net),
                       float(gross), cost, dd_mtm, dd_closed, n)


def run_scenarios(frame, strategy_factory, acct: AccountSpec, profile=None, *, fixed_qty: int | None = None, kind: str = "micro") -> dict:
    """BASE / REALISTIC / STRESS with a FRESH strategy per scenario."""
    return {s: run_swing(frame, strategy_factory(), SwingRealism.from_scenario(s, profile, kind), acct, fixed_qty=fixed_qty) for s in SCENARIOS}


# ---------------------------------------------------------------------------------------------------------------------- Monte Carlo
def block_bootstrap_mc(daily_pnl, equity0: float, *, block: int = 5, draws: int = 2000, seed_tag: str = "swing-mc", ruin_fraction: float = 0.5) -> dict:
    """Resample DAYS of net daily P&L in blocks (with replacement, block starts uniform) and report the distribution of total net USD, maximum
    mark-to-market drawdown USD and the share of paths whose equity ever falls below ``ruin_fraction x equity0``. Seeded from ``seed_tag`` (crc32,
    the repo's convention), so a rerun is identical."""
    x = np.asarray(daily_pnl, float)
    n = len(x)
    if n < 2 or block < 1 or draws < 1:
        raise ValueError("need >= 2 days, block >= 1, draws >= 1")
    b = min(block, n)
    rng = np.random.default_rng(zlib.crc32(seed_tag.encode()) % 10 ** 6)
    nb = -(-n // b)
    tot, dd, ruin = np.zeros(draws), np.zeros(draws), np.zeros(draws, dtype=bool)
    for d in range(draws):
        starts = rng.integers(0, n - b + 1, nb)
        path = np.concatenate([x[s:s + b] for s in starts])[:n]
        eq = equity0 + np.cumsum(path)
        tot[d], dd[d], ruin[d] = path.sum(), max_dd(path), bool((eq < ruin_fraction * equity0).any())
    q = lambda v: {k: float(a) for k, a in zip(("p5", "p25", "p50", "p75", "p95"), np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]))}      # noqa: E731
    return {"draws": draws, "block": b, "n_days": n, "total_net_usd": q(tot), "max_dd_usd": q(dd), "share_net_positive": float((tot > 0).mean()),
            "share_ruin": float(ruin.mean()), "ruin_fraction": ruin_fraction}
