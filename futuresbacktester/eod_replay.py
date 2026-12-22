"""Replay of a daily frame through the REAL ``EodPipeline`` + ``FakeSwingBroker`` (closes T10). Synthetic or guarded-reader data only, no broker.

``eod_pipeline_replay(factory, frame, acct, fixed_qty)`` has the signature of the ``futuresbacktester.gate.EOD_PIPELINE_REPLAY`` hook and returns trade dicts
shaped like the backtester's, so ``gate.compare_trades`` can hold them to the same tolerance. ``install()`` sets the hook (the onboarding script calls it).

Per frame day i: the bar completes at the broker (``push_bar``), then the pipeline is ticked at the decision time, the window start and the window end
(one tick per phase; the 250-day T15 test proves any restart point is equivalent). The frame defines the calendar (``_FrameCalendar``): a weekday that is not
in the frame is closed, so gate frames built on plain weekdays are replayed day for day; every session is a regular 16:00 ET session.
``fixed_qty`` bypasses the sizer INCLUDING margin in the backtest, so the replay's fake broker then carries zero margin per lot (otherwise a
losing fixed-lot account would be refused by the what-if margin check, which the backtest never does). With the sizer in the loop the spec margins are used.
Not supported (refused with ``ValueError``): ``gap_k``/``typical_gap_points`` in the account spec (the pipeline's sizer call does not take them).
"""
from __future__ import annotations

import datetime as _dt
import inspect
import tempfile
from datetime import time
from pathlib import Path

import pandas as pd

from futuresbacktester.clock import ManualClock, day_close_ns
from futuresbacktester.config import DailySchedule, PortfolioLimits
from futuresbacktester.eod import EodPipeline, EodSettings, EodSymbol
from futuresbacktester.fake_broker import FakeBrokerConfig, FakeSwingBroker
from futuresbacktester.guard import PortfolioGuard
from futuresbacktester.ledger import IntentLedger
from futuresbacktester.stops import StopManager, StopPolicy
from futuresbacktester.trading_calendar import REGULAR_CLOSE_MIN, SessionInfo, SwingCalendar
from futuresbacktester.types import DailyBar

__all__ = ["eod_pipeline_replay", "install", "REPLAY_SCHEDULE"]

SYM = "MES"
# decision after the 16:00 ET close, orders in the first 15 minutes of the next session (the swing example config's shape); NOT a recommendation
REPLAY_SCHEDULE = DailySchedule(time(17, 30), time(9, 30), time(9, 45), "America/New_York", "market_in_window")
# protective limits that never bind: the replay checks plumbing equivalence, not risk limits (those have their own tests)
_LIMITS = PortfolioLimits(max_daily_loss_pct=95.0, max_weekly_loss_pct=95.0, max_drawdown_pct=99.0, max_consecutive_losses=100000, cooldown_days=0,
                          gap_halt_pct=100.0)


class _FrameCalendar(SwingCalendar):
    """Trading days = the days of the frame (plus any later weekday so that next-day lookups terminate)."""

    def __init__(self, days) -> None:
        super().__init__()
        self._days = frozenset(days)
        self._last = max(self._days)

    def session(self, day: _dt.date) -> SessionInfo:
        ok = day in self._days or (day > self._last and day.weekday() < 5)
        return SessionInfo(day, "regular", REGULAR_CLOSE_MIN) if ok else SessionInfo(day, "closed", None)


class _Audit:
    def write(self, kind, **f):
        return {"kind": kind, **f}


def _make(factory, frame):
    ps = inspect.signature(factory).parameters.values()
    need = any(p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)
    return factory(frame) if need else factory()


def eod_pipeline_replay(factory, frame: pd.DataFrame, acct, fixed_qty=None, *, schedule: DailySchedule = REPLAY_SCHEDULE) -> list:
    if "u_close" in frame.columns:
        raise ValueError("the replay takes the plain adjusted frame (no roll columns)")
    if acct.gap_k or acct.typical_gap_points:
        raise ValueError("the EOD pipeline sizer takes no gap term; the replay cannot reproduce a backtest that uses gap_k")
    from futuresbacktester.gate import _trades_from_broker                                  # lazy: gate imports this module through install() only
    days = list(frame.index)
    bars = [DailyBar(d, float(r.open), float(r.high), float(r.low), float(r.close), float(r.close), 1, "MESZ0") for d, r in zip(days, frame.itertuples())]
    sig = frame[["open", "high", "low", "close"] + (["volume"] if "volume" in frame.columns else [])]
    spec = acct.spec
    cal = _FrameCalendar(days)
    with tempfile.TemporaryDirectory(prefix="eod_replay_") as td:
        wd = Path(td)
        clock = ManualClock(0)
        broker = FakeSwingBroker({}, FakeBrokerConfig(start_balance=float(acct.equity0), init_margin_per_lot=0.0 if fixed_qty is not None else spec.initial_margin,
                                                      maint_margin_per_lot=0.0 if fixed_qty is not None else spec.maint_margin), clock)
        audit = _Audit()
        ledger = IntentLedger(wd / "ledger.json")
        stops = StopManager(broker, ledger, StopPolicy(max_unprotected_seconds=1e18), clock, audit)
        guard = PortfolioGuard(_LIMITS, wd / "guard.json", clock, audit=audit)
        strat = _make(factory, frame)
        sym = EodSymbol(SYM, strat, spec, lambda d: sig.loc[:d], fixed_qty=fixed_qty)
        pipe = EodPipeline(broker=broker, ledger=ledger, stops=stops, guard=guard, calendar=cal, schedule=schedule, budget=acct.budget, symbols=[sym],
                           clock=clock, settings=EodSettings(), audit=audit)
        stop_after = []                                                    # the intent's stop after the ticks of each decision day
        for i, d in enumerate(days):
            broker.push_bar(SYM, bars[i])
            if i < len(days) - 1:                                          # the backtest drops the last day's decision as well
                t = cal.day_times(d, schedule.decision_time, schedule.order_window_start, schedule.order_window_end, schedule.tz)
                for ns in (t.decision_ns, t.window_start_ns, t.window_end_ns):
                    if ns > clock.now_ns():
                        clock.advance_to(ns)
                    pipe.run_once(d)
            it = ledger.intent(SYM)
            stop_after.append(None if it is None else it.stop)
        pipe.housekeeping()
        trades = _trades_from_broker(broker, frame)
        pos_of = {d: k for k, d in enumerate(days)}
        for t in trades:
            j = pos_of[t["exit_day"]] if t["exit_day"] is not None else len(days)
            t["stop_px"] = stop_after[j - 1] if j >= 1 else None
        return trades


def install() -> None:
    """Set the gate's EodPipeline hook (idempotent)."""
    from futuresbacktester import gate
    gate.EOD_PIPELINE_REPLAY = eod_pipeline_replay
