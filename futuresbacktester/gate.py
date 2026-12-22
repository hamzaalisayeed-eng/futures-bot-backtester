"""Daily parity and causality gate (T10, plan 3.13). The repo's V1L lesson: no edge is reported until a streaming replay reproduces it.

Checks, in this order (``run_gate``):
  static_imports      AST scan of the strategy module: no data store, file, network, clock or broker access (a strategy is a pure function of the
                      history it is handed). Only runs when a module/source is given.
  prefix_invariance   decision on day D computed from data truncated at D equals the decision of the full run, and replacing every later bar with
                      garbage changes nothing (``futuresbacktester.strategy.check_prefix_invariance``).
  backtest_prefix     the backtest's fills and marks up to day k-1 are identical whether the engine sees frame[:k] or the full frame.
  replay_fake_broker  the day-by-day replay through ``FakeSwingBroker`` (stand-in driver, see below) reproduces the backtest trade for trade:
                      same days, side, quantity, entry/exit price, exit reason and final stop level, within ``tol`` (default 1e-9; the replay
                      is compared with the backtest under ``SwingRealism.off()`` because the fake broker adds no costs or slippage).
  replay_eod_pipeline PENDING_T15: the same replay through the real ``EodPipeline`` cannot run before T15 exists. ``EOD_PIPELINE_REPLAY`` is the
                      hook T15 fills in; until it is set this check is reported PENDING_T15 and the gate can never be a full PASS.
  economics           STRESS net P&L at the account's real size. ``enforce``: net > 0 or FAIL. ``report``: not judged and no outcome number is
                      recorded (used for the plumbing-fixture reference strategies, which are not edges).

``ReplayDriver`` is a STAND-IN for ``EodPipeline.run_once``: it does the same job in the simplest possible way (decide at the close of a completed
bar, flatten/enter through the broker, bracket stop on the entry, tighten-only stop modify) so that the broker half of the parity chain exists
today. It duplicates the stop-policy rules of the backtester on purpose; T13/T15 replace those with the real StopManager and pipeline, and the
real replay must then pass the same comparison.
Known divergence, reported as a mismatch when it occurs: when a new entry's stop is already through the next OPEN the backtest REJECTS the entry
while the causal sim fills it and gap-stops it on the same bar (the live pipeline must refuse that order, plan 3.5).
"""
from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from futuresbacktester.orders import BUY, SELL, Bracket, OrderRequest, OrderType
from futuresbacktester.backtest import AccountSpec, SwingRealism, run_swing
from futuresbacktester.clock import ManualClock, day_close_ns
from futuresbacktester.fake_broker import FakeBrokerConfig, FakeSwingBroker
from futuresbacktester.sizing import AccountSnapshot, size_position
from futuresbacktester.strategy import FLAT, PositionState, check_prefix_invariance
from futuresbacktester.types import DailyBar

__all__ = ["GateCheck", "GateReport", "run_gate", "static_import_check", "prefix_invariance_check", "backtest_prefix_check", "ReplayDriver",
           "replay_through_fake_broker", "compare_trades", "synthetic_frame", "EOD_PIPELINE_REPLAY", "FORBIDDEN_IMPORTS"]

SYM = "MES"
EOD_PIPELINE_REPLAY = None            # T15 sets a callable (strategy_factory, frame, acct, fixed_qty) -> list of trade dicts (see replay_through_fake_broker)

FORBIDDEN_IMPORTS = ("os", "sys", "io", "pathlib", "shutil", "glob", "socket", "http", "urllib", "requests", "ssl", "subprocess", "sqlite3", "pickle",
                     "time", "random", "secrets", "ib_async", "ibapi", "ib_insync", "datavendor", "futuresbacktester.data", "futuresbacktester.data",
                     "futuresbacktester.paper.live", "futuresbacktester.fake_broker", "futuresbacktester.broker", "futuresbacktester.backtest", "inspect", "gc", "builtins", "importlib")
_FORBIDDEN_CALLS = ("open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input")
_FORBIDDEN_ATTRS = ("read_csv", "read_parquet", "read_pickle", "read_feather", "load", "loadtxt", "fromfile", "now", "today", "utcnow", "time", "sleep")


@dataclass
class GateCheck:
    name: str
    status: str                      # PASS | FAIL | PENDING_T15 | INFO
    detail: str = ""


@dataclass
class GateReport:
    checks: list = field(default_factory=list)

    @property
    def integrity(self) -> str:
        st = [c.status for c in self.checks]
        if "FAIL" in st:
            return "FAIL"
        return "PENDING_T15" if "PENDING_T15" in st else "PASS"

    def get(self, name: str) -> GateCheck:
        return next(c for c in self.checks if c.name == name)

    def markdown(self, title: str = "") -> str:
        lines = [f"# Swing onboarding gate {title}".rstrip(), "", f"INTEGRITY: **{self.integrity}**", "", "| check | status | detail |", "|---|---|---|"]
        lines += [f"| {c.name} | {c.status} | {c.detail.replace('|', '/')} |" for c in self.checks]
        if self.integrity == "PENDING_T15":
            lines += ["", "The replay through the real EodPipeline cannot run before T15 exists; this is NOT a PASS and must not enable a live runner."]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------------- factories
def _needs_frame(factory) -> bool:
    """A factory is handed the run's frame when it has a REQUIRED positional parameter (so a class with defaulted parameters is built bare)."""
    ps = inspect.signature(factory).parameters.values()
    return any(p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)


def _make(factory, fr):
    return factory(fr) if _needs_frame(factory) else factory()


def synthetic_frame(n: int = 600, seed: int = 7, start: str = "2021-01-04", start_price: float = 4000.0) -> pd.DataFrame:
    """Seeded synthetic daily OHLCV (weekday index of ``datetime.date``): the gate's default data when no real span is requested."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    c = start_price * np.exp(np.cumsum(rng.normal(0.0002, 0.011, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.003, n))
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": rng.integers(1000, 5000, n)}, index=pd.Index([d.date() for d in idx], name="day"))


# ---------------------------------------------------------------------------------------------------------------------- static check
def static_import_check(source: str, name: str = "strategy") -> GateCheck:
    """AST scan: imports of data/clock/file/network/broker modules, dynamic-code builtins and data-reading attributes are violations."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return GateCheck("static_imports", "FAIL", f"{name}: cannot parse: {e}")
    bad = []
    for n in ast.walk(tree):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods = [(n.module or "")] + [f"{n.module}.{a.name}" for a in n.names] if n.module else [a.name for a in n.names]
        for m in mods:
            if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_IMPORTS):
                bad.append(f"import {m}")
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in _FORBIDDEN_CALLS:
                bad.append(f"call {f.id}()")
            if isinstance(f, ast.Attribute) and f.attr in _FORBIDDEN_ATTRS:
                bad.append(f"call .{f.attr}()")
        if isinstance(n, ast.Global):
            bad.append("global statement")
    bad = sorted(set(bad))
    return GateCheck("static_imports", "FAIL" if bad else "PASS", f"{name}: " + ("; ".join(bad) if bad else "no forbidden import or call"))


# ---------------------------------------------------------------------------------------------------------------------- causality
def prefix_invariance_check(factory, frame: pd.DataFrame, cuts=None, seed: int = 11) -> GateCheck:
    cuts = list(cuts) if cuts is not None else _default_cuts(len(frame))
    bad = check_prefix_invariance(lambda fr: _make(factory, fr), frame, cuts, garbage_seed=seed)
    return GateCheck("prefix_invariance", "FAIL" if bad else "PASS", (f"{len(bad)} violation(s): " + "; ".join(bad[:3])) if bad else f"{len(cuts)} cut points, decisions identical")


def _default_cuts(n: int) -> list:
    return sorted({int(x) for x in np.linspace(max(20, n // 12), n - 2, 8)})


def backtest_prefix_check(factory, frame: pd.DataFrame, acct: AccountSpec, cuts=None, *, fixed_qty=None, model: SwingRealism | None = None) -> GateCheck:
    model = model or SwingRealism.off()
    cuts = list(cuts) if cuts is not None else _default_cuts(len(frame))
    full = run_swing(frame, _make(factory, frame), model, acct, fixed_qty=fixed_qty)
    bad = []
    for k in cuts:
        pre_fr = frame.iloc[:k]
        pre = run_swing(pre_fr, _make(factory, pre_fr), model, acct, fixed_qty=fixed_qty)
        last = pre_fr.index[-1]
        a = [f for f in pre.fills if f[0] <= last]
        b = [f for f in full.fills if f[0] <= last]
        if a != b:
            bad.append(f"cut {k}: fills differ")
        if not np.allclose(pre.marks["equity"].to_numpy(), full.marks["equity"].to_numpy()[:k], rtol=0, atol=1e-9):
            bad.append(f"cut {k}: equity marks differ")
    return GateCheck("backtest_prefix", "FAIL" if bad else "PASS", ("; ".join(bad[:3])) if bad else f"{len(cuts)} cut points, fills and marks identical")


# ---------------------------------------------------------------------------------------------------------------------- replay
class ReplayDriver:
    """Stand-in for ``EodPipeline.run_once`` (see the module docstring). One call to ``on_close(i)`` per completed day."""

    def __init__(self, strategy, frame: pd.DataFrame, acct: AccountSpec, broker: FakeSwingBroker, fixed_qty: int | None = None) -> None:
        self.strategy, self.frame, self.acct, self.broker, self.fixed_qty = strategy, frame, acct, broker, fixed_qty
        self.days = list(frame.index)
        self._sig = frame[["open", "high", "low", "close"] + (["volume"] if "volume" in frame.columns else [])]
        self.entry_idx: int | None = None
        self.entry_cid: str | None = None
        self.stop_adj: float | None = None
        self.rejections: list = []
        self._seen_fills = 0
        self._n = 0

    # ---- broker views
    def _pos(self):
        p = self.broker.server_positions().get(SYM)
        return p

    def _equity(self, close: float) -> float:
        b = self.broker.inner
        pos = b.positions().get(SYM)
        open_pnl = 0.0 if pos is None else pos.side * abs(pos.qty) * self.acct.spec.multiplier * (close - pos.avg_price)
        return float(self.acct.equity0) + (b.balance - self.broker.cfg.start_balance) + open_pnl

    def _stop_order(self):
        if self.entry_cid is None:
            return None
        return self.broker.get_order(self.entry_cid + ":stop")

    def on_close(self, i: int) -> None:
        """The bar of day ``i`` has been pushed (orders from the previous close have filled). Decide and submit for the next open."""
        pos = self.broker.inner.positions().get(SYM)
        if pos is None:                                                   # flat at the close: forget the entry
            self.entry_idx = self.entry_cid = self.stop_adj = None
        elif self.entry_idx is None:                                      # filled today (fills are visible through the inner sim)
            self.entry_idx = i
        row_close = float(self.frame["close"].iloc[i])
        if i == len(self.days) - 1:
            return
        if pos is None:
            state = FLAT
        else:
            so = self._stop_order()
            state = PositionState(pos.side, pos.avg_price, self.days[self.entry_idx], i - self.entry_idx,
                                  None if so is None else float(so.stop_price))
        tp = self.strategy.target(self._sig.iloc[: i + 1], state)
        cur = 0 if pos is None else pos.side
        if tp.side == cur:
            if cur != 0:
                so = self._stop_order()
                tighter = so is not None and ((cur == 1 and tp.stop > so.stop_price) or (cur == -1 and tp.stop < so.stop_price))
                valid = tp.stop < row_close if cur == 1 else tp.stop > row_close
                if tighter and valid:
                    self.broker.modify(so.client_id, stop_price=float(tp.stop))
                elif tighter:
                    self.rejections.append((self.days[i], "stop_through_market"))
            return
        if cur != 0:
            self.broker.flatten(SYM)                                      # cancels the stop leg, market close at the next open
        if tp.side == 0:
            return
        if self.fixed_qty is not None:
            qty = int(self.fixed_qty)
        else:
            sz = size_position(self.acct.budget, AccountSnapshot(net_liq=self._equity(row_close)), self.acct.spec, row_close, float(tp.stop), tp.side,
                               gap_k=self.acct.gap_k, typical_gap_points=self.acct.typical_gap_points)
            qty = sz.qty
            if qty <= 0:
                self.rejections.append((self.days[i], sz.reason_if_zero))
                return
        self._n += 1
        cid = f"{getattr(self.strategy, 'name', 'strat')}-{self.days[i]}-{SYM}-{self._n}"
        self.entry_cid = cid
        self.entry_idx = None                                             # set when the fill is seen
        self.broker.submit(OrderRequest(SYM, BUY if tp.side == 1 else SELL, qty, OrderType.MARKET, bracket=Bracket(stop_price=float(tp.stop)), client_id=cid))


def _bars_of(frame: pd.DataFrame) -> list:
    return [DailyBar(d, float(r.open), float(r.high), float(r.low), float(r.close), float(r.close), 1, "MESZ0") for d, r in zip(frame.index, frame.itertuples())]


def replay_through_fake_broker(strategy, frame: pd.DataFrame, acct: AccountSpec, fixed_qty: int | None = None) -> list:
    """Day-by-day replay through ``FakeSwingBroker`` with the stand-in driver. Returns trade dicts shaped like the backtester's
    (entry_day, exit_day, side, qty, entry_px, exit_px, exit_reason, stop_px)."""
    if "u_close" in frame.columns:
        raise ValueError("the replay takes the plain adjusted frame (no roll columns)")
    bars = _bars_of(frame)
    broker = FakeSwingBroker({}, FakeBrokerConfig(start_balance=float(acct.equity0)), ManualClock(0))
    drv = ReplayDriver(strategy, frame, acct, broker, fixed_qty)
    for i, b in enumerate(bars):
        broker.push_bar(SYM, b)
        drv.on_close(i)
        broker.events()                                                   # drain
    return _trades_from_broker(broker, frame)


_REASON = {"market": "signal"}


def _trades_from_broker(broker: FakeSwingBroker, frame: pd.DataFrame) -> list:
    day_of = {day_close_ns(d): d for d in frame.index}
    trades, cur, qty = [], None, 0
    for f in broker.inner.fills:
        d = day_of[f.ts_ns]
        signed = f.side * f.qty
        if qty == 0:
            cur = {"entry_day": d, "exit_day": None, "side": f.side, "qty": f.qty, "entry_px": f.price, "exit_px": None, "exit_reason": "open",
                   "stop_px": None, "_entry_cid": f.order_id}
            qty = signed
            continue
        qty += signed
        if qty == 0:
            cur["exit_day"], cur["exit_px"], cur["exit_reason"] = d, f.price, _REASON.get(f.reason, f.reason)
            trades.append(cur)
            cur = None
        else:
            raise AssertionError("partial or reversing fill in the replay: not expected with whole-order fills")
    if cur is not None:
        trades.append(cur)
    for t in trades:
        leg = broker.get_order(t["_entry_cid"] + ":stop")
        t["stop_px"] = None if leg is None else float(leg.stop_price)
        del t["_entry_cid"]
    return trades


def compare_trades(bt_trades: list, replay_trades: list, tol: float = 1e-9) -> list:
    """Differences (strings) between backtest and replay trades; empty = identical within ``tol``."""
    out = []
    if len(bt_trades) != len(replay_trades):
        out.append(f"trade count: backtest {len(bt_trades)} vs replay {len(replay_trades)}")
    for k, (a, b) in enumerate(zip(bt_trades, replay_trades)):
        for key in ("entry_day", "exit_day", "side", "qty", "exit_reason"):
            ea = a["exit_day"] if key == "exit_day" and a["exit_reason"] == "open" else a[key]
            eb = b[key]
            if key == "exit_day" and a["exit_reason"] == "open":
                ea = None
            if ea != eb:
                out.append(f"trade {k} {key}: backtest {ea} vs replay {eb}")
        for key in ("entry_px", "exit_px", "stop_px"):
            x, y = a.get(key), b.get(key)
            if (x is None) != (y is None) or (x is not None and abs(float(x) - float(y)) > tol):
                out.append(f"trade {k} {key}: backtest {x} vs replay {y}")
    return out


def replay_check(factory, frame: pd.DataFrame, acct: AccountSpec, *, fixed_qty=None, tol: float = 1e-9) -> GateCheck:
    bt = run_swing(frame, _make(factory, frame), SwingRealism.off(), acct, fixed_qty=fixed_qty)
    rp = replay_through_fake_broker(_make(factory, frame), frame, acct, fixed_qty)
    diff = compare_trades(bt.trades, rp, tol)
    if diff:
        return GateCheck("replay_fake_broker", "FAIL", f"{len(diff)} difference(s): " + "; ".join(diff[:3]))
    return GateCheck("replay_fake_broker", "PASS", f"{len(rp)} trades identical (days, side, qty, prices, reasons, final stops) within {tol:g}")


def eod_pipeline_check(factory, frame: pd.DataFrame, acct: AccountSpec, *, fixed_qty=None, tol: float = 1e-9) -> GateCheck:
    if EOD_PIPELINE_REPLAY is None:
        return GateCheck("replay_eod_pipeline", "PENDING_T15", "EodPipeline (T15) does not exist yet; set futuresbacktester.gate.EOD_PIPELINE_REPLAY when it does")
    bt = run_swing(frame, _make(factory, frame), SwingRealism.off(), acct, fixed_qty=fixed_qty)
    diff = compare_trades(bt.trades, EOD_PIPELINE_REPLAY(factory, frame, acct, fixed_qty), tol)
    return GateCheck("replay_eod_pipeline", "FAIL" if diff else "PASS", "; ".join(diff[:3]) if diff else "EodPipeline replay equals the backtest")


# ---------------------------------------------------------------------------------------------------------------------- economics
def economics_check(factory, frame: pd.DataFrame, acct: AccountSpec, profile, *, mode: str = "enforce", fixed_qty=None) -> GateCheck:
    if mode not in ("enforce", "report"):
        raise ValueError("economics mode must be 'enforce' or 'report'")
    if mode == "report":
        return GateCheck("economics", "INFO", "not judged (plumbing fixture, not an edge); no outcome number recorded")
    res = run_swing(frame, _make(factory, frame), SwingRealism.from_scenario("STRESS", profile), acct, fixed_qty=fixed_qty)
    ok = res.net_usd > 0 and len(res.trades) > 0
    return GateCheck("economics", "PASS" if ok else "FAIL", f"STRESS net {res.net_usd:.2f} USD over {len(res.trades)} trades at the account's real size (equity {acct.equity0:.0f}); "
                     f"rejections {len(res.rejections)}")


# ---------------------------------------------------------------------------------------------------------------------- the gate
def run_gate(factory, frame: pd.DataFrame, acct: AccountSpec, *, source: str | None = None, name: str = "strategy", cuts=None, fixed_qty=None,
             economics: str = "enforce", profile=None, econ_frame: pd.DataFrame | None = None, tol: float = 1e-9) -> GateReport:
    """``frame`` = plain adjusted OHLCV (causality and replay); ``econ_frame`` = engine frame with ``u_*``/roll columns for the economics check
    (defaults to ``frame``)."""
    if economics == "enforce" and profile is None:
        raise ValueError("economics='enforce' needs a fee profile")
    rep = GateReport()
    if source is not None:
        rep.checks.append(static_import_check(source, name))
    rep.checks.append(prefix_invariance_check(factory, frame, cuts))
    rep.checks.append(backtest_prefix_check(factory, frame, acct, cuts, fixed_qty=fixed_qty))
    rep.checks.append(replay_check(factory, frame, acct, fixed_qty=fixed_qty, tol=tol))
    rep.checks.append(eod_pipeline_check(factory, frame, acct, fixed_qty=fixed_qty, tol=tol))
    rep.checks.append(economics_check(factory, frame if econ_frame is None else econ_frame, acct, profile, mode=economics, fixed_qty=fixed_qty))
    return rep
