"""Strategy test bench for swing strategies: ONE command, fixed order, pre-registered discipline built in.

Order of the steps (``run_bench``); a failing step stops the run and says so:
  1. idea-card break-even check (``futuresbacktester.break_even``): KILL stops the run (skill futuresbacktester-break-even-check); WEAK and GO continue.
  2. causality gate (T10, ``futuresbacktester.gate.run_gate``) on the DEV part of the data: FAIL stops. PENDING_T15 (the EodPipeline replay hook is not set)
     does not stop the run but is printed as PENDING, never as a pass.
  3. sizing feasibility for the account (T7): for every entry the strategy's own stop would give on DEV, can ONE micro lot fit the risk budget, the
     margin buffer, leverage and liquidation limits? Says plainly when the natural stop makes every 1-lot position exceed the risk budget.
  4. swing backtester (T9) under BASE / REALISTIC / STRESS, twice: SIZED (sizer in the loop, what the account could really do) and ONE-LOT
     (budget bypassed: isolates the signal from the account's granularity; used for the statistics below, clearly labelled).
  5. drift-neutral report: alpha versus always-long (robust and week-clustered t), per year, long/short split, top-5-trade share, block-bootstrap MC.
  6. markdown report. The bench never says "edge", "confirmed" or "deploy": exploration prints numbers, a locked check prints the numbers plus the
     verdict rule that was frozen BEFORE (it does not apply it).

Windows and the seal (skill futuresbacktester-preregistered-research):
  DEV    2019-01-01..2022-12-31  exploration; any bar after 2022-12-31 is refused (``WindowError``).
  LOCKED 2023-01-01..2026-03-12  read ONCE per frozen candidate: needs a freeze file (sha256 of the code and of the protocol, params, class), the file
         must be committed (git), and the locked-ledger must not already hold that freeze; the ledger row is written BEFORE any locked outcome is
         computed. At most ``MAX_LOCKED_PER_FAMILY`` (3) distinct frozen candidates per family.
  Bars after 2026-03-12 are never read, in any mode (``SealError``); real data only through ``futuresbacktester.data`` (hard cap) and this module re-checks.
Synthetic data is the default and the only data the tests use. Numbers on synthetic data mean nothing; the report says so in the first line.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from futuresbacktester.break_even import break_even
from futuresbacktester import gate as G
from futuresbacktester.backtest import AccountSpec, SwingRealism, block_bootstrap_mc, run_swing
from futuresbacktester.config import RiskBudget
from futuresbacktester.data import SealError
from futuresbacktester.fees import FeeProfile
from futuresbacktester.sizing import AccountSnapshot, SizingSpec, max_stop_points_for_one_lot, size_position
from futuresbacktester.strategy import replay_targets

__all__ = ["DEV_START", "DEV_END", "LOCKED_START", "LOCKED_END", "WindowError", "FreezeError", "IdeaCard", "BenchConfig", "BenchResult", "run_bench",
           "render_markdown", "check_window", "verify_freeze", "write_freeze", "file_sha256", "consume_locked_slot", "sizing_feasibility",
           "drift_neutral", "idea_card_check", "load_real_frames", "MAX_LOCKED_PER_FAMILY", "SCENARIO_NAMES", "ols_cluster"]

DEV_START, DEV_END = dt.date(2019, 1, 1), dt.date(2022, 12, 31)
LOCKED_START, LOCKED_END = dt.date(2023, 1, 1), dt.date(2026, 3, 12)
MAX_LOCKED_PER_FAMILY = 3
SCENARIO_NAMES = ("BASE", "REALISTIC", "STRESS")
WARMUP_DAYS = 500                               # calendar days of history before LOCKED_START so indicators are warm (history is allowed, outcomes are not)
_ROOT = Path(__file__).resolve().parents[1]


class WindowError(ValueError):
    """Data outside the window allowed for the mode."""


class FreezeError(PermissionError):
    """A locked check was requested without a valid, committed, unused freeze."""


# ---------------------------------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class IdeaCard:
    """Declared BEFORE any outcome statistic (protocol first). ``hold_days`` and ``trades_per_year`` are the user's expectation, not a result."""
    name: str
    hypothesis: str
    hold_days: float
    trades_per_year: float
    variants: int = 1
    payoff_ratio: float = 1.0
    net_edge_bp: Optional[float] = None
    quantile: Optional[float] = None


@dataclass
class BenchConfig:
    mode: str                                  # "dev" | "locked"
    symbol: str
    spec: SizingSpec
    budget: RiskBudget
    profile: FeeProfile
    equity: float = 5000.0
    data_source: str = "synthetic"             # "synthetic" | "real" (label only; the loader decides)
    gap_k: float = 0.0
    typical_gap_points: float = 0.0
    cuts: Optional[list] = None
    freeze_path: Optional[str] = None
    ledger_path: Optional[str] = None          # locked-check ledger (jsonl)
    trial_log: Optional[str] = None            # DEV trial log (jsonl), one row per bench run
    require_committed: bool = True
    continue_on_kill: bool = False
    mc_draws: int = 500
    repo_root: Optional[str] = None

    def __post_init__(self):
        if self.mode not in ("dev", "locked"):
            raise ValueError("mode must be 'dev' or 'locked'")
        if self.data_source not in ("synthetic", "real"):
            raise ValueError("data_source must be 'synthetic' or 'real'")


@dataclass
class BenchResult:
    status: str                                # COMPLETE | STOPPED_KILL | STOPPED_CAUSALITY
    mode: str
    name: str
    data_source: str
    window: tuple
    idea: dict = field(default_factory=dict)
    gate: dict = field(default_factory=dict)
    sizing: dict = field(default_factory=dict)
    backtests: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    mc: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    freeze: dict = field(default_factory=dict)
    markdown: str = ""


# ---------------------------------------------------------------------------------------------------------------------- windows and seal
def _d(x) -> dt.date:
    return x.date() if hasattr(x, "date") and not isinstance(x, dt.date) else x


def check_window(frame: pd.DataFrame, mode: str) -> None:
    """Refuse a frame that contains bars the mode may not use. DEV: nothing after 2022-12-31. LOCKED: nothing after 2026-03-12 (the seal)."""
    if len(frame) == 0:
        raise WindowError("empty frame")
    last = _d(frame.index[-1])
    if last > LOCKED_END:
        raise SealError(f"frame contains bars up to {last}, after the seal {LOCKED_END}: the bench never reads them")
    if mode == "dev" and last > DEV_END:
        raise WindowError(f"DEV mode: frame ends {last}, after {DEV_END}; locked data is read only by a locked check on a frozen candidate")


def load_real_frames(symbol: str, start: str, end: str, root=None):
    """(plain adjusted OHLCV, engine frame) for ``symbol`` through the guarded reader. Refuses ``end`` after the seal BEFORE touching the store."""
    e = dt.date.fromisoformat(end)
    if e > LOCKED_END:
        raise SealError(f"end {e} is after the seal {LOCKED_END}")
    from futuresbacktester import data as D
    from futuresbacktester.backtest import exec_frame_from_daily
    end_ns = int(pd.Timestamp(e, tz="UTC").value) + 86_400_000_000_000
    end_ns = min(end_ns, D.CAP_END_NS)
    df = D.build_daily(D.load_minutes(symbol, start, end_ns, root), symbol)
    frame = D.signal_series(df)
    frame = frame[[x <= e for x in frame.index]]
    exe = exec_frame_from_daily(df)
    exe = exe[[x <= e for x in exe.index]]
    check_window(frame, "locked")
    return frame, exe


# ---------------------------------------------------------------------------------------------------------------------- freeze + ledger
def file_sha256(path) -> str:
    """sha256 of the file with CRLF normalised to LF (the same value on Windows checkouts with autocrlf and on Linux)."""
    b = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def _rel(p: Path, root: Path) -> str:
    return Path(p).resolve().relative_to(root.resolve()).as_posix()


def write_freeze(path, *, family: str, name: str, cls: str, params: dict, code_files: list, protocol: str, verdict_rule: str, frozen_on: str,
                 repo_root=None) -> dict:
    """Create the freeze file for a candidate (the USER commits it, then runs the locked check once)."""
    root = Path(repo_root) if repo_root else _ROOT
    spec = {"version": 1, "family": family, "name": name, "class": cls, "params": params, "frozen_on": frozen_on, "verdict_rule": verdict_rule,
            "protocol": _rel(Path(protocol), root), "protocol_sha256": file_sha256(protocol),
            "files": {_rel(Path(f), root): file_sha256(f) for f in code_files}}
    Path(path).write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return spec


def _git(root: Path, *args) -> tuple:
    try:
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise FreezeError(f"cannot run git to check the freeze is committed: {e}") from None
    return p.returncode, p.stdout.strip()


def verify_freeze(path, cls_path: str, params: dict, *, require_committed: bool = True, repo_root=None) -> dict:
    """Return the freeze spec (+ ``freeze_sha256``) or raise ``FreezeError``. Checks: file exists and parses; class and params equal the run's; the
    module file that defines the class is listed; every listed file and the protocol hash to the recorded sha256 NOW; (optionally) the freeze file,
    the listed files and the protocol are tracked and unmodified in git."""
    p = Path(path)
    if not p.is_file():
        raise FreezeError(f"locked check refused: freeze file {p} does not exist (freeze a spec, commit it, then run)")
    root = Path(repo_root) if repo_root else _ROOT
    try:
        spec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FreezeError(f"freeze file unreadable: {e}") from None
    for k in ("version", "family", "name", "class", "params", "files", "protocol", "protocol_sha256", "verdict_rule", "frozen_on"):
        if k not in spec:
            raise FreezeError(f"freeze file lacks {k!r}")
    if spec["class"] != cls_path:
        raise FreezeError(f"freeze is for {spec['class']!r}, this run is {cls_path!r}")
    if spec["params"] != params:
        raise FreezeError(f"params differ from the frozen ones: frozen {spec['params']}, run {params}")
    if not spec["files"] or not all(isinstance(v, str) and len(v) == 64 for v in spec["files"].values()):
        raise FreezeError("freeze lists no code files with sha256")
    mod_file = None
    mod = sys.modules.get(cls_path.split(":")[0])
    if mod is not None and getattr(mod, "__file__", None):
        try:
            mod_file = _rel(Path(mod.__file__), root)
        except ValueError:
            mod_file = None
    if mod_file is not None and mod_file not in spec["files"]:
        raise FreezeError(f"the strategy's own file {mod_file} is not among the frozen files")
    for rel, sha in list(spec["files"].items()) + [(spec["protocol"], spec["protocol_sha256"])]:
        f = root / rel
        if not f.is_file():
            raise FreezeError(f"frozen file {rel} is missing")
        if file_sha256(f) != sha:
            raise FreezeError(f"{rel} changed since the freeze (sha256 differs): refuse; freeze again as a NEW candidate")
    if require_committed:
        tracked = [_rel(p, root)] + list(spec["files"]) + [spec["protocol"]]
        for rel in tracked:
            rc, _ = _git(root, "ls-files", "--error-unmatch", "--", rel)
            if rc != 0:
                raise FreezeError(f"{rel} is not tracked by git: commit the freeze before the locked check")
        rc, out = _git(root, "status", "--porcelain", "--", *tracked)
        if rc != 0 or out:
            raise FreezeError("the freeze, the frozen code or the protocol has uncommitted changes: commit first")
    spec["freeze_sha256"] = file_sha256(p)
    return spec


def consume_locked_slot(ledger_path, spec: dict) -> int:
    """Append the ledger row for this frozen candidate. Raises ``FreezeError`` if this exact freeze was already used or the family already holds
    ``MAX_LOCKED_PER_FAMILY`` distinct frozen candidates. Called BEFORE any locked outcome is computed. Returns the family's candidate number."""
    lp = Path(ledger_path)
    rows = []
    if lp.exists():
        rows = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(r.get("freeze_sha256") == spec["freeze_sha256"] for r in rows):
        raise FreezeError("this frozen candidate already had its ONE locked check (locked ledger): refuse")
    fam = {r["freeze_sha256"] for r in rows if r.get("family") == spec["family"]}
    if len(fam) >= MAX_LOCKED_PER_FAMILY:
        raise FreezeError(f"family {spec['family']!r} already has {len(fam)} frozen candidates read on locked data (maximum {MAX_LOCKED_PER_FAMILY})")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"freeze_sha256": spec["freeze_sha256"], "family": spec["family"], "name": spec["name"], "class": spec["class"],
                             "frozen_on": spec["frozen_on"], "candidate_no": len(fam) + 1}, sort_keys=True) + "\n")
        fh.flush()
    return len(fam) + 1


# ---------------------------------------------------------------------------------------------------------------------- step 1: idea card
def _round_turn_cost_usd(profile: FeeProfile, spec: SizingSpec) -> float:
    """STRESS-scenario cost of one round turn of one lot: two sides of fees, entry slippage + half spread at the open, a stop exit's slippage + half spread."""
    m = SwingRealism.from_scenario("STRESS", profile)
    tick_usd = spec.tick * spec.multiplier
    entry = (m.entry_slippage_ticks + 0.5 * m.spread_ticks["open"]) * tick_usd
    exit_ = (m.stop_slippage_ticks + 0.5 * m.spread_ticks["regular"]) * tick_usd
    return 2.0 * m.fee_per_side + entry + exit_


def idea_card_check(idea: IdeaCard, frame_dev: pd.DataFrame, spec: SizingSpec, profile: FeeProfile) -> dict:
    """Break-even arithmetic from PRICE data only (horizon volatility of the DEV closes); no strategy outcome is touched."""
    c = frame_dev["close"].to_numpy(float)
    h = max(1, int(round(idea.hold_days)))
    if len(c) <= h + 5:
        raise WindowError("too few DEV days for the break-even volatility")
    sig_bp = float(np.std(np.log(c[h:] / c[:-h]), ddof=1) * 1e4)
    cost = _round_turn_cost_usd(profile, spec)
    be = break_even(instrument=spec.symbol, cost_usd=cost, point_value=spec.multiplier, price=float(np.median(c)), sigma_bp=sig_bp,
                    trades_per_year=idea.trades_per_year, variants=idea.variants, payoff_ratio=idea.payoff_ratio, quantile=idea.quantile,
                    net_edge_bp=idea.net_edge_bp, dev_years=(DEV_END - DEV_START).days / 365.25)
    hints = be.verdict_hints
    verdict = "KILL" if any(x.startswith("KILL") for x in hints) else "WEAK" if any(x.startswith("WEAK") for x in hints) else "GO"
    return {"verdict": verdict, "cost_usd_round_turn_stress": cost, "sigma_bp_horizon": sig_bp, "horizon_days": h, "break_even": be.as_dict()}


# ---------------------------------------------------------------------------------------------------------------------- step 3: sizing feasibility
def sizing_feasibility(factory: Callable, frame: pd.DataFrame, acct: AccountSpec, exec_frame: Optional[pd.DataFrame] = None) -> dict:
    """For every entry the strategy's own stop would give on ``frame`` (entry price = decision close), size ONE account-sized candidate and tally."""
    targets, states = replay_targets(factory(), frame)
    c = frame["close"].to_numpy(float)
    uc = exec_frame["u_close"].to_numpy(float) if exec_frame is not None and "u_close" in exec_frame.columns else c
    spec, budget, eq = acct.spec, acct.budget, acct.equity0
    ent, qtys, d_pts = 0, [], []
    blocked = {k: 0 for k in ("risk_too_small_for_1_lot", "open_risk_cap", "margin", "leverage", "liquidation_distance", "max_positions")}
    why: dict = {}
    for i, tp in enumerate(targets):
        if tp.side == 0 or states[i].side == tp.side:
            continue
        ent += 1
        ratio = uc[i] / c[i]
        entry, stop = float(uc[i]), float(tp.stop * ratio)
        d = (entry - stop) * tp.side
        d_pts.append(d)
        r = size_position(budget, AccountSnapshot(net_liq=eq), spec, entry, stop, tp.side, gap_k=acct.gap_k, typical_gap_points=acct.typical_gap_points)
        qtys.append(r.qty)
        if r.qty <= 0:
            why[r.reason_if_zero] = why.get(r.reason_if_zero, 0) + 1
            for k, v in r.caps.items():
                if k in blocked and v <= 0:
                    blocked[k] += 1
    out = {"entries": ent, "sizable": int(sum(1 for q in qtys if q >= 1)), "equity": eq, "risk_budget_usd": eq * budget.risk_per_trade_pct / 100.0,
           "max_stop_points_one_lot": max_stop_points_for_one_lot(budget, eq, spec), "initial_margin_one_lot": spec.initial_margin,
           "blocked_by": blocked, "first_reason_if_zero": why}
    if ent:
        dd = np.asarray(d_pts, float)
        out.update({"median_stop_points": float(np.median(dd)), "median_risk_one_lot_usd": float(np.median(dd) * spec.multiplier),
                    "median_risk_one_lot_pct": float(np.median(dd) * spec.multiplier / eq * 100.0), "share_sizable": out["sizable"] / ent})
    if ent == 0:
        out["plain"] = "The strategy produced no entry on the DEV data, so sizing could not be assessed."
    elif out["sizable"] == 0:
        risk_all = blocked["risk_too_small_for_1_lot"] == ent
        parts = []
        if risk_all:
            parts.append(f"EVERY one of the {ent} entries has a natural stop (median {out['median_stop_points']:.1f} points = ${out['median_risk_one_lot_usd']:.0f} "
                         f"= {out['median_risk_one_lot_pct']:.1f}% of ${eq:,.0f} for ONE micro lot) wider than the risk budget allows "
                         f"(${out['risk_budget_usd']:.0f} per trade = at most {out['max_stop_points_one_lot']:.1f} points). One micro lot is already too large: "
                         "the strategy cannot be traded on this account with this stop and this budget.")
        else:
            parts.append(f"NONE of the {ent} entries can be sized to one micro lot on this account.")
        other = {k: v for k, v in blocked.items() if k != "risk_too_small_for_1_lot" and v}
        if other:
            parts.append("Other limits that also allow zero lots: " + ", ".join(f"{k} ({v}/{ent})" for k, v in other.items()) + ".")
        out["plain"] = " ".join(parts)
    elif out["sizable"] < ent:
        out["plain"] = (f"{out['sizable']} of {ent} entries ({100.0 * out['sizable'] / ent:.0f}%) fit one micro lot; the rest are rejected "
                        f"(first reasons {why}). Median stop {out['median_stop_points']:.1f} points = {out['median_risk_one_lot_pct']:.1f}% of the account for one lot.")
    else:
        out["plain"] = f"All {ent} entries fit at least one micro lot (median stop {out['median_stop_points']:.1f} points = {out['median_risk_one_lot_pct']:.1f}% of the account for one lot)."
    return out


# ---------------------------------------------------------------------------------------------------------------------- step 5: drift-neutral
def ols_cluster(y, x, groups=None) -> dict:
    """OLS y = a + b x with a heteroskedasticity-robust (HC1) covariance, or cluster-robust when ``groups`` is given. Returns coefficients and t-stats."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtxi = np.linalg.pinv(X.T @ X)
    b = xtxi @ X.T @ y
    e = y - X @ b
    if groups is None:
        meat = (X * e[:, None]).T @ (X * e[:, None]) * n / max(n - 2, 1)
    else:
        g = np.asarray(groups)
        u = pd.DataFrame(X * e[:, None]).groupby(g).sum().to_numpy()
        n_g = len(u)
        meat = u.T @ u * (n_g / max(n_g - 1, 1)) * ((n - 1) / max(n - 2, 1))
    V = xtxi @ meat @ xtxi
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t = np.where(se > 0, b / np.where(se > 0, se, 1.0), np.nan)
    return {"alpha": float(b[0]), "beta": float(b[1]), "t_alpha": float(t[0]), "t_beta": float(t[1]), "n": n}


def _maxdd(pnl: np.ndarray, eq0: float) -> float:
    eq = np.r_[eq0, eq0 + np.cumsum(pnl)]
    return float((np.maximum.accumulate(eq) - eq).max())


def drift_neutral(res, frame: pd.DataFrame, mult: float, lo: dt.date) -> dict:
    """Statistics of one backtest result over days >= ``lo``. Benchmark = ONE lot held always long (close-to-close P&L of the adjusted series)."""
    idx = list(res.marks.index)
    keep = np.array([d >= lo for d in idx])
    pnl = res.marks["daily_pnl"].to_numpy(float)[keep]
    days = [d for d, k in zip(idx, keep) if k]
    close = frame["close"].reindex(res.marks.index).to_numpy(float)
    bench = np.r_[0.0, np.diff(close)] * mult
    bench = bench[keep]
    trades = [t for t in res.trades if t["exit_reason"] != "open" and t["entry_day"] >= lo]
    n_open = sum(1 for t in res.trades if t["exit_reason"] == "open" and t["entry_day"] >= lo)
    out = {"n_days": int(keep.sum()), "net_usd": float(pnl.sum()), "bench_always_long_usd": float(bench.sum()), "n_trades": len(trades), "n_open_at_end": n_open,
           "max_dd_mtm_usd": _maxdd(pnl, res.equity0) if len(pnl) else 0.0,
           "days_in_position_share": float((res.marks["position"].to_numpy()[keep] != 0).mean()) if keep.any() else 0.0}
    if len(pnl) >= 10 and np.std(bench) > 0:
        wk = [f"{d.isocalendar()[0]}-{d.isocalendar()[1]}" for d in days]
        out["alpha_hc"] = ols_cluster(pnl, bench)
        out["alpha_week_cluster"] = ols_cluster(pnl, bench, wk)
        out["alpha_usd_per_year"] = out["alpha_hc"]["alpha"] * 252.0
    else:
        out["alpha_hc"] = out["alpha_week_cluster"] = None
        out["alpha_usd_per_year"] = None
    yrs: dict = {}
    for d, p in zip(days, pnl):
        yrs.setdefault(d.year, [0.0, 0])[0] += float(p)
    for t in trades:
        yrs.setdefault(t["entry_day"].year, [0.0, 0])[1] += 1
    out["per_year"] = {y: {"net_usd": v[0], "trades": v[1]} for y, v in sorted(yrs.items())}
    side: dict = {}
    for t in trades:
        k = "long" if t["side"] == 1 else "short"
        s = side.setdefault(k, {"trades": 0, "net_usd": 0.0})
        s["trades"] += 1
        s["net_usd"] += float(t["net_usd"])
    out["long_short"] = {k: side.get(k, {"trades": 0, "net_usd": 0.0}) for k in ("long", "short")}
    nets = sorted((float(t["net_usd"]) for t in trades), reverse=True)
    pos_sum = sum(x for x in nets if x > 0)
    top5 = sum(nets[:5])
    out["top5"] = {"top5_net_usd": top5, "share_of_gross_winners": (top5 / pos_sum) if pos_sum > 0 else None,
                   "net_without_top5_usd": sum(nets[5:]), "n_trades": len(nets)}
    return out


# ---------------------------------------------------------------------------------------------------------------------- orchestration
def _plain(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[c for c in ("open", "high", "low", "close", "volume") if c in frame.columns]]


def _slice(frame, lo=None, hi=None):
    if frame is None:
        return None
    keep = [(lo is None or d >= lo) and (hi is None or d <= hi) for d in frame.index]
    return frame[keep]


def run_bench(strategy_cls, params: dict, idea: IdeaCard, frame: pd.DataFrame, cfg: BenchConfig, *, exec_frame: Optional[pd.DataFrame] = None) -> BenchResult:
    """Run the whole bench on ``frame`` (plain adjusted OHLCV, index = datetime.date; ``exec_frame`` = engine frame with u_* columns, same index, or None)."""
    check_window(frame, cfg.mode)
    if exec_frame is not None and not exec_frame.index.equals(frame.index):
        raise ValueError("exec_frame must have the same index as frame")
    cls_path = f"{strategy_cls.__module__}:{strategy_cls.__name__}"
    name = strategy_cls.__name__

    raw = (lambda fr: strategy_cls(fr, **params)) if G._needs_frame(strategy_cls) else (lambda: strategy_cls(**params))

    def bind(fr):
        return lambda: G._make(raw, fr)

    spec_freeze = None
    if cfg.mode == "locked":
        if cfg.freeze_path is None or cfg.ledger_path is None:
            raise FreezeError("locked check refused: a freeze file and a locked-ledger path are required")
        spec_freeze = verify_freeze(cfg.freeze_path, cls_path, params, require_committed=cfg.require_committed, repo_root=cfg.repo_root)
        if _d(frame.index[-1]) < LOCKED_START:
            raise WindowError("locked mode: the frame has no bars from 2023-01-01")
        window = (LOCKED_START, min(_d(frame.index[-1]), LOCKED_END))
        warm_lo = LOCKED_START - dt.timedelta(days=WARMUP_DAYS)
        frame_run = _slice(frame, warm_lo)
        exec_run = _slice(exec_frame, warm_lo)
        dev_frame = _slice(frame, None, DEV_END)
        dev_exec = _slice(exec_frame, None, DEV_END)
        consume_locked_slot(cfg.ledger_path, spec_freeze)                     # BEFORE any locked outcome exists
    else:
        window = (_d(frame.index[0]), _d(frame.index[-1]))
        frame_run, exec_run, dev_frame, dev_exec = frame, exec_frame, frame, exec_frame
    res = BenchResult("COMPLETE", cfg.mode, name, cfg.data_source, window,
                      freeze={k: spec_freeze[k] for k in ("family", "name", "frozen_on", "freeze_sha256", "verdict_rule")} if spec_freeze else {})
    acct = AccountSpec(cfg.equity, cfg.spec, cfg.budget, cfg.gap_k, cfg.typical_gap_points)

    # 1. idea card
    res.idea = idea_card_check(idea, dev_frame, cfg.spec, cfg.profile)
    res.idea["card"] = {"name": idea.name, "hypothesis": idea.hypothesis, "hold_days": idea.hold_days, "trades_per_year": idea.trades_per_year,
                        "variants": idea.variants}
    if res.idea["verdict"] == "KILL" and not cfg.continue_on_kill:
        res.status = "STOPPED_KILL"
        res.notes.append("Stopped at step 1: the break-even check says KILL. No strategy code was evaluated (skill futuresbacktester-break-even-check).")
        res.markdown = render_markdown(res)
        _trial(cfg, res, idea, params)
        return res

    # 2. causality gate (DEV part only: it is a property of the code)
    src = None
    mod = sys.modules.get(strategy_cls.__module__)
    if mod is not None:
        try:
            src = inspect.getsource(mod)
        except (OSError, TypeError):
            src = None
    cuts = cfg.cuts or G._default_cuts(len(dev_frame))[:6]
    rep = G.run_gate(raw, _plain(dev_frame), acct, source=src, name=name, cuts=cuts, fixed_qty=1, economics="report", profile=cfg.profile,
                     econ_frame=dev_exec)
    res.gate = {"integrity": rep.integrity, "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in rep.checks]}
    if rep.integrity == "FAIL":
        res.status = "STOPPED_CAUSALITY"
        res.notes.append("Stopped at step 2: the causality gate FAILED. Fix the strategy; a result from a non-causal strategy is not reported.")
        res.markdown = render_markdown(res)
        _trial(cfg, res, idea, params)
        return res
    if rep.integrity == "PENDING_T15":
        res.notes.append("Causality gate: every runnable check passed; the replay through the real EodPipeline is PENDING (the T15 hook "
                         "`futuresbacktester.gate.EOD_PIPELINE_REPLAY` is not set). This is not a full PASS.")

    # 3. sizing feasibility (DEV entries)
    res.sizing = sizing_feasibility(bind(_plain(dev_frame)), _plain(dev_frame), acct, dev_exec)

    # 4. backtests
    bt_frame = exec_run if exec_run is not None else frame_run
    lo = window[0] if cfg.mode == "locked" else None
    for label, fixed in (("sized", None), ("one_lot", 1)):
        runs = {s: run_swing(bt_frame, bind(_plain(bt_frame))(), SwingRealism.from_scenario(s, cfg.profile), acct, fixed_qty=fixed) for s in SCENARIO_NAMES}
        res.backtests[label] = {}
        for s, r in runs.items():
            lo_ = lo or _d(r.marks.index[0])
            st = drift_neutral(r, frame_run, cfg.spec.multiplier, lo_)
            st["rejections"] = {}
            for rj in r.rejections:
                if rj[0] >= lo_:
                    st["rejections"][rj[1]] = st["rejections"].get(rj[1], 0) + 1
            res.backtests[label][s] = st
        if label == "one_lot":
            r = runs["STRESS"]
            lo_ = lo or _d(r.marks.index[0])
            keep = np.array([d >= lo_ for d in r.marks.index])
            pn = r.marks["daily_pnl"].to_numpy(float)[keep]
            if len(pn) >= 10:
                res.mc = block_bootstrap_mc(pn, cfg.equity, draws=cfg.mc_draws, seed_tag=f"bench-{name}-{cfg.mode}")
    res.stats = res.backtests["one_lot"]
    if cfg.mode == "dev":
        res.notes.append("DEV exploration: nothing here is a verdict. A locked check needs a frozen spec (freeze file, committed) and is read once.")
    else:
        res.notes.append("LOCKED check: read once. The bench prints numbers only; the verdict rule frozen beforehand is quoted in the header and is applied by a human.")
    res.markdown = render_markdown(res)
    _trial(cfg, res, idea, params)
    return res


def _trial(cfg: BenchConfig, res: BenchResult, idea: IdeaCard, params: dict) -> None:
    if not cfg.trial_log or cfg.mode != "dev":
        return
    p = Path(cfg.trial_log)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = sum(1 for x in p.read_text(encoding="utf-8").splitlines() if x.strip()) if p.exists() else 0
    row = {"trial": n + 1, "strategy": res.name, "params": params, "idea": idea.name, "data": res.data_source, "status": res.status,
           "window": [str(res.window[0]), str(res.window[1])], "idea_verdict": res.idea.get("verdict"), "gate": res.gate.get("integrity")}
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")


# ---------------------------------------------------------------------------------------------------------------------- markdown
def _f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{nd}f}"


def render_markdown(r: BenchResult) -> str:
    L = []
    if r.data_source == "synthetic":
        L += ["> **SYNTHETIC DATA: plumbing test. No number in this report says anything about a real market or a real edge.**", ""]
    L += [f"# Swing bench: {r.name} ({r.mode.upper()})", "",
          f"- status: **{r.status}**",
          f"- data: {r.data_source}; window {r.window[0]}..{r.window[1]} (DEV {DEV_START}..{DEV_END}, LOCKED {LOCKED_START}..{LOCKED_END}; nothing after {LOCKED_END} is ever read)"]
    if r.freeze:
        L += [f"- frozen candidate: family `{r.freeze['family']}`, name `{r.freeze['name']}`, frozen on {r.freeze['frozen_on']}, sha256 `{r.freeze['freeze_sha256'][:16]}`",
              f"- verdict rule frozen before this run (applied by a human, not by the bench): {r.freeze['verdict_rule']}"]
    L.append("")
    if r.idea:
        be = r.idea["break_even"]
        hit = be["required_hit_rate"]
        L += ["## 1. Idea-card break-even check", "",
              f"Idea: {r.idea['card']['name']} - {r.idea['card']['hypothesis']}", "",
              f"- verdict: **{r.idea['verdict']}**",
              f"- round-turn cost (STRESS model, 1 micro lot): ${_f(r.idea['cost_usd_round_turn_stress'])} = {_f(be['cost_bp'])} bp of notional",
              f"- horizon volatility ({r.idea['horizon_days']} d, DEV closes): {_f(r.idea['sigma_bp_horizon'], 0)} bp",
              f"- required IC {_f(be['required_ic'], 4)}; required hit rate {_f(hit * 100 if hit == hit else None, 1)}%; trades for t=2: {_f(be['trades_for_t2'], 0)} ({_f(be['years_for_t2'], 1)} years at {_f(be['trades_per_year'], 0)}/yr)",
              f"- {be['variants']} variant(s): adjusted t {_f(be['adjusted_t'])}, {_f(be['years_for_adjusted_t'], 1)} years"]
        L += [f"- hint: {h}" for h in be["verdict_hints"]] + [""]
    if r.gate:
        L += ["## 2. Causality gate (T10, on the DEV part)", "", f"- integrity: **{r.gate['integrity']}**", "", "| check | status | detail |", "|---|---|---|"]
        L += [f"| {c['name']} | {c['status']} | {c['detail'][:110]} |" for c in r.gate["checks"]]
        L.append("")
    if r.sizing:
        s = r.sizing
        L += ["## 3. Sizing feasibility (account ${:,.0f}, 1 micro lot, DEV entries)".format(s["equity"]), "", s["plain"], "",
              f"- entries {s['entries']}, sizable {s['sizable']}; risk budget ${_f(s['risk_budget_usd'])} per trade (widest stop for one lot: {_f(s['max_stop_points_one_lot'])} points); "
              f"initial margin of one lot (profile value, may be UNVERIFIED) ${_f(s['initial_margin_one_lot'])}",
              f"- entries blocked per limit: {s['blocked_by']}", ""]
    if r.backtests:
        L += ["## 4. Backtests (T9), net of costs", ""]
        for label, title in (("sized", "SIZED (sizer in the loop: what this account could really do)"),
                             ("one_lot", "ONE-LOT (budget bypassed: the signal alone; the statistics below use this)")):
            L += [f"### {title}", "", "| scenario | net USD | trades | max DD (MTM) USD | in position | always-long 1 lot USD | rejections |", "|---|---|---|---|---|---|---|"]
            for sc, st in r.backtests[label].items():
                L.append(f"| {sc} | {_f(st['net_usd'])} | {st['n_trades']} | {_f(st['max_dd_mtm_usd'])} | {_f(st['days_in_position_share'] * 100, 0)}% | "
                         f"{_f(st['bench_always_long_usd'])} | {st['rejections'] or '-'} |")
            L.append("")
        L += ["## 5. Drift-neutral report (ONE-LOT, every scenario)", "",
              "Alpha = intercept of strategy daily P&L regressed on always-long 1-lot daily P&L (USD per day); t robust (HC1) and clustered by ISO week.", "",
              "| scenario | alpha USD/day | t (robust) | t (week cluster) | beta | alpha USD/yr |", "|---|---|---|---|---|---|"]
        for sc, st in r.stats.items():
            a, w = st["alpha_hc"], st["alpha_week_cluster"]
            L.append(f"| {sc} | {_f(a['alpha'], 3) if a else 'n/a'} | {_f(a['t_alpha']) if a else 'n/a'} | {_f(w['t_alpha']) if w else 'n/a'} | "
                     f"{_f(a['beta'], 3) if a else 'n/a'} | {_f(st.get('alpha_usd_per_year'))} |")
        st = r.stats["STRESS"]
        L += ["", "### STRESS detail", "", "| year | net USD | trades entered |", "|---|---|---|"]
        L += [f"| {y} | {_f(v['net_usd'])} | {v['trades']} |" for y, v in st["per_year"].items()]
        ls = st["long_short"]
        sh = st["top5"]["share_of_gross_winners"]
        L += ["", "| side | trades | net USD |", "|---|---|---|", f"| long | {ls['long']['trades']} | {_f(ls['long']['net_usd'])} |",
              f"| short | {ls['short']['trades']} | {_f(ls['short']['net_usd'])} |", "",
              f"- top-5 trades: net ${_f(st['top5']['top5_net_usd'])}; share of gross winners {_f(sh * 100 if sh is not None else None, 0)}%; "
              f"net without the top 5 ${_f(st['top5']['net_without_top5_usd'])} ({st['top5']['n_trades']} closed trades)"]
        if r.mc:
            m = r.mc
            L += [f"- block-bootstrap MC ({m['draws']} draws, block {m['block']} d, STRESS one-lot): total net p5/p50/p95 = {_f(m['total_net_usd']['p5'])} / "
                  f"{_f(m['total_net_usd']['p50'])} / {_f(m['total_net_usd']['p95'])}; share positive {_f(m['share_net_positive'] * 100, 0)}%; "
                  f"share ruin ({m['ruin_fraction']:.0%}) {_f(m['share_ruin'] * 100, 1)}%"]
        L.append("")
    if r.notes:
        L += ["## Notes", ""] + [f"- {n}" for n in r.notes] + [""]
    L += ["## Limits", "",
          "- Fee and margin values come from the IBKR profile whose values are UNVERIFIED placeholders; the scenario slippage numbers are the repo's ladder, not measurements.",
          "- Alpha is a daily-P&L regression on an always-long benchmark; with few trades its t-statistic is weak evidence either way.",
          "- Placebo, plateau (neighbouring settings), regime breadth and deflated Sharpe from the research skill are NOT computed here: run them as part of the protocol.",
          "- LOCKED mode: the engine runs from 500 calendar days before 2023-01-01 as warm-up; only days and trades from 2023-01-01 are reported (a position carried in from the warm-up is possible).", ""]
    return "\n".join(L)
