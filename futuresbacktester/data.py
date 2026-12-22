"""Daily-bar data layer for swing work (T4): NQ / MNQ / ES / MES session-day bars built from the existing 1-minute all-time store.

* ONE roll rule: this module never decides a roll. The per-bar ``source_contract`` already in the store (and, for synthetic chains,
  ``futuresbacktester.data.continuous.build_continuous`` which uses ``futuresbacktester.data.roll``) is the only source; ``roll_table`` merely reads where the
  contract label changes and ``compare_roll_table`` checks it against a ``futuresbacktester.data.roll.RollSchedule``.
* Two series per symbol: ADJUSTED (``open/high/low/close``, for indicators only; its level before the last roll is synthetic) and
  UNADJUSTED (``una_*``, true traded prices of the front contract, for P&L and margin). Never use the adjusted level for P&L.
* Session day = the store's ``trading_date`` (CME trading date, Globex 18:00 ET prior day .. 17:00 ET). ``session="rth"`` keeps only the
  09:30-16:00 ET bars of the same trading date.
* NO LOOKAHEAD: ``DailyAccessor`` returns a day only once its session has ended (``available_ns``), judged by the caller's ``now_ns``.
* SEALED DATA: ``load_minutes`` refuses any request past 2026-03-12 (the project seal; the store holds bars to 2026-10-13 that this work
  must never read). Tests of the builders use synthetic arrays.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

__all__ = ["SEAL_DATE", "CAP_END_NS", "SYMBOLS", "SESSIONS", "LookaheadError", "SealError", "DailyFrame", "DailyAccessor", "load_minutes", "build_daily",
           "signal_series", "pnl_series", "roll_table", "compare_roll_table", "arrays_from_continuous", "daily_ibs"]

SEAL_DATE = 20260312                                             # last trading date that may be read by this work
CAP_END_NS = int(pd.Timestamp("2026-03-12 21:00", tz="UTC").value)   # 17:00 ET on the seal date (exclusive end of the read)
SYMBOLS = ("NQ", "MNQ", "ES", "MES")
SESSIONS = ("globex", "rth")
_NS_MIN = 60_000_000_000
_COLS = ["open", "high", "low", "close", "una_open", "una_high", "una_low", "una_close", "volume", "is_rth", "trading_date", "source_contract"]


class LookaheadError(RuntimeError):
    """A daily bar was requested before its session had ended."""


class SealError(PermissionError):
    """A read past the sealed-data cap was requested."""


# ------------------------------------------------------------------------------------------------------------------------ loading
def load_minutes(symbol: str, start: str = "2019-01-01", end_ns: int | None = None, root=None) -> dict:
    """1-minute arrays of ``symbol`` through the existing all-time store reader, hard-capped at 2026-03-12 17:00 ET."""
    if symbol not in SYMBOLS:
        raise ValueError(f"symbol must be one of {SYMBOLS}")
    hi = CAP_END_NS if end_ns is None else int(end_ns)
    if hi > CAP_END_NS:
        raise SealError(f"end_ns {hi} is after the seal cap {CAP_END_NS} (2026-03-12 17:00 ET); this work may not read later bars")
    raise NotImplementedError("real-data loading is not part of this package; build DailyFrame objects from your own arrays (see build_daily)")


# ------------------------------------------------------------------------------------------------------------------------ building
@dataclass(frozen=True)
class DailyFrame:
    """Session-day bars. ``df`` is indexed by ``day`` (``datetime.date``), sorted, one row per trading date.

    Columns: open high low close (ADJUSTED, all bars of the day, for indicators), u_open u_high u_low u_close (UNADJUSTED, built ONLY from the
    bars of the contract that is front at the session close, so a roll that happens inside a Globex day never mixes two contracts' prices),
    volume, n_bars, contract (front contract at the session close), first_contract, mixed (True when the day contains a roll), start_ns,
    end_ns (last 1m bar end), available_ns (the earliest instant the day may be used).
    ``rolls`` = every contract switch found in the minute stream (see ``roll_table``).
    """

    symbol: str
    session: str
    df: pd.DataFrame
    rolls: pd.DataFrame = None

    def __len__(self) -> int:
        return len(self.df)


def _session_end_ns(days: pd.DatetimeIndex, session: str) -> np.ndarray:
    hour = 17 if session == "globex" else 16
    ends = (days + pd.Timedelta(hours=hour)).tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward")
    return ends.tz_convert("UTC").asi8.astype(np.int64)


def build_daily(minutes: dict, symbol: str, session: str = "globex") -> DailyFrame:
    """Resample 1-minute arrays (keys as in the all-time store) to session-day bars. Pure and deterministic."""
    if session not in SESSIONS:
        raise ValueError(f"session must be one of {SESSIONS}")
    ts = np.asarray(minutes["ts_ns"], np.int64)
    if len(ts) and np.any(np.diff(ts) <= 0):
        raise ValueError("ts_ns must be strictly increasing")
    keep = np.asarray(minutes["is_rth"], bool) if session == "rth" else np.ones(len(ts), bool)
    sc_all = minutes.get("source_contract")
    sc_all = np.asarray(sc_all, dtype=object) if sc_all is not None else np.full(len(ts), "", dtype=object)
    rolls = _find_rolls(minutes, ts, sc_all)
    df = pd.DataFrame({"td": np.asarray(minutes["trading_date"], np.int64)[keep], "ts": ts[keep],
                       **{k: np.asarray(minutes[k], float)[keep] for k in ("open", "high", "low", "close", "una_open", "una_high", "una_low", "una_close")},
                       "volume": np.asarray(minutes["volume"], float)[keep], "sc": sc_all[keep]})
    g = df.groupby("td", sort=True)
    df["last_sc"] = g["sc"].transform("last")
    u = df[df["sc"] == df["last_sc"]].groupby("td", sort=True)       # unadjusted: final contract of the day only
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
        "u_open": u["una_open"].first(), "u_high": u["una_high"].max(), "u_low": u["una_low"].min(), "u_close": u["una_close"].last(),
        "volume": g["volume"].sum().astype(np.int64), "n_bars": g.size().astype(np.int64),
        "contract": g["sc"].last().astype(str), "first_contract": g["sc"].first().astype(str),
        "start_ns": g["ts"].first(), "end_ns": g["ts"].last() + _NS_MIN})
    out["mixed"] = out["contract"] != out["first_contract"]
    days = pd.to_datetime(out.index.astype(str), format="%Y%m%d")
    nominal = _session_end_ns(days, session)
    out["available_ns"] = np.maximum(nominal, out["end_ns"].to_numpy())
    out.index = pd.Index([d.date() for d in days], name="day")
    return DailyFrame(symbol, session, out, rolls)


def _find_rolls(minutes: dict, ts: np.ndarray, sc: np.ndarray) -> pd.DataFrame:
    cols = ["roll_date", "first_day", "from_contract", "to_contract", "switch_ts_ns", "gap_points", "roll_ratio"]
    if len(ts) < 2:
        return pd.DataFrame(columns=cols)
    i = np.where((sc[1:] != sc[:-1]) & (sc[:-1] != "") & (sc[1:] != ""))[0] + 1
    uo, uc = np.asarray(minutes["una_open"], float), np.asarray(minutes["una_close"], float)
    ao, ac = np.asarray(minutes["open"], float), np.asarray(minutes["close"], float)
    td = np.asarray(minutes["trading_date"], np.int64)
    rows = []
    for k in i:
        rd = pd.Timestamp(int(ts[k - 1]), tz="UTC").date()          # last UTC date of the old contract: the roll.py meaning of roll_date
        fd = pd.to_datetime(str(int(td[k])), format="%Y%m%d").date()
        rows.append({"roll_date": rd, "first_day": fd, "from_contract": str(sc[k - 1]), "to_contract": str(sc[k]), "switch_ts_ns": int(ts[k]),
                     "gap_points": float(uo[k] - uc[k - 1]), "roll_ratio": float((uo[k] / uc[k - 1]) / (ao[k] / ac[k - 1]))})
    return pd.DataFrame(rows, columns=cols)


def signal_series(frame: DailyFrame, method: str = "ratio") -> pd.DataFrame:
    """ADJUSTED OHLCV for indicators. The store is ratio-adjusted; any other method is not available from it."""
    if method != "ratio":
        raise NotImplementedError("the all-time store is ratio-adjusted; only method='ratio' can be served")
    return frame.df[["open", "high", "low", "close", "volume"]].copy()


def pnl_series(frame: DailyFrame) -> pd.DataFrame:
    """UNADJUSTED per-contract prices (true traded levels) plus the contract label, for P&L and margin."""
    d = frame.df[["u_open", "u_high", "u_low", "u_close", "volume", "contract"]].rename(
        columns={"u_open": "open", "u_high": "high", "u_low": "low", "u_close": "close"})
    return d.copy()


def daily_ibs(frame: DailyFrame) -> pd.Series:
    """Internal bar strength (close - low) / (high - low) of the completed daily bar (adjusted series; NaN when high == low)."""
    h, lo, c = frame.df["high"], frame.df["low"], frame.df["close"]
    rng = (h - lo).where(h > lo)
    return ((c - lo) / rng).rename("ibs")


def roll_table(frame: DailyFrame) -> pd.DataFrame:
    """One row per contract switch in the minute stream (a copy).

    ``roll_date`` = UTC date of the last bar of the old contract, the same meaning as ``RollEvent.roll_date`` in ``futuresbacktester.data.roll``;
    ``first_day`` = session day of the first bar of the new contract (it can be a Globex day that started on the old contract, see ``mixed``);
    ``gap_points`` = unadjusted open of the first new-contract minute minus unadjusted close of the last old-contract minute (adjacent minutes,
    so this is the contract spread, not an overnight move); ``roll_ratio`` = that unadjusted ratio divided by the adjusted one (~1 + spread).
    A P&L engine holding through a switch must book ``gap_points`` explicitly (or roll the position), never as profit.
    """
    return frame.rolls.copy()


def compare_roll_table(table: pd.DataFrame, schedule) -> list[str]:
    """Differences between ``roll_table`` and a ``futuresbacktester.data.roll.RollSchedule`` (empty list = identical roll dates and contract labels)."""
    want = [(e.roll_date, e.from_contract.label, e.to_contract.label) for e in schedule.events]
    got = [(r.roll_date, r.from_contract, r.to_contract) for r in table.itertuples()]
    return [] if want == got else [f"roll.py: {want}", f"table: {got}"]


def arrays_from_continuous(series) -> dict:
    """Adapter: a ``futuresbacktester.data.continuous.ContinuousSeries`` -> store-style minute arrays (``trading_date`` = UTC date; RTH = all bars)."""
    a, u = series.adjusted, series.unadjusted
    ts = a["ts_utc"].astype("int64").to_numpy() if str(a["ts_utc"].dtype).startswith("int") else pd.DatetimeIndex(a["ts_utc"]).asi8
    td = (pd.DatetimeIndex(a["ts_utc"]).year * 10000 + pd.DatetimeIndex(a["ts_utc"]).month * 100 + pd.DatetimeIndex(a["ts_utc"]).day).to_numpy()
    return {"ts_ns": ts.astype(np.int64), "open": a["open"].to_numpy(float), "high": a["high"].to_numpy(float), "low": a["low"].to_numpy(float),
            "close": a["close"].to_numpy(float), "una_open": u["open"].to_numpy(float), "una_high": u["high"].to_numpy(float),
            "una_low": u["low"].to_numpy(float), "una_close": u["close"].to_numpy(float), "volume": a["volume"].to_numpy(),
            "is_rth": np.ones(len(ts), bool), "trading_date": td.astype(np.int64), "source_contract": series.source_contract.astype(object).to_numpy()}


# ------------------------------------------------------------------------------------------------------------------------ accessor
class DailyAccessor:
    """Only ever hands out days whose session has ended at the caller-supplied ``now_ns``."""

    def __init__(self, frame: DailyFrame):
        self.frame = frame
        self._avail = frame.df["available_ns"].to_numpy()

    def n_available(self, now_ns: int) -> int:
        return int(np.searchsorted(self._avail, int(now_ns), side="right"))      # available_ns is non-decreasing

    def history(self, now_ns: int, n: int | None = None) -> pd.DataFrame:
        """Completed days at ``now_ns`` (the last ``n`` if given), a copy."""
        k = self.n_available(now_ns)
        d = self.frame.df.iloc[:k]
        return (d.iloc[-n:] if n else d).copy()

    def last_complete(self, now_ns: int) -> pd.Series | None:
        k = self.n_available(now_ns)
        return None if k == 0 else self.frame.df.iloc[k - 1]

    def get(self, day: date, now_ns: int) -> pd.Series:
        row = self.frame.df.loc[day]
        if int(row["available_ns"]) > int(now_ns):
            raise LookaheadError(f"{self.frame.symbol} {day}: session ends at {int(row['available_ns'])} > now {int(now_ns)}")
        return row
