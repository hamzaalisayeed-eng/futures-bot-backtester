"""Portfolio tools for N swing strategies sharing ONE small account.

Inputs are daily streams in USD (one per strategy): ``Stream(name, pnl, margin)`` where ``pnl`` is the strategy's daily mark-to-market P&L indexed by
day (the ``daily_pnl`` column of a ``SwingResult``) and ``margin`` is the initial margin the strategy's position needs at each close (USD, 0 when flat;
``stream_from_result`` derives it from the signed lots and the sizing spec). Days a stream lacks count as flat (0 P&L, 0 margin).

Pure functions on pandas/numpy, no I/O, no data reads. Nothing here selects or tunes anything: it describes how streams that were produced elsewhere
behave when they share capital. Margin figures are only as good as the margin numbers fed in (the T5 profile values are UNVERIFIED placeholders).

* ``correlation_matrix``: Pearson (or Spearman) correlation of the daily P&L streams over their common days, plus the correlation on days when BOTH
  were active (non-zero P&L), which is what matters for two strategies that are mostly flat.
* ``combine`` / ``combined_drawdown``: the sum of the streams on one account: equity path, maximum drawdown in USD and % of the peak, longest time under
  water, and the diversification ratio (combined max drawdown / sum of the stand-alone max drawdowns; < 1 means the streams diversify).
* ``margin_usage``: total margin over time against the combined equity: peak, share of days above a limit, and the days on which the account could not
  carry the combined margin at all (margin > equity).
* ``portfolio_report`` / ``render_markdown``: all of it in one dict and a markdown table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from futuresbacktester.sizing import SizingSpec

__all__ = ["Stream", "stream_from_result", "align", "correlation_matrix", "combine", "combined_drawdown", "margin_usage", "portfolio_report", "render_markdown"]


@dataclass(frozen=True)
class Stream:
    name: str
    pnl: pd.Series                     # daily USD, index = day
    margin: Optional[pd.Series] = None  # initial margin in USD at each close; None = unknown (margin tools then refuse)
    weight: float = 1.0                # scale of the stream on the shared account (1 = as simulated)

    def __post_init__(self):
        if not self.name:
            raise ValueError("a stream needs a name")
        if self.weight < 0:
            raise ValueError("weight must be >= 0")
        if not self.pnl.index.is_unique:
            raise ValueError(f"{self.name}: duplicate days")


def stream_from_result(result, spec: SizingSpec, name: Optional[str] = None, weight: float = 1.0) -> Stream:
    """From a ``futuresbacktester.backtest.SwingResult``: P&L = daily_pnl; margin = |signed lots at the close| x initial margin of one lot."""
    m = result.marks
    return Stream(name or result.strategy, m["daily_pnl"].astype(float), m["position"].abs().astype(float) * float(spec.initial_margin), weight)


def align(streams: Sequence[Stream]) -> tuple:
    """(pnl frame, margin frame or None) on the union of days, missing days = 0, weights applied."""
    if not streams:
        raise ValueError("no streams")
    names = [s.name for s in streams]
    if len(set(names)) != len(names):
        raise ValueError("stream names must be unique")
    idx = sorted(set().union(*[set(s.pnl.index) for s in streams]))
    pnl = pd.DataFrame({s.name: s.pnl.reindex(idx).fillna(0.0).astype(float) * s.weight for s in streams}, index=idx)
    if all(s.margin is not None for s in streams):
        mg = pd.DataFrame({s.name: s.margin.reindex(idx).fillna(0.0).astype(float) * s.weight for s in streams}, index=idx)
    else:
        mg = None
    return pnl, mg


def correlation_matrix(streams: Sequence[Stream], method: str = "pearson", min_overlap: int = 30) -> dict:
    """``{"all_days": DataFrame, "both_active": DataFrame, "n_both_active": DataFrame}``. A pair with fewer than ``min_overlap`` usable days, or a
    constant stream, gives NaN (never a made-up number)."""
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be pearson or spearman")
    pnl, _ = align(streams)
    names = list(pnl.columns)
    allc = pd.DataFrame(np.nan, index=names, columns=names)
    act = allc.copy()
    nact = pd.DataFrame(0, index=names, columns=names)

    def corr(a, b):
        if len(a) < min_overlap or np.std(a) == 0 or np.std(b) == 0:
            return np.nan
        if method == "spearman":
            a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
        return float(np.corrcoef(a, b)[0, 1])

    for i in names:
        for j in names:
            a, b = pnl[i].to_numpy(), pnl[j].to_numpy()
            allc.loc[i, j] = 1.0 if i == j and np.std(a) > 0 and len(a) >= min_overlap else corr(a, b)
            both = (a != 0) & (b != 0)
            nact.loc[i, j] = int(both.sum())
            act.loc[i, j] = corr(a[both], b[both])
    return {"all_days": allc, "both_active": act, "n_both_active": nact}


def combine(streams: Sequence[Stream], equity0: float) -> pd.DataFrame:
    """The streams summed on one account: columns pnl, equity, peak, drawdown_usd, drawdown_pct (of the peak equity)."""
    if equity0 <= 0:
        raise ValueError("equity0 must be positive")
    pnl, _ = align(streams)
    total = pnl.sum(axis=1)
    eq = equity0 + total.cumsum()
    peak = np.maximum.accumulate(np.maximum(eq.to_numpy(), equity0))
    out = pd.DataFrame({"pnl": total, "equity": eq, "peak": peak}, index=pnl.index)
    out["drawdown_usd"] = out["peak"] - out["equity"]
    out["drawdown_pct"] = out["drawdown_usd"] / out["peak"] * 100.0
    return out


def _max_dd(p: np.ndarray, eq0: float) -> float:
    e = np.r_[eq0, eq0 + np.cumsum(p)]
    return float((np.maximum.accumulate(e) - e).max())


def combined_drawdown(streams: Sequence[Stream], equity0: float) -> dict:
    c = combine(streams, equity0)
    pnl, _ = align(streams)
    stand = {n: _max_dd(pnl[n].to_numpy(), equity0) for n in pnl.columns}
    dd = c["drawdown_usd"].to_numpy()
    i = int(np.argmax(dd)) if len(dd) else 0
    under = (dd > 0).astype(int)
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    total_stand = sum(stand.values())
    return {"max_dd_usd": float(dd.max()) if len(dd) else 0.0, "max_dd_pct": float(c["drawdown_pct"].max()) if len(dd) else 0.0,
            "trough_day": c.index[i] if len(dd) else None, "longest_underwater_days": int(longest),
            "standalone_max_dd_usd": stand, "sum_standalone_max_dd_usd": float(total_stand),
            "diversification_ratio": (float(dd.max()) / total_stand) if total_stand > 0 else None,
            "net_usd": float(c["pnl"].sum()), "final_equity": float(c["equity"].iloc[-1]) if len(c) else equity0}


def margin_usage(streams: Sequence[Stream], equity0: float, limit_pct: float = 50.0) -> dict:
    """Total margin against the combined equity. ``limit_pct`` = the share of equity the user wants margin to stay below (e.g. 100 - margin_buffer_pct
    of the risk budget). Refuses streams without margin data."""
    pnl, mg = align(streams)
    if mg is None:
        raise ValueError("every stream needs margin data for margin_usage")
    c = combine(streams, equity0)
    total = mg.sum(axis=1)
    share = total / c["equity"].where(c["equity"] > 0)
    n_pos = (mg > 0).sum(axis=1)
    over = share > limit_pct / 100.0
    short = total > c["equity"]
    return {"peak_margin_usd": float(total.max()), "peak_margin_pct_of_equity": float(np.nanmax(share.to_numpy()) * 100.0) if len(share) else 0.0,
            "mean_margin_when_in_use_usd": float(total[total > 0].mean()) if (total > 0).any() else 0.0,
            "share_days_margin_in_use": float((total > 0).mean()), "limit_pct": float(limit_pct), "days_over_limit": int(over.sum()),
            "share_days_over_limit": float(over.mean()), "days_margin_exceeds_equity": int(short.sum()),
            "first_day_margin_exceeds_equity": (short[short].index[0] if short.any() else None),
            "max_concurrent_positions": int(n_pos.max()), "days_with_2plus_positions": int((n_pos >= 2).sum())}


def portfolio_report(streams: Sequence[Stream], equity0: float, margin_limit_pct: float = 50.0, method: str = "pearson") -> dict:
    out = {"names": [s.name for s in streams], "equity0": float(equity0), "correlation": correlation_matrix(streams, method), "drawdown": combined_drawdown(streams, equity0)}
    out["margin"] = margin_usage(streams, equity0, margin_limit_pct) if all(s.margin is not None for s in streams) else None
    return out


def _f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{nd}f}"


def render_markdown(rep: dict) -> str:
    L = [f"# Portfolio of {len(rep['names'])} stream(s) on one ${rep['equity0']:,.0f} account", "", "## Correlation of daily P&L (all days)", ""]
    m = rep["correlation"]["all_days"]
    L += ["| | " + " | ".join(m.columns) + " |", "|---|" + "---|" * len(m.columns)]
    L += [f"| {i} | " + " | ".join(_f(v) for v in m.loc[i]) + " |" for i in m.index]
    L += ["", "## Correlation on days when both were active (non-zero P&L)", ""]
    a, n = rep["correlation"]["both_active"], rep["correlation"]["n_both_active"]
    L += ["| | " + " | ".join(a.columns) + " |", "|---|" + "---|" * len(a.columns)]
    L += [f"| {i} | " + " | ".join(f"{_f(a.loc[i, j])} (n={n.loc[i, j]})" for j in a.columns) + " |" for i in a.index]
    d = rep["drawdown"]
    L += ["", "## Combined drawdown", "", f"- max drawdown ${_f(d['max_dd_usd'])} ({_f(d['max_dd_pct'])}% of the peak), trough {d['trough_day']}, longest time under water {d['longest_underwater_days']} days",
          f"- stand-alone max drawdowns: " + ", ".join(f"{k} ${_f(v)}" for k, v in d["standalone_max_dd_usd"].items()) + f" (sum ${_f(d['sum_standalone_max_dd_usd'])})",
          f"- diversification ratio (combined / sum of stand-alone; below 1 = streams diversify): {_f(d['diversification_ratio'], 3)}",
          f"- combined net ${_f(d['net_usd'])}, final equity ${_f(d['final_equity'])}"]
    mg = rep["margin"]
    if mg:
        L += ["", "## Combined margin on the account", "",
              f"- peak margin ${_f(mg['peak_margin_usd'])} = {_f(mg['peak_margin_pct_of_equity'])}% of equity; margin in use on {_f(mg['share_days_margin_in_use'] * 100, 0)}% of days",
              f"- days above the {_f(mg['limit_pct'], 0)}% limit: {mg['days_over_limit']} ({_f(mg['share_days_over_limit'] * 100, 1)}%)",
              f"- days the combined margin exceeds the whole equity (the account could not hold it): {mg['days_margin_exceeds_equity']}"
              + (f", first on {mg['first_day_margin_exceeds_equity']}" if mg["first_day_margin_exceeds_equity"] is not None else ""),
              f"- most positions at once: {mg['max_concurrent_positions']}; days with 2 or more: {mg['days_with_2plus_positions']}"]
    L += ["", "Margin figures are only as good as the margin inputs (the IBKR profile values are UNVERIFIED placeholders). Daily P&L is mark-to-market; "
          "days a stream lacks count as flat.", ""]
    return "\n".join(L)
