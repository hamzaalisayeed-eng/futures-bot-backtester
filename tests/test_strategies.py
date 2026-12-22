"""T6: SwingStrategy interface and the three reference strategies (synthetic data only; no outcome statistics, these are plumbing fixtures)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from futuresbacktester.reference_strategies import IbsDip, TrendAtr, TurnOfMonth
from futuresbacktester.strategy import PositionState, SwingStrategy, TargetPosition, check_prefix_invariance, replay_targets

FACTORIES = {"tom": lambda: TurnOfMonth(), "ibs": lambda: IbsDip(), "trend": lambda: TrendAtr(n=50)}


def synth(n=700, seed=3, start="2019-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    c = 4000 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.003, n))
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": rng.integers(1000, 5000, n)}, index=pd.Index([d.date() for d in idx], name="day"))


FRAME = synth()


@pytest.mark.parametrize("name", FACTORIES)
def test_prefix_invariance_causal(name):
    cuts = [30, 61, 120, 333, 500, 699]
    assert check_prefix_invariance(FACTORIES[name], FRAME, cuts, garbage_seed=11) == []


@pytest.mark.parametrize("name", FACTORIES)
def test_deterministic_and_well_formed(name):
    a, sa = replay_targets(FACTORIES[name](), FRAME)
    b, sb = replay_targets(FACTORIES[name](), FRAME)
    assert a == b and sa == sb
    assert len(a) == len(FRAME)
    longs = [t for t in a if t.side == 1]
    assert 0 < len(longs) < len(a)                                             # signal COUNT sanity only
    close = FRAME["close"].to_numpy()
    for i, t in enumerate(a):
        if t.side == 1:
            assert 0 < t.stop < close[i]                                       # stop is below the decision close
        else:
            assert t.stop is None


@pytest.mark.parametrize("name", FACTORIES)
def test_warmup_is_flat(name):
    s = FACTORIES[name]()
    for k in range(1, s.warmup):
        assert s.target(FRAME.iloc[:k], PositionState()).side == 0


def test_a_lookahead_strategy_is_caught():
    class Cheater(SwingStrategy):
        """Keeps the whole frame of its run and reads tomorrow's close: the gate must fail it."""
        name = "cheater"
        warmup = 2

        def __init__(self, frame):
            self.f = frame

        def target(self, history, state):
            i = len(history) - 1
            if i + 1 < len(self.f) and self.f["close"].iloc[i + 1] > self.f["close"].iloc[i]:
                return TargetPosition(1, float(history["close"].iloc[-1]) * 0.9)
            return TargetPosition(0)

    bad = check_prefix_invariance(Cheater, FRAME, [100, 300], garbage_seed=1)
    assert any("prefix" in b for b in bad) and any("replaced" in b for b in bad)        # both checks fire


def test_a_centered_window_strategy_is_caught_by_garbage_test_only_if_it_peeks():
    class Peeker(SwingStrategy):
        """Uses a value that depends on the LAST row of whatever history it is handed AND a global running max (state leak across runs)."""
        name = "leaky"
        warmup = 2
        seen = 0                                                               # class-level: leaks between runs

        def target(self, history, state):
            type(self).seen += 1
            return TargetPosition(1, float(history["close"].iloc[-1]) * 0.9) if type(self).seen % 7 == 0 else TargetPosition(0)

    assert check_prefix_invariance(Peeker, FRAME, [100, 300]) != []             # state smuggled between runs is detected


def test_target_validation():
    with pytest.raises(ValueError):
        TargetPosition(1, None)
    with pytest.raises(ValueError):
        TargetPosition(0, 10.0)
    with pytest.raises(ValueError):
        TargetPosition(2, 10.0)
    with pytest.raises(ValueError):
        TargetPosition(1, 10.0, 0.0)


def test_turn_of_month_window_rule():
    s = TurnOfMonth(pre=1, post=3, hold=5)
    assert s._in_window(date(2024, 4, 30)) and s._in_window(date(2024, 5, 1)) and s._in_window(date(2024, 5, 3))
    assert not s._in_window(date(2024, 5, 6)) and not s._in_window(date(2024, 5, 29))
    # target stays long while any of the last `hold` sessions was in the window, then flat
    f = synth(120, seed=5, start="2024-03-01")
    flags = [any(s._in_window(d) for d in f.index[max(0, i - 4): i + 1]) for i in range(len(f))]
    tg, _ = replay_targets(TurnOfMonth(), f)
    for i, t in enumerate(tg):
        if i >= 15 and t.reason != "bad_stop":
            assert (t.side == 1) == flags[i]


def test_ibs_exit_and_trend_stop_only_tightens():
    f = synth(900, seed=9)
    tg, states = replay_targets(IbsDip(), f)
    for i in range(1, len(f)):
        if states[i].side == 1 and tg[i].side == 0:
            assert f["close"].iloc[i] > f["high"].iloc[i - 1] or states[i].bars_held >= 60
    tg2, st2 = replay_targets(TrendAtr(n=50), f)
    for i in range(1, len(f)):
        if st2[i].side == 1 and tg2[i].side == 1:
            assert tg2[i].stop >= st2[i].stop                                    # chandelier never loosens


def test_no_broker_or_sealed_data_imports():
    import ast
    from pathlib import Path
    for m in ("strategy.py", "reference_strategies.py"):
        t = ast.parse((Path(__file__).resolve().parents[1] / "futuresbacktester" / m).read_text(encoding="utf-8"))
        mods = {n.module for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module} | {a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names}
        assert not any(x.split(".")[0] in {"ib_async", "ibapi", "ib_insync", "requests", "socket"} for x in mods)
        assert not any("alltime" in x or "loader" in x for x in mods)             # strategies never touch the data stores
