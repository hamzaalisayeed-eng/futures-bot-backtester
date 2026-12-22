"""T9: swing backtester. Synthetic bars only; no outcome statistic of any reference strategy is asserted (structure and arithmetic only)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from futuresbacktester.backtest import AccountSpec, SwingRealism, block_bootstrap_mc, run_scenarios, run_swing
from futuresbacktester.config import RiskBudget
from futuresbacktester.fees import load_fee_profile
from futuresbacktester.reference_strategies import IbsDip
from futuresbacktester.sizing import SizingSpec
from futuresbacktester.strategy import SwingStrategy, TargetPosition

MES = SizingSpec("MES", 5.0, 1000.0, 900.0, 0.25)
ACCT = AccountSpec(5000.0, MES)
BUDGET = RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5)


class Scripted(SwingStrategy):
    """Returns the latest target scripted at or before len(history); flat before the first key."""
    name = "scripted"

    def __init__(self, script):
        self.script = script

    def target(self, history, state):
        ks = [k for k in self.script if k <= len(history)]
        return self.script[max(ks)] if ks else TargetPosition(0)          # keeps the last scripted target until the next key


def mkframe(rows, start=dt.date(2024, 1, 3), contracts=None, gaps=None):
    """rows: (o, h, l, c); consecutive weekdays from start."""
    days, d = [], start
    while len(days) < len(rows):
        if d.weekday() < 5:
            days.append(d)
        d += dt.timedelta(days=1)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.Index(days, name="day"))
    df["volume"] = 1000
    if contracts is not None:
        df["contract"] = contracts
    if gaps is not None:
        df["roll_gap"] = gaps
    return df


def model(**kw):
    return SwingRealism(name="T", **kw)


# --------------------------------------------------------------------------------------------- realism OFF == vectorised reference
class Flipper(SwingStrategy):
    name = "flipper"

    def target(self, history, state):
        c = history["close"].to_numpy()
        if len(c) < 2:
            return TargetPosition(0)
        return TargetPosition(1, c[-1] * 0.5) if c[-1] > c[-2] else TargetPosition(-1, c[-1] * 1.5)


def synth_frame(n=400, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    c = 4000 * np.exp(np.cumsum(rng.normal(0, 0.011, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.004, n))
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1000}, index=pd.Index([d.date() for d in idx], name="day"))


def test_realism_off_equals_vectorised_reference_1e9():
    fr = synth_frame()
    res = run_swing(fr, Flipper(), SwingRealism.off(), ACCT, fixed_qty=1)
    assert res.rejections == [] and all(t["exit_reason"] in ("signal", "open") for t in res.trades)     # stops never touched
    o, c = fr["open"].to_numpy(), fr["close"].to_numpy()
    dec = np.zeros(len(c))                                   # decision at close i
    dec[1:] = np.where(c[1:] > c[:-1], 1.0, -1.0)
    held = np.r_[0.0, dec[:-1]]                              # position held during day i
    prev_held = np.r_[0.0, held[:-1]]
    prev_close = np.r_[c[0], c[:-1]]
    ref = 5.0 * (prev_held * (o - prev_close) + held * (c - o))
    assert np.max(np.abs(res.daily_pnl() - ref)) < 1e-9
    assert abs(res.marks["equity"].iloc[-1] - (5000.0 + ref.sum())) < 1e-9
    assert res.net_usd == pytest.approx(ref.sum(), abs=1e-9) and res.gross_usd == pytest.approx(res.net_usd, abs=1e-9)
    assert all(v == 0 for v in res.costs.values())


def test_no_same_bar_fill_and_last_decision_dropped():
    fr = mkframe([(100, 101, 99, 100), (100, 102, 99, 101), (101, 103, 100, 102)])
    res = run_swing(fr, Scripted({1: TargetPosition(1, 50.0), 2: TargetPosition(1, 50.0), 3: TargetPosition(0)}), SwingRealism.off(), ACCT, fixed_qty=1)
    assert [f[0] for f in res.fills] == [fr.index[1]]                     # day-0 decision fills at day-1 open; last-day decision never fills
    fr2 = mkframe([(100, 101, 99, 100), (103, 104, 102, 103), (103, 104, 102, 103)])
    r2 = run_swing(fr2, Scripted({1: TargetPosition(1, 50.0)}), SwingRealism.off(), ACCT, fixed_qty=1)
    assert r2.fills[0][4] == 103.0


# --------------------------------------------------------------------------------------------- gap through stop (hand computed)
GAPFR = [(100, 101, 99, 100), (100, 102, 99, 101), (100, 103, 99, 102), (90, 92, 88, 91), (91, 92, 90, 91)]


def test_gap_through_stop_fills_at_open_not_stop():
    fr = mkframe(GAPFR)
    res = run_swing(fr, Scripted({2: TargetPosition(1, 95.0)}), model(commission_per_side=1.0), ACCT, fixed_qty=1)
    t = res.trades[0]
    assert t["exit_reason"] == "gap_stop" and t["entry_px"] == 100.0 and t["exit_px"] == 90.0                 # open 90, NOT the 95 stop
    assert t["price_pnl_usd"] == pytest.approx(-50.0) and t["fees_usd"] == 2.0 and t["net_usd"] == pytest.approx(-52.0)
    assert res.marks["equity"].iloc[-1] == pytest.approx(4948.0)
    assert res.fills[-1][1:] == ("stop", -1, 1, 90.0, "gap_stop")
    assert res.marks["position"].iloc[-1] == 0


def test_gap_through_stop_with_spread_and_open_extra_slippage():
    fr = mkframe(GAPFR)
    m = model(commission_per_side=1.0, spread_ticks={"open": 2.0, "regular": 0.0}, open_extra_ticks=2.0)
    t = run_swing(fr, Scripted({2: TargetPosition(1, 95.0)}), m, ACCT, fixed_qty=1).trades[0]
    assert t["entry_px"] == 100.25 and t["exit_px"] == pytest.approx(89.25)                   # half spread 1 tick in, 1 + 2 ticks out
    assert t["price_pnl_usd"] == pytest.approx(-55.0) and t["slippage_usd"] == pytest.approx(5.0)
    assert t["net_usd"] == pytest.approx(-57.0)
    r = run_swing(fr, Scripted({2: TargetPosition(1, 95.0)}), m, ACCT, fixed_qty=1)
    assert r.gross_usd == pytest.approx(-50.0) and r.net_usd == pytest.approx(-57.0)          # gross = unslipped, costless


def test_intrabar_stop_fills_at_stop_minus_slippage_and_worse_of_variant():
    rows = [(100, 101, 99, 100), (100, 102, 99, 101), (100, 103, 99, 102), (96, 97, 94, 95), (95, 96, 94, 95)]
    m = model(stop_slippage_ticks=1.0)
    t = run_swing(mkframe(rows), Scripted({2: TargetPosition(1, 95.0)}), m, ACCT, fixed_qty=1).trades[0]
    assert t["exit_reason"] == "stop" and t["exit_px"] == pytest.approx(94.75)
    rows[3] = (94.9, 96, 94, 95)                                          # opens a hair under the stop: a gap
    base = run_swing(mkframe(rows), Scripted({2: TargetPosition(1, 95.0)}), model(stop_slippage_ticks=1.0), ACCT, fixed_qty=1).trades[0]
    worse = run_swing(mkframe(rows), Scripted({2: TargetPosition(1, 95.0)}), model(stop_slippage_ticks=1.0, gap_fill="worse_of_open_and_stop"),
                      ACCT, fixed_qty=1).trades[0]
    assert base["exit_reason"] == worse["exit_reason"] == "gap_stop"
    assert base["exit_px"] == pytest.approx(94.9) and worse["exit_px"] == pytest.approx(94.75)


def test_entry_rejected_when_stop_is_through_the_open():
    rows = [(100, 101, 99, 100), (94, 96, 93, 95), (95, 96, 94, 95)]
    res = run_swing(mkframe(rows), Scripted({1: TargetPosition(1, 95.0)}), SwingRealism.off(), ACCT, fixed_qty=1)
    assert res.trades == [] and res.rejections[0][1] == "stop_through_at_fill"


def test_short_gap_stop_and_tighten_only():
    rows = [(100, 101, 99, 100), (100, 101, 98, 99), (99, 100, 97, 98), (98, 99, 97, 98), (110, 111, 108, 109)]
    class S(Scripted):
        pass
    sc = {1: TargetPosition(-1, 104.0), 2: TargetPosition(-1, 106.0),            # looser stop: ignored
          3: TargetPosition(-1, 101.0)}                                           # tighter: taken
    res = run_swing(mkframe(rows), S(sc), SwingRealism.off(), ACCT, fixed_qty=1)
    t = res.trades[0]
    assert t["side"] == -1 and t["exit_reason"] == "gap_stop" and t["exit_px"] == 110.0
    assert t["price_pnl_usd"] == pytest.approx(5.0 * (100.0 - 110.0))


# --------------------------------------------------------------------------------------------- roll
def test_roll_gap_is_not_profit_and_roll_cost_is_charged():
    rows = [(100, 101, 99, 100), (100, 102, 99, 101), (101, 102, 99, 100), (111, 114, 110, 113), (113, 114, 112, 113)]
    fr = mkframe(rows, contracts=["A", "A", "A", "B", "B"], gaps=[0, 0, 0, 10.0, 0])
    m = model(commission_per_side=1.0, roll_cost_ticks=2.0)
    res = run_swing(fr, Scripted({1: TargetPosition(1, 50.0)}), m, ACCT, fixed_qty=1)
    # +5 (100->101), -5 (101->100), +15 (ref 100+10=110 -> 113), 0
    assert res.trades[0]["price_pnl_usd"] == pytest.approx(15.0)                       # a phantom 50 USD would show up as 65
    assert res.trades[0]["roll_usd"] == pytest.approx(2 * 0.25 * 5 + 2 * 1.0)         # 2 ticks x 0.25 x 5 + two sides of fees = 4.5
    assert res.marks["equity"].iloc[-1] == pytest.approx(5000 + 15 - 1.0 - 4.5)
    assert res.trades[0]["exit_reason"] == "open"
    nogap = run_swing(mkframe(rows, contracts=["A"] * 5), Scripted({1: TargetPosition(1, 50.0)}), m, ACCT, fixed_qty=1)
    assert nogap.trades[0]["price_pnl_usd"] == pytest.approx(65.0) and nogap.trades[0]["roll_usd"] == 0.0   # same bars without the gap column: phantom 50


def test_roll_shifts_the_working_stop_with_the_gap():
    rows = [(100, 101, 99, 100), (100, 102, 99, 101), (101, 102, 99, 100), (111, 114, 109.5, 112), (112, 113, 108, 109)]
    fr = mkframe(rows, contracts=["A", "A", "A", "B", "B"], gaps=[0, 0, 0, 10.0, 0])
    res = run_swing(fr, Scripted({1: TargetPosition(1, 98.5)}), SwingRealism.off(), ACCT, fixed_qty=1)
    # stop 98.5 on contract A = 108.5 on B: day 3 low 109.5 does not hit, day 4 low 108 does
    t = res.trades[0]
    assert t["exit_reason"] == "stop" and t["exit_day"] == fr.index[4] and t["exit_px"] == pytest.approx(108.5)


# --------------------------------------------------------------------------------------------- commission, financing
def test_commission_hand_computed():
    rows = [(100, 101, 99, 100)] * 4
    res = run_swing(mkframe(rows), Scripted({1: TargetPosition(1, 50.0), 2: TargetPosition(0)}), model(commission_per_side=0.5, exchange_fee_per_side=0.1),
                    ACCT, fixed_qty=3)
    t = res.trades[0]
    assert t["exit_reason"] == "signal" and t["fees_usd"] == pytest.approx(3 * 0.6 * 2) and t["net_usd"] == pytest.approx(-3.6)
    assert res.net_usd == pytest.approx(-3.6) and res.costs["fees"] == pytest.approx(3.6)


def test_financing_and_margin_carry_hand_computed_over_a_weekend():
    # Wed d0 decision, Thu entry; closes held: Thu, Fri, Mon, Tue. Accrual days: Fri 1, Mon 3, Tue 1.
    rows = [(100, 100, 100, 100)] * 5
    m = model(financing_apr=0.05, margin_carry_apr=0.02)
    res = run_swing(mkframe(rows, start=dt.date(2024, 1, 3)), Scripted({1: TargetPosition(1, 50.0)}), m, ACCT, fixed_qty=2)
    per_day = (0.05 * (2 * 100 * 5) + 0.02 * (2 * 1000.0)) / 365.0                     # (50 + 40) / 365
    assert res.trades[0]["financing_usd"] == pytest.approx(per_day * 5)
    assert res.marks["equity"].iloc[-1] == pytest.approx(5000 - per_day * 5)
    assert res.marks["daily_pnl"].iloc[3] == pytest.approx(-per_day * 3)               # Monday: 3 calendar days


# --------------------------------------------------------------------------------------------- sizing in the loop, scenarios, MTM drawdown
def test_trade_the_sizer_rejects_is_refused_with_reason():
    rows = [(6000, 6010, 5990, 6000), (6000, 6010, 5990, 6000), (6000, 6010, 5990, 6000)]
    tiny = AccountSpec(1000.0, SizingSpec("MES", 5.0, 1000.0, 900.0), BUDGET)
    res = run_swing(mkframe(rows), Scripted({1: TargetPosition(1, 5900.0)}), SwingRealism.off(), tiny)         # 100 pts x 5 = 500 USD risk vs 10 USD budget
    assert res.trades == [] and res.rejections[0][1] == "risk_too_small_for_1_lot"
    ok = AccountSpec(5000.0, SizingSpec("MES", 5.0, 1000.0, 900.0), RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5))
    res2 = run_swing(mkframe(rows), Scripted({1: TargetPosition(1, 5995.0)}), SwingRealism.off(), ok)            # 5 pts x 5 = 25 USD -> 2 lots
    assert res2.rejections == [] and res2.fills[0][3] == 2


def synth_prices_for_scen():
    return synth_frame(900, seed=9)


def test_scenario_ordering_base_ge_realistic_ge_stress_net():
    prof = load_fee_profile("example_fee_profile")
    fr = synth_prices_for_scen()
    for kw in ({"fixed_qty": 1}, {"fixed_qty": 2}):
        r = run_scenarios(fr, lambda: IbsDip(), ACCT, prof, **kw)
        assert len(r["BASE"].trades) == len(r["STRESS"].trades) > 5                        # same trades, only the costs differ
        assert r["BASE"].net_usd >= r["REALISTIC"].net_usd >= r["STRESS"].net_usd
        assert r["BASE"].net_usd > r["STRESS"].net_usd
        assert r["BASE"].gross_usd == pytest.approx(r["STRESS"].gross_usd)               # gross = identical un-slipped price P&L
    sized = run_scenarios(fr, lambda: IbsDip(), AccountSpec(5000.0, MES, RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5)), prof)
    assert sized["BASE"].net_usd >= sized["REALISTIC"].net_usd >= sized["STRESS"].net_usd


def test_identity_net_equals_equity_change_and_gross_decomposition():
    prof = load_fee_profile("example_fee_profile")
    r = run_swing(synth_frame(500, 3), IbsDip(), SwingRealism.from_scenario("STRESS", prof), ACCT, fixed_qty=1)
    assert r.marks["equity"].iloc[-1] == pytest.approx(5000 + r.net_usd)
    assert r.net_usd == pytest.approx(sum(t["net_usd"] for t in r.trades))
    assert r.gross_usd == pytest.approx(r.net_usd + sum(r.costs.values()))


def test_mtm_drawdown_exceeds_closed_trade_drawdown():
    # long from 100: marks fall to 70 then recover to 100 and the strategy exits flat: closed-trade equity never drops, MTM does
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100, 70, 70), (70, 100, 70, 100), (100, 100, 100, 100), (100, 100, 100, 100)]
    res = run_swing(mkframe(rows), Scripted({1: TargetPosition(1, 10.0), 4: TargetPosition(0)}), SwingRealism.off(), ACCT, fixed_qty=1)
    assert res.max_dd_closed == pytest.approx(0.0)
    assert res.max_dd_mtm == pytest.approx(30 * 5.0) and res.max_dd_mtm >= res.max_dd_closed


def test_deterministic_rerun_and_no_mutation_of_input():
    fr = synth_frame(300, 1)
    snap = fr.copy()
    a = run_swing(fr, IbsDip(), SwingRealism.off(), ACCT, fixed_qty=1)
    b = run_swing(fr, IbsDip(), SwingRealism.off(), ACCT, fixed_qty=1)
    pd.testing.assert_frame_equal(a.marks, b.marks)
    pd.testing.assert_frame_equal(fr, snap)


def test_block_bootstrap_mc_is_seeded_and_ordered():
    rng = np.random.default_rng(0)
    pnl = rng.normal(2.0, 40.0, 400)
    a = block_bootstrap_mc(pnl, 5000.0, block=10, draws=300, seed_tag="x")
    b = block_bootstrap_mc(pnl, 5000.0, block=10, draws=300, seed_tag="x")
    assert a == b
    q = a["total_net_usd"]
    assert q["p5"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p95"] and a["max_dd_usd"]["p5"] >= 0
    assert 0.0 <= a["share_ruin"] <= 1.0
    c = block_bootstrap_mc(pnl, 5000.0, block=10, draws=300, seed_tag="y")
    assert c != a
    with pytest.raises(ValueError):
        block_bootstrap_mc([1.0], 5000.0)


def test_scenario_params_come_from_the_realism_ladders():
    from futuresbacktester.realism.params import REALISTIC, STRESS
    r, s = SwingRealism.from_scenario("REALISTIC"), SwingRealism.from_scenario("STRESS")
    assert (r.stop_slippage_ticks, r.open_extra_ticks, r.spread_ticks["open"]) == (REALISTIC.stop_ticks, REALISTIC.open_extra_ticks, REALISTIC.spread_mult["open"])
    assert (s.stop_slippage_ticks, s.open_extra_ticks, s.spread_ticks["open"]) == (STRESS.stop_ticks, STRESS.open_extra_ticks, STRESS.spread_mult["open"])
    assert SwingRealism.off().is_off() and not SwingRealism.from_scenario("BASE", load_fee_profile("example_fee_profile")).is_off()
    with pytest.raises(ValueError):
        SwingRealism(stop_order_type="stop_limit")


