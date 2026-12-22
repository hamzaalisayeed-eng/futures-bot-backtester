"""Portfolio tools on SYNTHETIC series only (hand-built P&L streams with known properties, plus the plumbing reference strategies for the margin wiring)."""
import numpy as np
import pandas as pd
import pytest

from futuresbacktester import gate as G
from futuresbacktester import portfolio as P
from futuresbacktester.backtest import AccountSpec, SwingRealism, run_swing
from futuresbacktester.reference_strategies import IbsDip, TrendAtr
from futuresbacktester.sizing import SizingSpec

DAYS = [d.date() for d in pd.bdate_range("2021-01-04", periods=400)]


def ser(x):
    return pd.Series(np.asarray(x, float), index=DAYS[: len(x)])


@pytest.fixture(scope="module")
def noise():
    rng = np.random.default_rng(5)
    return rng.normal(0, 100, 400), rng.normal(0, 100, 400)


def test_identical_and_opposite_streams_have_correlation_plus_and_minus_one(noise):
    a, _ = noise
    ms = P.correlation_matrix([P.Stream("a", ser(a)), P.Stream("same", ser(a)), P.Stream("opp", ser(-a))])["all_days"]
    assert ms.loc["a", "same"] == pytest.approx(1.0) and ms.loc["a", "opp"] == pytest.approx(-1.0) and ms.loc["a", "a"] == pytest.approx(1.0)
    assert (ms.to_numpy() == ms.to_numpy().T).all() or np.allclose(ms.to_numpy(), ms.to_numpy().T)


def test_independent_streams_are_near_zero_and_spearman_works(noise):
    a, b = noise
    c = P.correlation_matrix([P.Stream("a", ser(a)), P.Stream("b", ser(b))])
    assert abs(c["all_days"].loc["a", "b"]) < 0.15
    s = P.correlation_matrix([P.Stream("a", ser(a)), P.Stream("b", ser(a ** 3))], method="spearman")["all_days"]
    assert s.loc["a", "b"] == pytest.approx(1.0)                                  # monotone transform: rank correlation 1
    with pytest.raises(ValueError):
        P.correlation_matrix([P.Stream("a", ser(a))], method="kendall")


def test_constant_or_short_overlap_gives_nan_not_a_number(noise):
    a, _ = noise
    flat = ser(np.zeros(400))
    c = P.correlation_matrix([P.Stream("a", ser(a)), P.Stream("flat", flat)])["all_days"]
    assert np.isnan(c.loc["a", "flat"]) and np.isnan(c.loc["flat", "flat"])
    short = pd.Series([1.0, -1.0, 2.0], index=DAYS[:3])
    assert np.isnan(P.correlation_matrix([P.Stream("a", ser(a)), P.Stream("s", short)], min_overlap=30)["both_active"].loc["a", "s"])


def test_both_active_correlation_ignores_days_one_stream_is_flat():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 400)
    a = x.copy()
    b = x.copy()
    b[::2] = 0.0                                                                   # b flat on every other day
    c = P.correlation_matrix([P.Stream("a", ser(a)), P.Stream("b", ser(b))])
    assert c["both_active"].loc["a", "b"] == pytest.approx(1.0) and c["n_both_active"].loc["a", "b"] == 200
    assert c["all_days"].loc["a", "b"] < 0.95


def test_opposite_streams_cancel_and_independent_ones_diversify(noise):
    a, b = noise
    d = P.combined_drawdown([P.Stream("a", ser(a)), P.Stream("opp", ser(-a))], 5000.0)
    assert d["max_dd_usd"] == 0.0 and d["net_usd"] == pytest.approx(0.0) and d["diversification_ratio"] == 0.0
    d2 = P.combined_drawdown([P.Stream("a", ser(a)), P.Stream("b", ser(b))], 5000.0)
    assert 0 < d2["diversification_ratio"] < 1.0 and d2["max_dd_usd"] < d2["sum_standalone_max_dd_usd"]
    d3 = P.combined_drawdown([P.Stream("a", ser(a)), P.Stream("same", ser(a))], 5000.0)
    assert d3["diversification_ratio"] == pytest.approx(1.0)                      # identical streams: no diversification at all


def test_combined_drawdown_on_a_hand_computed_path():
    s = P.Stream("a", ser([100, -300, -200, 50, 400]))
    c = P.combine([s], 1000.0)
    assert list(c["equity"]) == [1100, 800, 600, 650, 1050]
    assert list(c["peak"]) == [1100, 1100, 1100, 1100, 1100]
    d = P.combined_drawdown([s], 1000.0)
    assert d["max_dd_usd"] == 500.0 and d["max_dd_pct"] == pytest.approx(500 / 1100 * 100) and d["trough_day"] == DAYS[2] and d["longest_underwater_days"] == 4
    # a loss from the very first day counts against the starting equity
    assert P.combined_drawdown([P.Stream("a", ser([-100, -100]))], 1000.0)["max_dd_usd"] == 200.0


def test_weights_scale_and_missing_days_are_flat():
    a = P.Stream("a", ser([10, -20, 30]), weight=2.0)
    b = P.Stream("b", pd.Series([5.0], index=[DAYS[1]]))
    pnl, _ = P.align([a, b])
    assert list(pnl["a"]) == [20, -40, 60] and list(pnl["b"]) == [0, 5, 0]
    with pytest.raises(ValueError):
        P.align([a, P.Stream("a", ser([1]))])
    with pytest.raises(ValueError):
        P.Stream("x", ser([1]), weight=-1)


def test_margin_usage_adds_across_strategies_and_flags_overcommitment():
    pa = ser([0, 10, 10, 10, 0, 0])
    pb = ser([0, 0, 10, 10, 10, 0])
    ma = ser([0, 2863, 2863, 2863, 0, 0])
    mb = ser([0, 0, 2863, 2863, 2863, 0])
    m = P.margin_usage([P.Stream("a", pa, ma), P.Stream("b", pb, mb)], 5000.0, limit_pct=50.0)
    assert m["peak_margin_usd"] == 5726 and m["max_concurrent_positions"] == 2 and m["days_with_2plus_positions"] == 2
    assert m["days_margin_exceeds_equity"] == 2 and m["first_day_margin_exceeds_equity"] == DAYS[2]            # 5726 > 5000 + P&L so far
    assert m["days_over_limit"] == 4 and m["share_days_margin_in_use"] == pytest.approx(4 / 6)
    one = P.margin_usage([P.Stream("a", pa, ma)], 5000.0, limit_pct=50.0)
    assert one["days_margin_exceeds_equity"] == 0 and one["days_over_limit"] == 3 and one["max_concurrent_positions"] == 1
    with pytest.raises(ValueError):
        P.margin_usage([P.Stream("a", pa)], 5000.0)


def test_streams_from_backtests_carry_margin_from_the_signed_lots():
    spec = SizingSpec("MES", 5.0, 1000.0, 900.0, 0.25)
    acct = AccountSpec(5000.0, spec)
    f = G.synthetic_frame(420, seed=3)
    ra = run_swing(f, IbsDip(), SwingRealism.off(), acct, fixed_qty=2)
    rb = run_swing(f, TrendAtr(n=50), SwingRealism.off(), acct, fixed_qty=1)
    a, b = P.stream_from_result(ra, spec, "ibs"), P.stream_from_result(rb, spec, "trend")
    assert (a.margin == ra.marks["position"].abs() * 1000.0).all() and set(a.margin.unique()) <= {0.0, 2000.0}
    rep = P.portfolio_report([a, b], 5000.0, margin_limit_pct=40.0)
    assert rep["margin"]["peak_margin_usd"] <= 3000.0 and rep["margin"]["max_concurrent_positions"] <= 2
    assert rep["drawdown"]["net_usd"] == pytest.approx(ra.net_usd + rb.net_usd, abs=1e-6)          # the combination is the plain sum
    md = P.render_markdown(rep)
    for h in ("## Correlation of daily P&L", "## Combined drawdown", "## Combined margin on the account", "diversification ratio"):
        assert h in md


def test_report_without_margin_data_omits_the_margin_section(noise):
    a, b = noise
    rep = P.portfolio_report([P.Stream("a", ser(a)), P.Stream("b", ser(b))], 5000.0)
    assert rep["margin"] is None and "Combined margin" not in P.render_markdown(rep)
