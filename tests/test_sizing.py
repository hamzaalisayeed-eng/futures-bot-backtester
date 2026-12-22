"""T7: sizing and risk budget. Property tests use seeded numpy draws (hypothesis is not installed)."""
from __future__ import annotations

import numpy as np
import pytest

from futuresbacktester.scripts import swing_sizing_table as T
from futuresbacktester.config import RiskBudget
from futuresbacktester.sizing import REASONS, AccountSnapshot, SizingSpec, max_stop_points_for_one_lot, size_position

MES = SizingSpec("MES", 5.0, 2863.17, 2602.88)
MNQ = SizingSpec("MNQ", 2.0, 4647.32, 4224.83)
LOOSE = RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5)


def test_known_values_and_rejection_never_rounds_up():
    # $5,000 x 1% = $50; MES 5 USD/pt: 10 points fits one lot, 10.25 points does not.
    r = size_position(LOOSE, AccountSnapshot(5000), MES, 6000, 5990, 1)
    assert (r.qty, r.risk_usd, r.risk_pct) == (1, 50.0, 1.0)
    r2 = size_position(LOOSE, AccountSnapshot(5000), MES, 6000, 5989.75, 1)
    assert r2.qty == 0 and r2.reason_if_zero == "risk_too_small_for_1_lot"
    assert max_stop_points_for_one_lot(LOOSE, 5000, MES) == 10.0 and max_stop_points_for_one_lot(LOOSE, 5000, MNQ) == 25.0
    # short side mirrors
    s = size_position(LOOSE, AccountSnapshot(5000), MES, 6000, 6010, -1)
    assert s.qty == 1 and s.liquidation_price > 6000
    # 100k account, 1%: $1000 / (10 x 5) = 20 lots
    assert size_position(LOOSE, AccountSnapshot(100_000), MES, 6000, 5990, 1).qty == 20


@pytest.mark.parametrize("name,kw,reason", [
    ("positions", dict(acct=AccountSnapshot(50_000, n_positions=5)), "max_positions"),
    ("open_risk", dict(acct=AccountSnapshot(50_000, open_risk_usd=2500.0)), "open_risk_cap"),
    ("margin", dict(budget=RiskBudget(1.0, 5.0, 50.0, 60.0, 0.0, 5), acct=AccountSnapshot(5000)), "margin"),
    ("leverage", dict(budget=RiskBudget(1.0, 5.0, 2.0, 0.0, 0.0, 5), acct=AccountSnapshot(5000)), "leverage"),
    ("liquidation", dict(budget=RiskBudget(1.0, 5.0, 50.0, 0.0, 10.0, 5), acct=AccountSnapshot(5000)), "liquidation_distance"),
    ("invalid_stop_side", dict(stop=6010), "invalid_input"),
    ("invalid_equity", dict(acct=AccountSnapshot(0)), "invalid_input"),
])
def test_each_rejection_reason(name, kw, reason):
    a = dict(budget=LOOSE, acct=AccountSnapshot(5000), spec=MES, entry=6000.0, stop=5995.0, side=1)
    a.update(kw)
    r = size_position(a["budget"], a["acct"], a["spec"], a["entry"], a["stop"], a["side"])
    assert r.qty == 0 and r.reason_if_zero == reason and reason in REASONS


def test_gap_term_widens_effective_risk():
    base = size_position(LOOSE, AccountSnapshot(50_000), MES, 6000, 5990, 1)
    gap = size_position(LOOSE, AccountSnapshot(50_000), MES, 6000, 5990, 1, gap_k=2.0, typical_gap_points=20.0)
    assert base.qty == 10 and gap.qty == 2 and gap.risk_usd == 2 * 40 * 5          # d_eff = 40 points


def test_shares_style_spec_is_supported():
    sh = SizingSpec("SPY", 1.0, 0.0, 0.0, 0.01)                                      # fully paid, no margin
    r = size_position(RiskBudget(0.5, 2.0, 1.0, 0.0, 0.0, 1), AccountSnapshot(5000), sh, 600.0, 590.0, 1)
    assert r.qty == 2 and r.binding == "risk_too_small_for_1_lot"                    # 25 / 10 -> 2 lots; leverage 1x allows 8
    assert r.caps["leverage"] == 8


def _draw(rng):
    b = RiskBudget(float(rng.uniform(0.1, 3)), 20.0, float(rng.uniform(0.5, 30)), float(rng.uniform(0, 60)), float(rng.uniform(0, 20)), 3)
    spec = MES if rng.random() < 0.5 else MNQ
    eq = float(rng.uniform(1000, 200_000))
    entry = float(rng.uniform(3000, 25_000))
    stop = entry * (1 - float(rng.uniform(0.0005, 0.08)))
    return b, spec, eq, entry, stop


def test_properties_budget_never_exceeded_integer_and_constraints_hold():
    rng = np.random.default_rng(20261221)
    n_pos = 0
    for _ in range(3000):
        b, spec, eq, entry, stop = _draw(rng)
        acct = AccountSnapshot(eq)
        r = size_position(b, acct, spec, entry, stop, 1)
        assert isinstance(r.qty, int) and r.qty >= 0
        if r.qty == 0:
            assert r.reason_if_zero in REASONS
            continue
        n_pos += 1
        d = entry - stop
        assert r.qty * d * spec.multiplier <= eq * b.risk_per_trade_pct / 100 + 1e-6                      # budget never exceeded
        assert r.qty * spec.initial_margin <= eq * (1 - b.margin_buffer_pct / 100) + 1e-6
        assert r.qty * entry * spec.multiplier <= b.max_leverage * eq + 1e-6
        assert r.liquidation_price is not None and (entry - r.liquidation_price) / entry * 100 >= b.min_liquidation_distance_pct - 1e-9
        # one more lot would break at least one constraint (never under-sized for convenience)
        assert min(r.caps.values()) == r.qty
    assert n_pos > 200                                                                                   # the draw is not vacuous


def test_monotone_in_equity_and_stop():
    rng = np.random.default_rng(7)
    for _ in range(500):
        b, spec, eq, entry, stop = _draw(rng)
        q = [size_position(b, AccountSnapshot(e), spec, entry, stop, 1).qty for e in (eq, eq * 1.5, eq * 3, eq * 10)]
        assert q == sorted(q), (q, eq)
        wide = entry - (entry - stop) * 2
        assert size_position(b, AccountSnapshot(eq), spec, entry, wide, 1).qty <= q[0]                     # wider stop never gives more lots


def test_existing_exposure_reduces_room():
    b = RiskBudget(1.0, 5.0, 30.0, 10.0, 5.0, 3)
    free = size_position(b, AccountSnapshot(50_000), MES, 6000, 5990, 1).qty
    busy = size_position(b, AccountSnapshot(50_000, 10_000, 9_000, 1500.0, 90_000, 1), MES, 6000, 5990, 1).qty
    assert busy <= free


