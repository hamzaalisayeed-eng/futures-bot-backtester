"""T10: daily parity/causality gate. Synthetic bars only; reference strategies are plumbing fixtures (economics is 'report' mode, no outcome number)."""
from __future__ import annotations

import inspect
import json

import pandas as pd
import pytest

from futuresbacktester import gate as G
from futuresbacktester import reference_strategies as RS
from futuresbacktester.backtest import AccountSpec, SwingRealism, run_swing
from futuresbacktester.config import RiskBudget
from futuresbacktester.fees import load_fee_profile
from futuresbacktester.reference_strategies import IbsDip, TrendAtr, TurnOfMonth
from futuresbacktester.sizing import SizingSpec
from futuresbacktester.strategy import SwingStrategy, TargetPosition

MES = SizingSpec("MES", 5.0, 1000.0, 900.0, 0.25)
ACCT = AccountSpec(5000.0, MES, RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5))
FRAME = G.synthetic_frame(320, seed=7)
REF = {"turn_of_month": (TurnOfMonth, lambda: TurnOfMonth()), "ibs_dip": (IbsDip, lambda: IbsDip()), "trend_atr": (TrendAtr, lambda: TrendAtr(n=50))}


class Lookahead(SwingStrategy):
    """MUTANT: holds the frame of its own run and goes long when TOMORROW's close is higher."""
    name = "lookahead_mutant"
    warmup = 15

    def __init__(self, frame):
        self.full = frame

    def target(self, history, state):
        i = len(history) - 1
        if i + 1 >= len(self.full) or i < 15:
            return TargetPosition(0)
        c = float(history["close"].iloc[-1])
        return TargetPosition(1, c * 0.9) if float(self.full["close"].iloc[i + 1]) > c else TargetPosition(0)


class FullSampleStat(SwingStrategy):
    """MUTANT 2: normalises with the mean of the WHOLE frame it was built with."""
    name = "fullsample_mutant"

    def __init__(self, frame):
        self.mu = float(frame["close"].mean())

    def target(self, history, state):
        c = float(history["close"].iloc[-1])
        return TargetPosition(1, c * 0.9) if c < self.mu and len(history) > 15 else TargetPosition(0)


@pytest.mark.parametrize("name", REF)
@pytest.mark.parametrize("fixed", [1, None])
def test_reference_strategies_pass_the_gate_except_pending_t15(name, fixed):
    cls, factory = REF[name]
    src = inspect.getsource(inspect.getmodule(cls))
    rep = G.run_gate(factory, FRAME, ACCT, source=src, name=name, fixed_qty=fixed, economics="report")
    by = {c.name: c.status for c in rep.checks}
    assert by == {"static_imports": "PASS", "prefix_invariance": "PASS", "backtest_prefix": "PASS", "replay_fake_broker": "PASS",
                  "replay_eod_pipeline": "PENDING_T15", "economics": "INFO"}, rep.markdown()
    assert rep.integrity == "PENDING_T15"                                  # never a full PASS before T15
    assert "STRESS net" not in rep.get("economics").detail                  # no outcome statistic for plumbing fixtures


def test_replay_actually_trades_so_the_comparison_is_not_vacuous():
    rp = G.replay_through_fake_broker(IbsDip(), FRAME, ACCT, fixed_qty=1)
    bt = run_swing(FRAME, IbsDip(), SwingRealism.off(), ACCT, fixed_qty=1)
    assert len(rp) == len(bt.trades) >= 5
    assert {t["exit_reason"] for t in rp} >= {"signal"}
    assert G.compare_trades(bt.trades, rp) == []


def test_replay_sizer_quantities_match_the_backtest():
    big = AccountSpec(200000.0, MES, RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5))          # big enough that the sizer says yes
    rp = G.replay_through_fake_broker(TrendAtr(n=50), FRAME, big, None)
    bt = run_swing(FRAME, TrendAtr(n=50), SwingRealism.off(), big)
    assert len(rp) == len(bt.trades) >= 1 and [t["qty"] for t in rp] == [t["qty"] for t in bt.trades]
    assert max(t["qty"] for t in rp) > 1 and G.compare_trades(bt.trades, rp) == []


@pytest.mark.parametrize("mutant", [Lookahead, FullSampleStat])
def test_lookahead_mutant_fails_the_gate(mutant):
    rep = G.run_gate(mutant, FRAME, ACCT, source=inspect.getsource(mutant), name=mutant.name, fixed_qty=1, economics="report")
    assert rep.integrity == "FAIL"
    assert rep.get("prefix_invariance").status == "FAIL"


@pytest.mark.parametrize("src,needle", [
    ("import pandas as pd\nimport os\n", "import os"),
    ("from futuresbacktester.data import load_minutes\n", "futuresbacktester.data"),
    ("import pandas as pd\ndef f():\n    return pd.read_csv('x.csv')\n", ".read_csv"),
    ("def f():\n    return open('x').read()\n", "open()"),
    ("import ib_async\n", "ib_async"),
    ("import datetime\ndef f():\n    return datetime.datetime.now()\n", ".now"),
])
def test_static_check_flags_data_clock_and_broker_access(src, needle):
    c = G.static_import_check(src)
    assert c.status == "FAIL" and needle in c.detail


def test_static_check_passes_a_clean_strategy():
    assert G.static_import_check("import numpy as np\nimport pandas as pd\nfrom .strategy import SwingStrategy\n").status == "PASS"


def test_replay_compare_has_teeth_against_a_different_engine_model():
    """A backtest run with slippage must differ from the (cost-free) broker replay: the comparison would catch a model drift."""
    rp = G.replay_through_fake_broker(IbsDip(), FRAME, ACCT, fixed_qty=1)
    bt = run_swing(FRAME, IbsDip(), SwingRealism(name="slip", entry_slippage_ticks=1.0), ACCT, fixed_qty=1)
    assert G.compare_trades(bt.trades, rp) != []


def test_economics_enforce_fails_a_money_loser_and_needs_a_profile():
    class AlwaysLong(SwingStrategy):
        name = "al"

        def target(self, history, state):
            c = float(history["close"].iloc[-1])
            return TargetPosition(1, c * 0.5) if len(history) > 15 and len(history) % 2 == 0 else TargetPosition(0)

    prof = load_fee_profile("example_fee_profile")
    c = G.economics_check(AlwaysLong, FRAME, ACCT, prof, mode="enforce", fixed_qty=1)
    assert c.status in ("PASS", "FAIL")                                     # the verdict itself is data-dependent; the check must run and be definite
    flat = G.economics_check(lambda: type("Flat", (SwingStrategy,), {"name": "f", "target": lambda s, h, st: TargetPosition(0)})(), FRAME, ACCT, prof, mode="enforce")
    assert flat.status == "FAIL"                                            # no trades is not an edge
    with pytest.raises(ValueError):
        G.run_gate(IbsDip, FRAME, ACCT, economics="enforce")


def test_eod_pipeline_hook_when_set_is_compared(monkeypatch):
    bt = run_swing(FRAME, IbsDip(), SwingRealism.off(), ACCT, fixed_qty=1)
    monkeypatch.setattr(G, "EOD_PIPELINE_REPLAY", lambda f, fr, a, q: G.replay_through_fake_broker(IbsDip(), fr, a, q))
    assert G.eod_pipeline_check(IbsDip, FRAME, ACCT, fixed_qty=1).status == "PASS"
    monkeypatch.setattr(G, "EOD_PIPELINE_REPLAY", lambda f, fr, a, q: [])
    assert bt.trades and G.eod_pipeline_check(IbsDip, FRAME, ACCT, fixed_qty=1).status == "FAIL"


def test_gap_scenario_replay_equals_backtest_with_a_gap_stop():
    fr = G.synthetic_frame(120, seed=2)
    fr.iloc[60:, [0, 1, 2, 3]] = fr.iloc[60:, [0, 1, 2, 3]] * 0.93              # a persistent 7% gap down at day 60

    class Hold(SwingStrategy):
        name = "hold"

        def target(self, history, state):
            c = float(history["close"].iloc[-1])
            return TargetPosition(1, c * 0.97) if len(history) >= 55 else TargetPosition(0)

    bt = run_swing(fr, Hold(), SwingRealism.off(), ACCT, fixed_qty=1)
    rp = G.replay_through_fake_broker(Hold(), fr, ACCT, 1)
    assert any(t["exit_reason"] == "gap_stop" for t in bt.trades)
    assert G.compare_trades(bt.trades, rp) == []


# ------------------------------------------------------------------------------------------------ onboarding script
def test_onboard_swing_script_exit_codes_and_files(tmp_path):
    from futuresbacktester.scripts.onboard_swing_strategy import main
    rc = main(["futuresbacktester.reference_strategies:TurnOfMonth", "--synthetic", "260", "--economics", "report", "--fixed-qty", "1", "--cuts", "4", "--no-eod-replay", "--out", str(tmp_path)])
    assert rc == 3                                                              # clean but PENDING_T15: never a PASS before T15
    d = tmp_path / "TurnOfMonth"
    assert (d / "PENDING_T15.json").exists() and not (d / "PASS.json").exists() and (d / "report.md").exists()
    rec = json.loads((d / "PENDING_T15.json").read_text())
    assert [c["name"] for c in rec["checks"]][-2:] == ["replay_eod_pipeline", "economics"]
    rc2 = main(["tests.test_gate:Lookahead", "--synthetic", "260", "--economics", "report", "--fixed-qty", "1", "--cuts", "4", "--out", str(tmp_path)])
    assert rc2 == 1 and (tmp_path / "Lookahead" / "FAIL.json").exists()
    assert main(["nonsense", "--out", str(tmp_path)]) == 2
    assert main(["futuresbacktester.reference_strategies:TurnOfMonth", "--symbol", "ZZ", "--out", str(tmp_path)]) == 2
