"""T10 closed: the gate's replay runs through the real EodPipeline. Synthetic data only."""
from __future__ import annotations

import inspect
import json

import pytest

from futuresbacktester import gate as G
from futuresbacktester.backtest import AccountSpec, SwingRealism, run_swing
from futuresbacktester.config import RiskBudget
from futuresbacktester.eod_replay import eod_pipeline_replay, install
from futuresbacktester.reference_strategies import IbsDip, TrendAtr, TurnOfMonth
from futuresbacktester.sizing import SizingSpec
from tests.test_gate import Lookahead, FullSampleStat

MES = SizingSpec("MES", 5.0, 1000.0, 900.0, 0.25)
BUD = RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5)
SMALL, BIG = AccountSpec(5000.0, MES, BUD), AccountSpec(200000.0, MES, BUD)
FR = G.synthetic_frame(260, seed=2)
REF = {"turn_of_month": TurnOfMonth, "ibs_dip": IbsDip, "trend_atr": lambda: TrendAtr(n=50)}


@pytest.mark.parametrize("name", REF)
@pytest.mark.parametrize("acct,fixed", [(SMALL, 1), (BIG, None)])
def test_pipeline_replay_equals_backtest(name, acct, fixed):
    f = REF[name]
    bt = run_swing(FR, f(), SwingRealism.off(), acct, fixed_qty=fixed)
    rp = eod_pipeline_replay(f, FR, acct, fixed)
    assert len(bt.trades) >= 3 and G.compare_trades(bt.trades, rp) == []


def test_reference_strategies_reach_a_true_pass_with_the_hook_installed(monkeypatch):
    monkeypatch.setattr(G, "EOD_PIPELINE_REPLAY", None)
    install()
    assert G.EOD_PIPELINE_REPLAY is eod_pipeline_replay
    for name, f in REF.items():
        rep = G.run_gate(f, FR, SMALL, name=name, fixed_qty=1, economics="report")
        assert rep.integrity == "PASS" and rep.get("replay_eod_pipeline").status == "PASS", rep.markdown()


@pytest.mark.parametrize("mutant", [Lookahead, FullSampleStat])
def test_lookahead_mutants_still_fail_with_the_real_pipeline(monkeypatch, mutant):
    monkeypatch.setattr(G, "EOD_PIPELINE_REPLAY", eod_pipeline_replay)
    rep = G.run_gate(mutant, FR, SMALL, source=inspect.getsource(mutant), name=mutant.name, fixed_qty=1, economics="report")
    assert rep.integrity == "FAIL" and rep.get("prefix_invariance").status == "FAIL"


def test_replay_has_teeth_a_different_stop_policy_is_caught(monkeypatch):
    """A pipeline whose stop manager never tightens differs from the backtest on TrendAtr (chandelier stop moves)."""
    from futuresbacktester import stops
    monkeypatch.setattr(stops.StopManager, "move_stop", lambda self, *a, **k: None)
    bt = run_swing(FR, TrendAtr(n=50), SwingRealism.off(), SMALL, fixed_qty=1)
    assert G.compare_trades(bt.trades, eod_pipeline_replay(lambda: TrendAtr(n=50), FR, SMALL, 1)) != []


def test_gap_and_roll_columns_and_gap_term_refused():
    with pytest.raises(ValueError):
        eod_pipeline_replay(IbsDip, FR, AccountSpec(5000.0, MES, BUD, gap_k=1.0, typical_gap_points=10.0), 1)
    with pytest.raises(ValueError):
        eod_pipeline_replay(IbsDip, FR.assign(u_close=FR["close"]), SMALL, 1)


def test_script_gives_a_true_pass_and_pass_json(tmp_path):
    from futuresbacktester.scripts.onboard_swing_strategy import main
    rc = main(["futuresbacktester.reference_strategies:IbsDip", "--synthetic", "200", "--economics", "report", "--fixed-qty", "1", "--cuts", "3", "--out", str(tmp_path)])
    d = tmp_path / "IbsDip"
    assert rc == 0 and (d / "PASS.json").exists() and not (d / "PENDING_T15.json").exists()
    assert json.loads((d / "PASS.json").read_text())["integrity"] == "PASS"
    assert G.EOD_PIPELINE_REPLAY is None                                   # the script restores the module hook
    rc2 = main(["futuresbacktester.reference_strategies:IbsDip", "--synthetic", "200", "--economics", "report", "--fixed-qty", "1", "--cuts", "3", "--no-eod-replay",
                "--out", str(tmp_path)])
    assert rc2 == 3 and (d / "PENDING_T15.json").exists()
    rc3 = main(["tests.test_gate:Lookahead", "--synthetic", "200", "--economics", "report", "--fixed-qty", "1", "--cuts", "3", "--out", str(tmp_path)])
    assert rc3 == 1
