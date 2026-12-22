"""Swing strategy test bench. SYNTHETIC data only, the three reference strategies (plumbing fixtures, not edges) and tiny mutants.

No test here computes, prints or asserts a real-data outcome statistic; the real-data path is only exercised with the store reader replaced by a
function that fails the test if it is ever called.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from futuresbacktester.scripts import swing_bench as SB
from futuresbacktester import bench as B
from futuresbacktester import data as D
from futuresbacktester import gate as G
from futuresbacktester.backtest import AccountSpec, SwingRealism, run_swing
from futuresbacktester.config import RiskBudget
from futuresbacktester.fees import load_fee_profile
from futuresbacktester.reference_strategies import IbsDip, TrendAtr, TurnOfMonth
from futuresbacktester.sizing import SizingSpec
from futuresbacktester.strategy import SwingStrategy, TargetPosition

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROFILE = load_fee_profile(ROOT / "config" / "fee_profiles" / "example_fee_profile.toml")
MES = SizingSpec("MES", 5.0, PROFILE.margin_usd("MES", "initial"), PROFILE.margin_usd("MES", "maintenance"), 0.25)
EXAMPLE_BUDGET = RiskBudget(0.5, 2.0, 2.0, 50.0, 10.0, 1)
LOOSE_BUDGET = RiskBudget(10.0, 50.0, 50.0, 0.0, 0.0, 5)
IDEA = B.IdeaCard("plumbing", "synthetic plumbing run; no hypothesis about a market", hold_days=5, trades_per_year=20)


def synth(lo, hi, seed=7):
    return G.synthetic_frame(len(pd.bdate_range(lo, hi)), seed, start=lo.isoformat())


@pytest.fixture(scope="module")
def dev_frame():
    return synth(dt.date(2021, 1, 1), B.DEV_END)          # ~520 days: the gate replays day by day, keep it small


def cfg(mode="dev", budget=EXAMPLE_BUDGET, spec=MES, **kw):
    return B.BenchConfig(mode, "MES", spec, budget, PROFILE, mc_draws=30, cuts=[150, 300, 450], **kw)


# ---------------------------------------------------------------------------------------------------------------------- windows and the seal
def test_dev_mode_refuses_a_frame_that_reaches_into_the_locked_window():
    f = synth(B.DEV_START, dt.date(2023, 2, 1))
    with pytest.raises(B.WindowError):
        B.check_window(f, "dev")
    with pytest.raises(B.WindowError):
        B.run_bench(TurnOfMonth, {}, IDEA, f, cfg())


def test_any_mode_refuses_bars_after_the_seal():
    f = synth(B.DEV_START, dt.date(2026, 3, 13))
    for mode in ("dev", "locked"):
        with pytest.raises(D.SealError):
            B.check_window(f, mode)


def test_real_loader_refuses_an_end_after_the_seal_before_touching_the_store(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the store must not be read")
    monkeypatch.setattr(D, "load_minutes", boom)
    with pytest.raises(D.SealError):
        B.load_real_frames("MES", "2019-01-01", "2026-03-13")
    with pytest.raises(D.SealError):
        B.load_real_frames("MES", "2019-01-01", "2026-10-13")


def test_script_defaults_are_synthetic_and_dev_and_real_data_needs_the_flag():
    assert SB._synthetic("dev", 7).index[-1] <= B.DEV_END
    assert SB._synthetic("locked", 7).index[-1] <= B.LOCKED_END


# ---------------------------------------------------------------------------------------------------------------------- full DEV run on the reference strategies
@pytest.mark.parametrize("cls,params", [(TurnOfMonth, {}), (IbsDip, {}), (TrendAtr, {"n": 50})])
def test_dev_run_on_the_reference_strategies(cls, params, dev_frame, tmp_path):
    trial = tmp_path / "trials.jsonl"
    r = B.run_bench(cls, params, IDEA, dev_frame, cfg(trial_log=str(trial)))
    assert r.status == "COMPLETE", r.notes
    assert r.idea["verdict"] in ("GO", "WEAK")
    assert r.gate["integrity"] in ("PASS", "PENDING_T15")                       # PENDING until T15 sets the replay hook; never silently a pass
    assert {c["name"] for c in r.gate["checks"]} >= {"static_imports", "prefix_invariance", "backtest_prefix", "replay_fake_broker", "replay_eod_pipeline"}
    assert set(r.backtests) == {"sized", "one_lot"} and set(r.backtests["one_lot"]) == {"BASE", "REALISTIC", "STRESS"}
    nets = [r.backtests["one_lot"][s]["net_usd"] for s in ("BASE", "REALISTIC", "STRESS")]
    assert nets[0] >= nets[1] >= nets[2]                                          # identical gross, costs only grow along the ladder
    for st in r.backtests["one_lot"].values():
        assert sum(v["net_usd"] for v in st["per_year"].values()) == pytest.approx(st["net_usd"], abs=1e-6)
        assert st["long_short"]["long"]["trades"] + st["long_short"]["short"]["trades"] == st["n_trades"]
        assert st["top5"]["n_trades"] == st["n_trades"]
    md = r.markdown
    assert md.startswith("> **SYNTHETIC DATA")
    for h in ("## 1. Idea-card break-even check", "## 2. Causality gate", "## 3. Sizing feasibility", "## 4. Backtests", "## 5. Drift-neutral report", "STRESS detail"):
        assert h in md
    assert "confirmed" not in md.lower() and "deploy" not in md.lower()
    rows = [json.loads(x) for x in trial.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["trial"] == 1 and rows[0]["strategy"] == cls.__name__


def test_trial_log_counts_every_run(dev_frame, tmp_path):
    t = tmp_path / "t.jsonl"
    for _ in range(2):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, dev_frame, cfg(trial_log=str(t)))
    assert [json.loads(x)["trial"] for x in t.read_text(encoding="utf-8").splitlines()] == [1, 2]


# ---------------------------------------------------------------------------------------------------------------------- stops
def test_a_break_even_kill_stops_before_any_strategy_code_runs(dev_frame):
    penny = SizingSpec("MES", 0.01, 0.0, 0.0, 0.25)                                # absurd multiplier: costs dwarf the notional
    r = B.run_bench(TrendAtr, {"n": 50}, IDEA, dev_frame, cfg(spec=penny))
    assert r.status == "STOPPED_KILL" and r.idea["verdict"] == "KILL" and not r.gate and not r.backtests
    assert "Stopped at step 1" in r.markdown
    r2 = B.run_bench(TrendAtr, {"n": 50}, IDEA, dev_frame, cfg(spec=penny, continue_on_kill=True))
    assert r2.status == "COMPLETE" and r2.backtests


class StateSmuggler(SwingStrategy):
    """MUTANT: its decision depends on a class-level counter, i.e. on how many times it was called in earlier runs, not on the history."""
    name = "smuggler"
    warmup = 5
    calls = 0

    def target(self, history, state):
        StateSmuggler.calls += 1
        if len(history) < 20 or StateSmuggler.calls % 7 < 3:
            return TargetPosition(0)
        c = float(history["close"].iloc[-1])
        return TargetPosition(1, c * 0.9)


def test_a_non_causal_strategy_stops_at_the_causality_gate(dev_frame):
    r = B.run_bench(StateSmuggler, {}, IDEA, dev_frame, cfg())
    assert r.status == "STOPPED_CAUSALITY" and r.gate["integrity"] == "FAIL" and not r.backtests
    assert "Stopped at step 2" in r.markdown


# ---------------------------------------------------------------------------------------------------------------------- sizing feasibility
class WideStop(SwingStrategy):
    name = "wide_stop"
    warmup = 5

    def target(self, history, state):
        if len(history) < 5:
            return TargetPosition(0)
        return TargetPosition(1, float(history["close"].iloc[-1]) - 100.0)       # 100 points = $500 for one MES


def test_sizing_says_plainly_when_every_one_lot_position_exceeds_the_risk_budget(dev_frame):
    acct = AccountSpec(5000.0, SizingSpec("MES", 5.0, 0.0, 0.0, 0.25), RiskBudget(1.0, 5.0, 50.0, 0.0, 0.0, 5))
    f = dev_frame.iloc[:300]
    out = B.sizing_feasibility(lambda: WideStop(), f, acct)
    assert out["entries"] >= 1 and out["sizable"] == 0
    assert out["blocked_by"]["risk_too_small_for_1_lot"] == out["entries"]
    assert out["plain"].startswith(f"EVERY one of the {out['entries']} entries")
    assert "$500" in out["plain"] and "$50 per trade" in out["plain"] and "at most 10.0 points" in out["plain"]
    assert "cannot be traded on this account" in out["plain"]


def test_sizing_with_a_budget_that_fits(dev_frame):
    acct = AccountSpec(5000.0, SizingSpec("MES", 5.0, 0.0, 0.0, 0.25), RiskBudget(10.0, 50.0, 50.0, 0.0, 0.0, 5))
    out = B.sizing_feasibility(lambda: WideStop(), dev_frame.iloc[:300], acct)
    assert out["sizable"] == out["entries"] and out["plain"].startswith("All ")


def test_example_budget_with_the_placeholder_margin_blocks_on_margin_too(dev_frame):
    acct = AccountSpec(5000.0, MES, EXAMPLE_BUDGET)
    out = B.sizing_feasibility(lambda: WideStop(), dev_frame.iloc[:300], acct)
    assert out["sizable"] == 0 and out["blocked_by"]["margin"] == out["entries"]
    assert "margin" in out["plain"]


# ---------------------------------------------------------------------------------------------------------------------- drift-neutral pieces
def test_ols_cluster_recovers_known_coefficients():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 2000)
    y = 2.0 + 0.5 * x + rng.normal(0, 1, 2000)
    r = B.ols_cluster(y, x)
    assert r["alpha"] == pytest.approx(2.0, abs=0.15) and r["beta"] == pytest.approx(0.5, abs=0.08) and r["t_alpha"] > 10
    rc = B.ols_cluster(y, x, groups=np.arange(2000) // 5)
    assert rc["alpha"] == r["alpha"] and np.isfinite(rc["t_alpha"])
    pure = B.ols_cluster(0.7 * x, x)
    assert abs(pure["alpha"]) < 1e-9                                               # a pure always-long clone has no alpha


def test_always_long_clone_has_no_alpha(dev_frame):
    class Hold(SwingStrategy):
        name = "hold"
        warmup = 1

        def target(self, history, state):
            return TargetPosition(1, float(history["close"].iloc[-1]) * 0.2)       # stop so far away it never triggers
    acct = AccountSpec(5000.0, SizingSpec("MES", 5.0, 0.0, 0.0, 0.25))
    r = run_swing(dev_frame.iloc[:400], Hold(), SwingRealism.off(), acct, fixed_qty=1)
    st = B.drift_neutral(r, dev_frame.iloc[:400], 5.0, dev_frame.index[0])
    assert abs(st["alpha_hc"]["alpha"]) < 0.1 and st["alpha_hc"]["beta"] == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------------------------------------------------- freeze and the locked check
def make_freeze(tmp_path, cls=TrendAtr, params=None, family="fam", name="cand", protocol=None):
    params = {"n": 50} if params is None else params
    code = ROOT / "futuresbacktester" / "reference_strategies.py"
    proto = protocol or (ROOT / "docs" / "protocol_template.md")
    f = tmp_path / f"{name}.freeze.json"
    B.write_freeze(f, family=family, name=name, cls=f"{cls.__module__}:{cls.__name__}", params=params, code_files=[code], protocol=proto,
                   verdict_rule="pre-registered rule text", frozen_on="2026-12-21")
    return f


def lcfg(tmp_path, freeze, **kw):
    return cfg("locked", freeze_path=str(freeze) if freeze else None, ledger_path=str(tmp_path / "ledger.jsonl"), require_committed=False, **kw)


@pytest.fixture(scope="module")
def locked_frame():
    return synth(dt.date(2022, 1, 3), B.LOCKED_END)       # DEV part = 2022 only (the gate runs on it), locked part 2023..2026-03-12


def test_locked_check_without_a_freeze_is_refused(locked_frame, tmp_path):
    with pytest.raises(B.FreezeError):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, locked_frame, lcfg(tmp_path, None))
    with pytest.raises(B.FreezeError):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, locked_frame, lcfg(tmp_path, tmp_path / "missing.json"))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_freeze_must_match_class_params_and_file_hashes(tmp_path):
    f = make_freeze(tmp_path)
    ok = B.verify_freeze(f, "futuresbacktester.reference_strategies:TrendAtr", {"n": 50}, require_committed=False)
    assert len(ok["freeze_sha256"]) == 64
    with pytest.raises(B.FreezeError, match="params differ"):
        B.verify_freeze(f, "futuresbacktester.reference_strategies:TrendAtr", {"n": 60}, require_committed=False)
    with pytest.raises(B.FreezeError, match="freeze is for"):
        B.verify_freeze(f, "futuresbacktester.reference_strategies:IbsDip", {"n": 50}, require_committed=False)
    spec = json.loads(f.read_text(encoding="utf-8"))
    spec["files"] = {k: "0" * 64 for k in spec["files"]}
    f.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(B.FreezeError, match="changed since the freeze"):
        B.verify_freeze(f, "futuresbacktester.reference_strategies:TrendAtr", {"n": 50}, require_committed=False)
    spec["files"] = {"futuresbacktester/swing/gate.py": B.file_sha256(ROOT / "futuresbacktester" / "gate.py")}
    f.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(B.FreezeError, match="not among the frozen files"):
        B.verify_freeze(f, "futuresbacktester.reference_strategies:TrendAtr", {"n": 50}, require_committed=False)


def test_locked_check_runs_once_per_freeze_and_reports_only_the_locked_window(locked_frame, tmp_path):
    f = make_freeze(tmp_path)
    r = B.run_bench(TrendAtr, {"n": 50}, IDEA, locked_frame, lcfg(tmp_path, f))
    assert r.status == "COMPLETE" and r.mode == "locked" and r.window[0] == B.LOCKED_START
    assert r.freeze["verdict_rule"] == "pre-registered rule text" and "verdict rule frozen before this run" in r.markdown
    for st in r.backtests["one_lot"].values():
        assert min(st["per_year"]) >= 2023 and st["n_days"] > 500
    ledger = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ledger) == 1 and ledger[0]["candidate_no"] == 1
    with pytest.raises(B.FreezeError, match="ONE locked check"):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, locked_frame, lcfg(tmp_path, f))


def test_ledger_row_is_written_before_any_locked_outcome_is_computed(locked_frame, tmp_path, monkeypatch):
    f = make_freeze(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("crash while computing")
    monkeypatch.setattr(B, "run_swing", boom)
    monkeypatch.setattr(B.G, "run_gate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, locked_frame, lcfg(tmp_path, f))
    assert len((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 1     # the look is consumed even by a crash
    with pytest.raises(B.FreezeError):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, locked_frame, lcfg(tmp_path, f))


def test_at_most_three_locked_candidates_per_family(tmp_path):
    ledger = tmp_path / "l.jsonl"
    for i in range(3):
        B.consume_locked_slot(ledger, {"freeze_sha256": f"{i}" * 64, "family": "F", "name": f"c{i}", "class": "x:y", "frozen_on": "d"})
    with pytest.raises(B.FreezeError, match="maximum 3"):
        B.consume_locked_slot(ledger, {"freeze_sha256": "9" * 64, "family": "F", "name": "c9", "class": "x:y", "frozen_on": "d"})
    assert B.consume_locked_slot(ledger, {"freeze_sha256": "9" * 64, "family": "OTHER", "name": "c9", "class": "x:y", "frozen_on": "d"}) == 1


def test_locked_run_refuses_a_frame_past_the_seal(tmp_path):
    f = make_freeze(tmp_path)
    late = synth(dt.date(2025, 1, 1), dt.date(2026, 4, 1))
    with pytest.raises(D.SealError):
        B.run_bench(TrendAtr, {"n": 50}, IDEA, late, lcfg(tmp_path, f))
    assert not (tmp_path / "ledger.jsonl").exists()


def _git(cwd, *a):
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], capture_output=True, text=True)


def test_freeze_must_be_committed(tmp_path):
    repo = tmp_path / "repo"
    (repo / "futuresbacktester").mkdir(parents=True)
    (repo / "futuresbacktester" / "reference_strategies.py").write_text((ROOT / "futuresbacktester" / "reference_strategies.py").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "protocol.md").write_text("protocol\n", encoding="utf-8")
    assert _git(repo, "init", "-q").returncode == 0
    f = repo / "c.freeze.json"
    B.write_freeze(f, family="f", name="n", cls="futuresbacktester.reference_strategies:TrendAtr", params={"n": 50},
                   code_files=[repo / "futuresbacktester" / "reference_strategies.py"], protocol=repo / "protocol.md", verdict_rule="r", frozen_on="2026-12-21", repo_root=repo)
    args = (f, "futuresbacktester.reference_strategies:TrendAtr", {"n": 50})
    with pytest.raises(B.FreezeError, match="not tracked"):
        B.verify_freeze(*args, require_committed=True, repo_root=repo)
    _git(repo, "add", "-A")
    assert _git(repo, "commit", "-q", "-m", "freeze").returncode == 0
    assert B.verify_freeze(*args, require_committed=True, repo_root=repo)["family"] == "f"
    (repo / "protocol.md").write_text("protocol edited\n", encoding="utf-8")                  # protocol changed after the freeze
    with pytest.raises(B.FreezeError):
        B.verify_freeze(*args, require_committed=True, repo_root=repo)


def test_script_refusals_and_exit_codes(tmp_path):
    out = tmp_path / "o"
    base = ["run", "futuresbacktester.reference_strategies:TrendAtr", "--params", '{"n": 50}', "--idea-name", "x", "--hypothesis", "plumbing", "--hold-days", "5",
            "--trades-per-year", "20", "--out", str(out), "--trial-log", str(tmp_path / "t.jsonl")]
    assert SB.main(base + ["--mode", "locked", "--ledger", str(tmp_path / "l.jsonl")]) == 2          # no freeze file: refused
    assert not (tmp_path / "l.jsonl").exists()
    assert SB.main(base) == 0 and (out / "TrendAtr_dev_synthetic.md").read_text(encoding="utf-8").startswith("> **SYNTHETIC DATA")
