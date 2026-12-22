"""Swing strategy test bench: one command.

  python -m futuresbacktester.scripts.swing_bench run <module:Class> --idea-name NAME --hypothesis TEXT --hold-days D --trades-per-year N
        [--params JSON] [--mode dev|locked] [--synthetic | --real --symbol MES] [--seed 7] [--equity 5000] [--config FILE]
        [--freeze FILE --ledger FILE] [--variants N] [--continue-on-kill] [--trial-log FILE] [--out DIR]
  python -m futuresbacktester.scripts.swing_bench freeze <module:Class> --family F --name N --protocol FILE --verdict-rule TEXT --frozen-on YYYY-MM-DD
        --code-file FILE [--code-file FILE ...] [--params JSON] --out FILE

Defaults are SAFE: synthetic data, DEV mode. Real data needs ``--real`` and goes through the guarded reader (hard cap 2026-03-12). ``--mode locked``
needs a committed freeze file and writes one row to the locked ledger BEFORE it computes anything; a second locked run of the same freeze is refused.
Exit status: 0 complete, 1 stopped by the break-even KILL or a causality FAIL, 2 refused or usage error (window, seal, freeze).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import pandas as pd

from futuresbacktester import bench as B
from futuresbacktester import gate as G
from futuresbacktester.config import load_swing_config
from futuresbacktester.fees import load_fee_profile
from futuresbacktester.sizing import SizingSpec

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "swing" / "example_paper.toml"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "research_results" / "swing_bench"
DEFAULT_LEDGER = Path(__file__).resolve().parents[2] / "research_results" / "swing_bench_locked_ledger.jsonl"
DEFAULT_TRIALS = Path(__file__).resolve().parents[2] / "research_results" / "swing_bench_trials.jsonl"
_MULT = {"MES": 5.0, "MNQ": 2.0}


def _load_class(spec: str):
    if ":" not in spec:
        raise ValueError("plugin must be module:Class")
    mod, cls = spec.split(":", 1)
    return getattr(importlib.import_module(mod), cls)


def _synthetic(mode: str, seed: int):
    lo, hi = B.DEV_START, (B.DEV_END if mode == "dev" else B.LOCKED_END)
    n = len(pd.bdate_range(lo, hi))
    return G.synthetic_frame(n, seed, start=lo.isoformat())


def cmd_run(a) -> int:
    cls = _load_class(a.plugin)
    params = json.loads(a.params)
    cfg_file = load_swing_config(a.config)
    profile = load_fee_profile(cfg_file.fee_profile)
    if a.symbol not in _MULT:
        raise ValueError(f"symbol must be one of {sorted(_MULT)}")
    spec = SizingSpec(a.symbol, _MULT[a.symbol], profile.margin_usd(a.symbol, "initial"), profile.margin_usd(a.symbol, "maintenance"), 0.25)
    idea = B.IdeaCard(a.idea_name, a.hypothesis, a.hold_days, a.trades_per_year, a.variants)
    cfg = B.BenchConfig(a.mode, a.symbol, spec, cfg_file.risk, profile, a.equity, "real" if a.real else "synthetic", freeze_path=a.freeze,
                        ledger_path=(a.ledger or str(DEFAULT_LEDGER)) if a.mode == "locked" else None, trial_log=a.trial_log or str(DEFAULT_TRIALS),
                        require_committed=not a.no_commit_check, continue_on_kill=a.continue_on_kill)
    if a.real:
        end = (B.DEV_END if a.mode == "dev" else B.LOCKED_END).isoformat()
        frame, exe = B.load_real_frames(a.symbol, B.DEV_START.isoformat(), end)
    else:
        frame, exe = _synthetic(a.mode, a.seed), None
    res = B.run_bench(cls, params, idea, frame, cfg, exec_frame=exe)
    out = Path(a.out) if a.out else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{cls.__name__}_{a.mode}_{cfg.data_source}.md"
    f.write_text(res.markdown, encoding="utf-8")
    print(f"{res.status}  idea={res.idea.get('verdict')}  gate={res.gate.get('integrity')}  ->  {f}")
    return 0 if res.status == "COMPLETE" else 1


def cmd_freeze(a) -> int:
    cls = _load_class(a.plugin)
    cls_path = f"{cls.__module__}:{cls.__name__}"
    spec = B.write_freeze(a.out, family=a.family, name=a.name, cls=cls_path, params=json.loads(a.params), code_files=a.code_file, protocol=a.protocol,
                          verdict_rule=a.verdict_rule, frozen_on=a.frozen_on)
    print(f"freeze written to {a.out} ({len(spec['files'])} code files + protocol hashed). COMMIT it before the locked check.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="swing_bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("plugin")
    r.add_argument("--params", default="{}")
    r.add_argument("--mode", default="dev", choices=("dev", "locked"))
    g = r.add_mutually_exclusive_group()
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--real", action="store_true")
    r.add_argument("--symbol", default="MES")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--equity", type=float, default=5000.0)
    r.add_argument("--config", default=str(DEFAULT_CONFIG))
    r.add_argument("--idea-name", required=True)
    r.add_argument("--hypothesis", required=True)
    r.add_argument("--hold-days", type=float, required=True)
    r.add_argument("--trades-per-year", type=float, required=True)
    r.add_argument("--variants", type=int, default=1)
    r.add_argument("--freeze")
    r.add_argument("--ledger")
    r.add_argument("--trial-log")
    r.add_argument("--continue-on-kill", action="store_true")
    r.add_argument("--no-commit-check", action="store_true", help="tests only: skip the git check of the freeze")
    r.add_argument("--out")
    f = sub.add_parser("freeze")
    f.add_argument("plugin")
    f.add_argument("--params", default="{}")
    f.add_argument("--family", required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--protocol", required=True)
    f.add_argument("--verdict-rule", required=True)
    f.add_argument("--frozen-on", required=True)
    f.add_argument("--code-file", action="append", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return cmd_run(a) if a.cmd == "run" else cmd_freeze(a)
    except (B.FreezeError, B.WindowError, PermissionError, ValueError, FileNotFoundError, ImportError, AttributeError, KeyError, TypeError) as e:
        print(f"swing_bench: REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
