"""Swing strategy onboarding gate (T10): the daily-bar sibling of ``onboard_strategy``.

    python -m futuresbacktester.scripts.onboard_swing_strategy <module:Class> [--params JSON] [--synthetic N_DAYS | --symbol MES --start YYYY-MM-DD --end YYYY-MM-DD]
        [--seed 7] [--cuts 8] [--equity 5000] [--fixed-qty N] [--config FILE] [--economics enforce|report] [--tol 1e-9] [--out DIR]

Runs ``futuresbacktester.gate.run_gate`` (static scan, prefix invariance, backtest prefix check, replay through ``FakeSwingBroker``, EodPipeline replay,
STRESS economics at the account's size). Real data goes ONLY through the guarded ``futuresbacktester.data`` reader (hard cap 2026-03-12).
The strategy class is built as ``Class(**params)``; a class with a required first parameter is handed the frame of each run (used by the gate's
mutation tests).

Writes ``<out>/<name>/report.md`` and exactly one of ``PASS.json`` / ``FAIL.json`` / ``PENDING_T15.json``. Exit status: 0 PASS, 1 FAIL, 3 PENDING_T15
(only with ``--no-eod-replay``: the EodPipeline replay was left out; this is NOT a pass and must not enable a live runner), 2 usage error.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path

import pandas as pd

from futuresbacktester import gate as G
from futuresbacktester.backtest import AccountSpec, exec_frame_from_daily
from futuresbacktester.config import load_swing_config
from futuresbacktester.eod_replay import install as install_eod_replay
from futuresbacktester.fees import load_fee_profile
from futuresbacktester.sizing import SizingSpec

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "swing" / "example_paper.toml"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "research_results" / "onboarding_swing"
_MULT = {"MES": 5.0, "MNQ": 2.0, "ES": 50.0, "NQ": 20.0}
_STATUS_FILES = ("PASS.json", "FAIL.json", "PENDING_T15.json")


def _load_class(spec: str):
    if ":" not in spec:
        raise ValueError("plugin must be module:Class")
    mod, cls = spec.split(":", 1)
    m = importlib.import_module(mod)
    return m, getattr(m, cls)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="onboard_swing_strategy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plugin")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--synthetic", type=int, default=None, metavar="N_DAYS")
    ap.add_argument("--symbol", default="MES")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cuts", type=int, default=8)
    ap.add_argument("--equity", type=float, default=5000.0)
    ap.add_argument("--fixed-qty", type=int, default=None)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--economics", default="enforce", choices=("enforce", "report"))
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--no-eod-replay", action="store_true", help="leave the EodPipeline replay out (the result is then PENDING_T15, exit 3, never a PASS)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        module, cls = _load_class(a.plugin)
        params = json.loads(a.params)
        cfg = load_swing_config(a.config)
        profile = load_fee_profile(cfg.fee_profile)
        if a.symbol not in _MULT:
            raise ValueError(f"symbol must be one of {sorted(_MULT)}")
        spec = SizingSpec(a.symbol, _MULT[a.symbol], profile.margin_usd(a.symbol if a.symbol in ("MES", "MNQ") else "MES", "initial"),
                          profile.margin_usd(a.symbol if a.symbol in ("MES", "MNQ") else "MES", "maintenance"), 0.25)
        acct = AccountSpec(a.equity, spec, cfg.risk)
        if a.synthetic is not None or not a.start:
            frame = G.synthetic_frame(a.synthetic or 600, a.seed)
            econ = None
            data_note = f"synthetic seeded {a.seed}, {len(frame)} days"
        else:
            from futuresbacktester.data import build_daily, load_minutes, signal_series
            end_ns = int(pd.Timestamp(a.end or "2026-03-12", tz="UTC").value) + 86_400_000_000_000 if a.end else None
            df = build_daily(load_minutes(a.symbol, a.start, end_ns), a.symbol)
            frame = signal_series(df)
            econ = exec_frame_from_daily(df)
            data_note = f"{a.symbol} {frame.index[0]}..{frame.index[-1]} ({len(frame)} days) through the guarded reader (cap 2026-03-12)"
        factory = (lambda fr: cls(fr, **params)) if G._needs_frame(cls) else (lambda: cls(**params))
        cuts = G._default_cuts(len(frame))[: max(1, a.cuts)]
        prev_hook = G.EOD_PIPELINE_REPLAY
        if not a.no_eod_replay:
            install_eod_replay()                                           # T10 closed: the replay runs through the real EodPipeline
        try:
            rep = G.run_gate(factory, frame, acct, source=inspect.getsource(module), name=cls.__name__, cuts=cuts, fixed_qty=a.fixed_qty,
                             economics=a.economics, profile=profile, econ_frame=econ, tol=a.tol)
        finally:
            G.EOD_PIPELINE_REPLAY = prev_hook
    except (ValueError, FileNotFoundError, TypeError, ImportError, AttributeError, KeyError, OSError, PermissionError) as e:
        print(f"onboard_swing_strategy: {e}", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else DEFAULT_OUT
    d = out / cls.__name__
    d.mkdir(parents=True, exist_ok=True)
    for f in _STATUS_FILES:
        (d / f).unlink(missing_ok=True)
    (d / "report.md").write_text(rep.markdown(f"{a.plugin} ({data_note})"), encoding="utf-8")
    fname = {"PASS": "PASS.json", "FAIL": "FAIL.json", "PENDING_T15": "PENDING_T15.json"}[rep.integrity]
    (d / fname).write_text(json.dumps({"plugin": a.plugin, "params": params, "integrity": rep.integrity, "data": data_note,
                                        "checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in rep.checks]}, indent=2), encoding="utf-8")
    for c in rep.checks:
        print(f"{c.name:20s} {c.status}")
    print(f"INTEGRITY {rep.integrity}  ->  {d}")
    return {"PASS": 0, "FAIL": 1, "PENDING_T15": 3}[rep.integrity]


if __name__ == "__main__":
    sys.exit(main())
