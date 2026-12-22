# futures-bot-backtester

A daily-bar backtester for swing (overnight) futures strategies that tries to catch its own lookahead.

> Status: engineering exercise. The three reference strategies are plumbing test fixtures, NOT trading edges. No strategy here is claimed to make money.

## Why this exists

A backtest that cannot tell you when it is cheating is worse than no backtest. This one ships a causality gate: before a strategy's result is reported at all, the strategy must give the same decisions when the future is removed,
when the future is replaced with garbage, and when the backtest is replayed one day at a time through a fake broker.

[YOUR EXPERIENCE: Which lookahead bug (yours or someone else's) convinced you that hygiene checks on features are not enough? What did it look like when you finally saw it?]

## What is in it

The package is `futuresbacktester/`. Module map:

| module(s) | what it does |
|---|---|
| `strategy` | the strategy interface: a pure function of completed daily bars that returns a target position and a stop. No data store, file, clock or network access is allowed (checked statically by the gate) |
| `backtest` | the engine: next-open fills, stops with gap handling, costs and slippage scenarios (`SwingRealism`), rolls, sizing for small accounts in the loop, block-bootstrap Monte Carlo |
| `friction_model`, `fees`, `realism/` | per-contract fees from a fee profile, spread, slippage ladders, latency, three fixed realism scenarios (BASE, REALISTIC, STRESS) |
| `sizing`, `portfolio`, `config` | small-account position sizing and risk budget; tools for several strategies sharing one account; strict configuration |
| `gate`, `eod_replay` | the causality gate and the replay through the end-of-day pipeline (below) |
| `bench`, `scripts/swing_bench.py` | one command that runs the break-even check, the gate and a development-window run, writes a freeze record, and allows one locked-window read per frozen candidate |
| `break_even` | the cheap pre-filter arithmetic (cost in basis points, required information coefficient and hit rate, trades needed for t = 2) |
| `orders`, `broker`, `simbroker`, `fake_broker`, `fake_live_broker`, `ledger`, `stops`, `guard`, `roll`, `eod` | the order model, fake brokers, intent ledger, stop manager, guard, roll scheduler and end-of-day pipeline that the replay checks run through (a copy of the same plumbing as the sister harness) |
| `cme_calendar`, `trading_calendar`, `session_calendar`, `clock`, `timeutil`, `instruments` | calendars, injected clocks, integer time arithmetic, contract registry |
| `reference_strategies` | turn-of-month, an IBS dip-buy and a dumb trend rule. They exercise the plumbing with simple, known, causal rules. They were not selected for performance and no outcome statistic is claimed for them |
| `synth` | a seeded synthetic bar generator so every test and demo runs without market data |
| `data` | the daily-bar types and builder (`DailyFrame`, `build_daily`) and the seal check; it ships no loader |

Flow of one candidate through the bench:

```
idea card -> break-even check (KILL stops the run)
          -> causality gate on DEV data (a FAIL stops the run)
          -> sizing feasibility -> backtest under BASE / REALISTIC / STRESS (sized and one-lot)
          -> drift-neutral report (alpha vs always-long, per year, long/short, top-5-trade share, bootstrap)
          -> freeze record (hash of protocol + code) -> ONE locked-window read, per frozen candidate
```

The causality gate (`gate`, `eod_replay`), in order:

1. static scan of the strategy source for forbidden access;
2. prefix invariance: decisions on day D are identical when computed from data cut at D, and replacing every later bar with garbage changes nothing;
3. backtest prefix invariance: fills up to day k-1 are identical whether the engine sees `frame[:k]` or the full frame;
4. replay through a fake broker must reproduce the backtest trade for trade;
5. replay through the end-of-day pipeline (reported PENDING, never PASS, until its hook is installed; `eod_replay.install()` does that and the `onboard_swing_strategy` script calls it);
6. economics (reported, or enforced for a real candidate).

The tests include mutation tests: strategies with planted lookahead (one that reads tomorrow's close, one that normalises with a statistic of the whole frame, one whose decisions depend on call history) that the gate must fail.

[YOUR EXPERIENCE: Why daily bars and overnight holds? What did you want this backtester to make impossible, and what did it make easier than you expected?]

## Run it

Requires Python 3.11 or newer (the commands below were run on Python 3.14.6). Dependencies, from `pyproject.toml`: `numpy`, `pandas`, `tzdata`; the `dev` extra adds `pytest>=8`.

```
pip install -e ".[dev]"
python -m pytest
python -m futuresbacktester.scripts.swing_bench run futuresbacktester.reference_strategies:TurnOfMonth ^
    --idea-name demo --hypothesis "plumbing demo, no edge claimed" --hold-days 5 --trades-per-year 12 --synthetic --out demo_out
```

(Use a backslash instead of `^` on Linux or macOS.) The demo runs on seeded synthetic bars and writes one markdown report (`demo_out/TurnOfMonth_dev_synthetic.md`) whose first line says that no number in it means anything about a market. Real-data loading is deliberately not part of this package: build `DailyFrame` objects from your own arrays (see `build_daily`).
Exit status of the bench: 0 complete, 1 stopped by the break-even filter or a causality failure, 2 refused or usage error. The demo above exits 0 with the idea rated WEAK by the break-even check; its gate table shows the pipeline-replay check as PENDING because that hook is not installed in this command, which is the intended "never a silent pass" behaviour.

## Testing

- `python -m pytest` collects the suite from `tests/` (`testpaths` and `pythonpath` are set in `pyproject.toml`). Measured in a clean temporary copy outside the source tree, with an isolated interpreter (`python -I -m pytest`): 116 tests passed in about 5.5 minutes, exit status 0. The gate and bench tests run real subprocesses and a tiny temporary git repository (for the freeze-must-be-committed rule), which is why it is not instant. The count is whatever pytest prints; it is not a quality score.
- No data folder and no environment variables are needed (`tests/test_self_contained.py`).
- Coverage by theme: engine behaviour (`test_backtest`: gap-through-stop fills, tighten-only stops); the gate and its mutants (`test_gate`, `test_eod_replay`); prefix invariance of each reference strategy (`test_strategies`); the bench, freeze and one-locked-read rules (`test_bench`); sizing and portfolio tools.

## Design decisions

- Causality is tested, not assumed. Prefix invariance, garbage-future replacement and a streaming replay through a fake broker catch lookahead that feature-level hygiene checks miss.
- The gate is itself mutation-tested. Planted-lookahead strategies must fail it; if a change to the gate lets one pass, a test fails.
- Pre-registration built into the tool. The bench writes a freeze record (hash of the protocol document in `docs/protocol_template.md` and of the code), refuses a locked-window read without a committed freeze, and writes the ledger row before any locked outcome is computed.
- Sealed holdout. A development window and a locked window are fixed in code; data past the seal date is refused in every mode; a family may consume only a small, fixed number of locked reads.
- Drift-neutral reporting. Statistics are alpha versus always-long (robust and week-clustered t), so a rising market is not reported as skill; the bench never prints "edge", "confirmed" or "deploy".
- Sized and one-lot runs side by side. Account granularity (can one micro lot even fit the risk budget?) is separated from the signal itself.
- Cost scenarios are fixed ahead of time (BASE, REALISTIC, STRESS) and never tuned on results.

## Results and limits

- Test results: the suite passes in a clean copy (no data folder, no environment variables).
- The reference strategies' outputs on synthetic data show that the plumbing runs end to end. They say nothing about markets.
- The gate proves a strategy is causal with respect to the checks listed, not that it is sound. A bug in the engine's order and fill logic can still leak the future; the case study on a lookahead in trade selection
  (research repository, `docs/case_studies.md`) is why the replay check exists.
- All data is synthetic; no real data is included. `data.load_minutes` enforces the seal date and then raises `NotImplementedError`: real-data loading is not part of this package.
- The fee profile `config/fee_profiles/example_fee_profile.toml` is obviously fake (broker `EXAMPLE_ONLY`). Replace it with verified numbers before relying on any cost figure.
- Everything broker-facing ran only against fakes. The IBKR-style adapter, roll handling and calendar rules in the sister harness have never run against a real broker, contract roll or exchange; IBKR behaviours are unverified. The replay driver here is a stand-in for a real order pipeline. Calendar rules were not checked against a live exchange page.

[YOUR EXPERIENCE: What did you learn about backtesting costs and fills that you would not have believed before you built this? One surprising number is enough.]

## Honest caveats

- Daily bars only; intra-bar order is unknown, so every same-day fill convention is a modelling choice.
- Single author, no external review of the engine.
- No edge is claimed. The related research (research repository) was almost uniformly negative.

## What this is not

Not trading advice, not a validated backtesting framework for real capital, and not evidence of any edge. No claim is made about profitability.

## Related projects

- `algorithmic-trading-system-test-harness`: the offline test harness for a once-a-day trading system (fake broker, conformance suite with mutation tests, intent ledger, stops, kill latch).
- `preregistered-trading-research`: the method and the trial log of the research behind this tool, including the case study that motivated the replay check.

## License

MIT, see `LICENSE`. See `NOTICE.md` for data and vendor notes. The protocol template in `docs/protocol_template.md` is the document the bench hashes into the freeze record.
