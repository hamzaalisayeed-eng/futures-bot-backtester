"""B1 backtest realism layer (pre-registration `research_results/b1_realism_preregistration.md`).

A re-simulation wrapper: generators, the cost model, the arbitrator and the paper engine are CALLED, never edited. With every switch OFF the layer
reproduces the saved trade lists exactly (tests/test_realism_parity.py and futuresbacktester/scripts/b1/parity_real.py)."""
