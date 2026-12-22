# Strategy protocol template

A protocol is written and committed BEFORE any outcome statistic of the strategy exists. The strategy bench hashes this file into the freeze record, so
editing it after the freeze is detected.

1. **Hypothesis**: one sentence, including the information source and why it should not already be in the price.
2. **Data and windows**: development window, locked window (read once per frozen candidate), and what is never read.
3. **Rule**: exact entry, exit, stop and sizing rules and every parameter with its grid. The strategy class must pass the causality gate.
4. **Costs**: the cost and slippage scenarios used (a realistic one and a stress one). Net results are judged on the stress scenario.
5. **Trial count**: how many variants this protocol will spawn. Every new cell is a new trial; the count feeds the multiple-testing correction.
6. **Pass / fail rule**: fixed in advance; never relaxed after seeing results. Zero candidates is a valid result.
7. **Freeze**: the spec, parameters and the hashes of the code files are committed before the locked window is touched.
