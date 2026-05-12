# Pure Alpha Strategy Framework

This project is educational software, not investment advice. The framework below describes how to evolve the agents toward a research process that seeks high total return while reducing uncompensated risk.

## Objective

Optimize for **risk-adjusted total return** instead of raw signal agreement. In practice, each trade should pass three gates:

1. **Expected return edge**: analyst signals should identify a clear long or short opportunity.
2. **Risk budget fit**: position size should shrink when realized volatility, drawdown, or weak consensus make the opportunity fragile.
3. **Portfolio construction fit**: capital should be concentrated in the best opportunities without violating exposure, cash, or margin constraints.

## Signal Stack

Use the existing analyst agents as complementary alpha sources:

- **Fundamental and valuation edge**: intrinsic value, quality, growth, balance-sheet strength, and cash-flow durability.
- **Behavioral and sentiment edge**: news, insider activity, crowding, and contrarian setups.
- **Technical and macro edge**: trend, volatility regime, momentum, and drawdown behavior.
- **Risk edge**: volatility-adjusted sizing, concentration caps, and drawdown-aware de-risking.

## Risk-Adjusted Sizing

The risk manager now starts from a hard per-name concentration cap and scales it down using:

- **Realized annualized volatility**: high-volatility names receive smaller budgets.
- **Maximum drawdown**: severe drawdowns reduce risk budgets unless other agents show exceptional reward.
- **Consensus conviction**: weak, mixed, or missing analyst agreement receives no new-position budget until the signal clears the minimum edge threshold.
- **Momentum confirmation**: aligned 63/126-day momentum can modestly increase the risk budget, while adverse momentum lowers the risk/reward assessment.
- **Existing exposure**: current long/short exposure is deducted before calculating additional capacity.

This turns `remaining_position_limit` into an alpha-aware risk budget rather than a fixed 20% allocation, and exposes an `alpha_assessment` with direction, blended momentum, momentum alignment, risk/reward score, signed alpha score, opportunity rank, percentile, and tradability flag for downstream decisioning.

## Cross-Sectional Alpha Ranking

After individual ticker scoring, opportunities are ranked across the active universe. The portfolio manager should allocate scarce capital and margin to the highest-ranked tradable alpha first. Low-ranked or below-threshold ideas can still be monitored, but they should not consume new risk budget until their consensus, trend confirmation, or risk/reward profile improves.

## Portfolio Manager Decision Rules

The portfolio manager should:

1. Allocate first to the highest-conviction ideas with supportive risk metrics.
2. Prefer long exposure when consensus is bullish and risk-adjusted limits are meaningful.
3. Prefer short exposure when consensus is bearish and margin/risk budgets permit it.
4. Scale down or hold when signals conflict, volatility is elevated, or drawdown indicates unrewarded tail risk.
5. Preserve cash when opportunity quality is poor; idle cash is better than forced exposure.
6. Treat the LLM decision as an intent that must pass deterministic guardrails for alpha tradability, signal alignment, cash, margin, risk regime, and per-name position capacity before it becomes an executable order.
7. Process executable intents in descending alpha-score order so lower-quality ideas do not consume cash or margin before better opportunities.

## Next Research Extensions

Good follow-on strategy work includes:

- Add factor-neutral portfolio constraints for beta, sector, size, value, quality, and momentum.
- Add expected-return calibration from historical signal hit rates in the backtester.
- Add pair-trading and market-neutral baskets to separate alpha from broad market beta.
- Add drawdown stop rules and profit-taking rules at the execution layer.
- Add walk-forward validation so strategy parameters are selected out of sample.
