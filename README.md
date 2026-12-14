# Player LTV forecasting

**Product question:** given a player's first eight calendar days (D0–D7), how much additional revenue might they generate on D8–D90? This synthetic study compares an historical mean, direct regression and a two-part model, evaluating both player-level error and cohort revenue. It is a research prototype, not an actual company forecast or a production-ready model.

## Decision and synthetic results

The target is **future net revenue D8–D90**, not revenue already earned by D7. A team can use cohort-level forecasts as one input to budget scenarios after validating them against real data and acquisition costs. No return on investment or causal effect is estimated here.

The 750-player late test cohort, seed 53, has $2,956.91 of synthetic future revenue:

| Model | MAE per player | RMSE per player | Predicted cohort revenue | Revenue bias |
|---|---:|---:|---:|---:|
| Historical mean | $7.01 | $17.06 | $3,298 | +11.6% |
| Direct ridge regression | $7.09 | $17.11 | $3,344 | +13.1% |
| Two-part model | $7.07 | $17.11 | $3,329 | +12.6% |

The historical mean performs slightly better on this test in MAE and aggregate bias, even though the two-part model is better on validation among the model families. The difference is small and conditional on the simulation; it does not justify declaring a production winner. Compare several later cohorts and uncertainty before making decisions. Most players have zero future revenue; low per-player MAE alone does not ensure a good cohort forecast.

![Synthetic predicted and observed revenue by cohort](results/cohorts.svg)

The top 1% of observed future earners is removed only in a **retrospective sensitivity analysis** in [results/metrics.json](results/metrics.json). This changes the outcome distribution and is not deployable, a basis for retraining, or a fair stand-alone comparison on all players. The test also reports the share of actual revenue captured among the top 10% ranked by each forecast; ties in the mean baseline follow stable order and should be treated as arbitrary. Reported values are in synthetic USD.

## Definitions and leakage controls

- One row per fictional player. Features: D0–D7 sessions, match count, wins, days active and observed early spending; target: sum of simulated transactions in D8–D90 inclusive. D7 revenue is a feature and is **not** included in the target.
- D0 is the UTC calendar day of registration. Training features are assumed available by the end of D7. Labels use a fixed as-of day and exclude players whose D90 window has not matured; an unobserved window is never filled with zero. No real event ingestion is implemented, and timestamps/late arrivals must be enforced in production.
- One purchase and an optional linked same-window refund per payer are generated in D8–D90. They are integer cents in a single fictional currency. Net amounts cannot be negative in this demonstration. Full refunds produce a zero target; the two-part model estimates probability of **positive net revenue**, not probability of any purchase. Real data may have partial refunds, cross-window refunds, chargebacks, multiple currencies and negative net targets, and would require a different model and explicit attribution policy. Duplicate transaction IDs are rejected.
- Training uses signup days 0–99, validation days 190–239 and test days 330–359. The gaps ensure the latest D90 label in training is mature before validation scoring and the latest validation label is mature before test scoring (all scoring at signup + 7). Players belong to one split. Parameter tuning uses validation only; test outcomes are used for final reporting and retrospective sensitivity checks.
- Direct ridge predictions are clipped at zero. The two-part expectation is the estimated probability of positive future net revenue multiplied by expected net amount among positive players; it uses logistic regression plus Gamma regression. For each model family, hyperparameters are chosen using validation MAE. This is an illustrative comparison, not a claim that MAE is the best decision criterion.

In the generator, conversion and spend are functions of simulated latent propensity and engagement. The observed features only imperfectly measure those latent variables. This constructed relationship is not evidence about real players. Zero revenue does not mean zero player value.

## Reproduce

Python 3.11+:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements-comparison.txt
python train.py --seed 53 --players 9000 --as-of-day 500 --output results/metrics.json
python -m unittest discover -s tests -v
```

All data is generated locally; dependencies are pinned. Tests cover D8/D90 boundaries, maturity, duplicate transactions, leakage guards and a financial metric. The included static SVG is generated from the published synthetic results. The project does not provide forecast intervals: these point models alone do not establish valid intervals for cohort revenue. Use a separately validated resampling or probabilistic approach, with special care for heavy tails and temporal dependence.

Before any deployment, validate event completeness, transaction idempotency, refund attribution, cohort stability, calibration, cost data and performance on multiple later periods. The training evaluation does not save or serve a production model. Related: [observed cohort LTV in SQL](https://github.com/anna-karpova-product-data/game-telemetry-retention-ltv).


## Extended comparison: nine methods on repeat-purchase data

The file [comparison.md](comparison.md) compares all requested approaches on **a separate synthetic population**, with multiple purchases and active/inactive states. It is distinct from the earlier single-purchase benchmark above. Run `python compare_methods.py` to regenerate its results.
