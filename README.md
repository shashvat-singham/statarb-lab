<div align="center">
<!-- hero -->

# Stat Arb Lab

**Most of what a pairs backtest finds is the search. This one counts it.**

[![Live demo](https://img.shields.io/badge/Live%20demo-statarb--lab.vercel.app-2ea44f?style=for-the-badge&logo=vercel&logoColor=white)](https://statarb-lab.vercel.app)

![Next.js](https://img.shields.io/badge/Next.js-000000?logo=nextdotjs&logoColor=white) ![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=white) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white) ![Vitest](https://img.shields.io/badge/Vitest-6E9F18?logo=vitest&logoColor=white) ![Vercel](https://img.shields.io/badge/Vercel-000000?logo=vercel&logoColor=white)

<a href="https://statarb-lab.vercel.app"><img src="docs/demo/demo.gif" alt="Stat Arb Lab in action" width="880"></a>

<sub>Recorded on the live site · <a href="docs/demo/demo.mp4">full-quality video (MP4)</a></sub>

<!-- /hero -->
</div>

## The study

Twenty-eight pairs from eight liquid crypto assets, 1,000 hourly bars. Every pair goes through four
filters, in this order:

**1 · Cointegration, on the right critical values.** Engle–Granger: regress one log price on the
other, test the residual for a unit root, lag order by AIC over Schwert's ⌊12(T/100)^¼⌋. The critical
values are the *residual* ones — at 5%, −3.34 rather than −2.86 — because the cointegrating vector was
estimated from the same sample. Using the ordinary Dickey–Fuller table here is the single most common
way pairs research discovers relationships in noise. The test's actual size is measured against 200
independent random walks in the suite rather than assumed.

**2 · A hedge ratio that is allowed to move.** β is the state of a Kalman filter:

```
observation:  y_t = α_t + β_t·x_t + ε_t,   ε ~ N(0, R)
state:        [α_t, β_t] = [α_{t−1}, β_{t−1}] + η_t,   η ~ N(0, Q = δ/(1−δ)·R)
```

Two decisions worth naming. Q is set *relative to* R rather than absolutely, which makes δ scale-free
— it is the fraction of observation noise the hedge ratio may absorb per bar, and it means the same
thing on any pair. And R itself is estimated online from an EWMA of past innovations, with the first
fifty burned: the filter starts at β = 1, so on ETH against BTC its opening error is the whole
log-price gap, around 3 against a steady-state innovation nearer 0.003. One such observation poisons R
by six orders of magnitude, takes a thousand bars to decay out, and the visible symptom is a z-score
that never reaches 2 and a strategy that never trades at all.

**3 · Walk forward.** Parameters chosen on 400 bars, traded on the next 150, rolled. This does not
make a strategy honest — the grid was chosen by someone who had seen the sample — but it separates
parameter fitting from evaluation and produces a *count* of configurations tried, which is the number
step 4 needs and which is otherwise never recorded anywhere.

**4 · Deflate by that count.** The maximum of 144 draws from a zero-mean distribution is not zero. The
deflated Sharpe ratio (Bailey & López de Prado) benchmarks the observed Sharpe against the one the
best of N trials would reach by luck alone,

```
E[max SR] ≈ σ_trials · [ (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ]
```

and evaluates the probabilistic Sharpe ratio against *that* rather than against zero — adjusted for
the negative skew and fat tails a mean-reversion strategy always has. Then a **rotation test**: the
positions are moved in time against the returns they were meant to predict, keeping both
distributions and all autocorrelation exactly and destroying only the alignment.

## The result

| | |
|---|---|
| Pairs tested | 28 |
| Cointegrated at 10% or better | 8 |
| Best out-of-sample Sharpe | ~10 annualised (BNB/ADA) |
| Configurations searched per pair | 144 |
| **Survive all four filters** | **0** |

Several pairs post out-of-sample Sharpes between 7 and 10 annualised. None of them survives being
deflated by the search that produced it. That is the finding, and it is the one worth publishing: a
study that reports its winners without reporting how many things it looked at is not evidence of
anything.

Nothing here says pairs trading does not work. It says that on this board, over this window, with
this rule, nothing survives being counted honestly.

## A units bug worth confessing

The first working version deflated every pair to exactly zero, which looked like admirable rigour and
was arithmetic. The trial Sharpes were being collected annualised while the observed Sharpe was
per-bar, so the luck benchmark was inflated by √8760 and no result could ever clear it. The type now
documents the requirement and the fix is one line — but a deflation that always returns zero is
indistinguishable from a deflation that works, right up until somebody checks.

## What the tests hold down

`npm test` — 31 tests, no network:

- **Test calibration.** The ADF's size measured against 200 random walks (rejects a true null at
  roughly its nominal rate) and its power against 100 stationary series.
- **Parameter recovery.** The OU fit recovers a known half-life and equilibrium spread from simulated
  AR(1) data; the regression recovers known coefficients; the normal CDF and its inverse round-trip to
  twelve decimals.
- **Causality.** The Kalman filter is run twice, the second time with the tail of the data changed —
  every value before the change must come back bit-identical. And the whole rule is re-run with the
  signal shifted one bar, which must destroy the result.
- **Accounting.** Cost drag equals turnover times the rate, exactly; positions are only ever −1, 0 or
  +1; equity is the running sum of the returns.
- **The deflation actually deflates.** Two hundred strategies of pure noise are generated, the luckiest
  is selected, and its undeflated PSR looks fine while its DSR does not. A genuinely strong series is
  checked to survive, so the test is not just measuring pessimism.
- **A positive control.** A synthetic partner series built as ETH plus a stationary AR(1) wobble is
  put through the entire pipeline and must be found, traded and cleared — if the study cannot detect
  cointegration it constructed itself, nothing it says about real pairs is worth reading.

## Not claimed

- **Six weeks is six weeks.** 1,000 hourly bars. Every standard error here is wide, and the page says so.
- **No survivorship control.** Eight assets liquid *today*.
- **Execution is a flat cost.** No queue, no partial fills, no borrow, no funding on the short leg —
  and on an hourly rule that flips this often, funding alone could be the result.
- **The grid is not the search.** 144 configurations are counted. The choice of eight assets, of
  hourly bars, of a Kalman filter over a rolling window, of this entry rule at all — none of that is
  in the count, and every one was decided after seeing data. The deflated Sharpe is a lower bound on
  how much deflation is deserved.

## Layout

```
quant/stats.ts        moments, Sharpe, drawdown, normal CDF and its inverse, OLS
quant/adf.ts          augmented Dickey–Fuller with MacKinnon surfaces, and the OU fit
quant/kalman.ts       the dynamic hedge ratio, and a rolling-window one to compare against
quant/backtest.ts     the trading rule, cost accounting, walk-forward
quant/deflated.ts     probabilistic and deflated Sharpe, and the rotation test
quant/pipeline.ts     every pair, all four filters, ranked
app/, components/     the page
```

## Running it

```bash
npm test               # the statistics, offline, against a committed board
npm run snapshot       # refresh fixtures/hourly.json from Binance
npm run dev            # the page, at localhost:3000
```

## License

MIT.

## Tech stack

Next.js · React · TypeScript · Vitest · Vercel

## Deployment

Deployed on Vercel from this repository: every push to the production branch ships automatically, and pushes that only touch this README or `docs/demo/` are skipped.
