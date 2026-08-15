/**
 * The trading rule, and the accounting that decides whether it is worth anything.
 *
 * Every decision here is made from information available strictly before the bar it is
 * applied to: the z-score observed at the close of bar t sets the position held *through*
 * bar t+1, and the return of bar t+1 is what that position earns. The single most common
 * way a pairs backtest lies is by netting the two into the same index, which quietly
 * grants a bar of foresight and roughly doubles the Sharpe. There is a test in the suite
 * that shifts the signal by one bar and requires the result to collapse.
 *
 * Costs are charged on gross turnover in basis points, which for a spread trade means the
 * full round trip of both legs. Position sizes are normalised so gross exposure is one
 * unit, so a Sharpe here is comparable across pairs with very different hedge ratios.
 */

import {kalmanHedge} from "./kalman";
import {maxDrawdown, mean, sharpe, skewness, kurtosis, stdev} from "./stats";

export const BARS_PER_YEAR = 24 * 365;

export type StrategyConfig = {
  /** Enter when |z| exceeds this. */
  entryZ: number;
  /** Exit when |z| falls back inside this. */
  exitZ: number;
  /** Abandon the trade if |z| runs beyond this — the spread has probably broken. */
  stopZ: number;
  /** Round-trip cost in basis points of gross notional. */
  costBps: number;
  /** Kalman responsiveness. */
  delta: number;
  /** Bars discarded while the filter finds its footing. */
  warmup: number;
};

export const DEFAULT_STRATEGY: StrategyConfig = {
  entryZ: 2,
  exitZ: 0.5,
  stopZ: 4,
  costBps: 10,
  delta: 1e-4,
  warmup: 100
};

export type BacktestResult = {
  returns: number[];
  positions: number[];
  z: number[];
  beta: number[];
  equity: number[];
  trades: number;
  turnover: number;
  stats: {
    sharpeAnnual: number;
    meanBarReturn: number;
    volAnnual: number;
    totalReturn: number;
    maxDrawdown: number;
    hitRate: number;
    barsInMarket: number;
    skew: number;
    kurtosis: number;
    costDrag: number;
  };
};

/**
 * Run the rule over two log-price series.
 *
 * The spread is the Kalman one-step prediction error, standardised by its own predicted
 * variance — which is the filter's estimate of how surprised it should be, not a rolling
 * standard deviation bolted on afterwards. When the relationship is unstable the filter
 * widens its own bands and stops calling ordinary moves extreme, which is exactly the
 * behaviour a fixed z-score window fails to produce.
 */
export function backtest(logX: number[], logY: number[], config: StrategyConfig = DEFAULT_STRATEGY): BacktestResult {
  const n = Math.min(logX.length, logY.length);
  const filter = kalmanHedge(logX, logY, {delta: config.delta});

  const returns: number[] = [];
  const positions: number[] = [];
  const equity: number[] = [];

  let position = 0;
  let previousPosition = 0;
  let trades = 0;
  let turnover = 0;
  let costTotal = 0;
  let cumulative = 0;
  let barsInMarket = 0;

  for (let t = config.warmup; t < n - 1; t++) {
    const z = filter.z[t];

    // Decide from bar t, hold through bar t+1.
    if (position === 0) {
      if (z > config.entryZ && z < config.stopZ) position = -1;
      else if (z < -config.entryZ && z > -config.stopZ) position = 1;
    } else if (Math.abs(z) < config.exitZ || Math.abs(z) > config.stopZ) {
      position = 0;
    }

    const beta = filter.beta[t];
    const scale = 1 / (1 + Math.abs(beta));

    // Log returns of each leg over the *next* bar.
    const returnX = logX[t + 1] - logX[t];
    const returnY = logY[t + 1] - logY[t];
    const spreadReturn = scale * (returnY - beta * returnX);

    const change = Math.abs(position - previousPosition);
    if (change > 0) trades++;
    turnover += change;
    const cost = (change * config.costBps) / 10_000;
    costTotal += cost;

    const barReturn = position * spreadReturn - cost;
    if (position !== 0) barsInMarket++;

    returns.push(barReturn);
    positions.push(position);
    cumulative += barReturn;
    equity.push(cumulative);
    previousPosition = position;
  }

  const active = returns.filter((_, i) => positions[i] !== 0);
  const barSharpe = sharpe(returns);

  return {
    returns,
    positions,
    z: filter.z.slice(config.warmup, n - 1),
    beta: filter.beta.slice(config.warmup, n - 1),
    equity,
    trades,
    turnover,
    stats: {
      sharpeAnnual: barSharpe * Math.sqrt(BARS_PER_YEAR),
      meanBarReturn: mean(returns),
      volAnnual: stdev(returns) * Math.sqrt(BARS_PER_YEAR),
      totalReturn: cumulative,
      maxDrawdown: maxDrawdown(returns).depth,
      hitRate: active.length ? active.filter(r => r > 0).length / active.length : 0,
      barsInMarket: returns.length ? barsInMarket / returns.length : 0,
      skew: skewness(returns),
      kurtosis: kurtosis(returns),
      costDrag: costTotal
    }
  };
}

export type WalkForwardResult = {
  /** Out-of-sample returns, concatenated across folds. */
  returns: number[];
  folds: {
    trainFrom: number;
    trainTo: number;
    testTo: number;
    chosen: StrategyConfig;
    inSampleSharpe: number;
    outOfSampleSharpe: number;
  }[];
  /**
   * Every configuration tried, as a **per-observation** Sharpe.
   *
   * Not annualised, deliberately. The deflated Sharpe ratio compares the observed Sharpe
   * against the spread of the trial Sharpes, and feeding it annualised trials against a
   * per-bar observation inflates the luck benchmark by √8760 — which deflates every
   * result to zero and looks, misleadingly, like admirable rigour.
   */
  trialSharpes: number[];
  oosSharpeAnnual: number;
  isSharpeAnnual: number;
};

/**
 * Walk forward: choose parameters on a training window, trade the window after it, roll.
 *
 * The point is not that walk-forward makes a strategy honest — it does not, since the
 * grid was still chosen by a person who has seen the whole sample. The point is that it
 * separates *parameter* fitting from evaluation, and produces a count of how many
 * configurations were tried, which is the quantity the deflated Sharpe ratio needs and
 * which is otherwise never recorded anywhere.
 */
export function walkForward(
  logX: number[],
  logY: number[],
  grid: Partial<StrategyConfig>[],
  {trainBars = 400, testBars = 150, base = DEFAULT_STRATEGY} = {}
): WalkForwardResult {
  const n = Math.min(logX.length, logY.length);
  const folds: WalkForwardResult["folds"] = [];
  const oosReturns: number[] = [];
  const trialSharpes: number[] = [];

  for (let start = 0; start + trainBars + testBars <= n; start += testBars) {
    const trainX = logX.slice(start, start + trainBars);
    const trainY = logY.slice(start, start + trainBars);

    let best: {config: StrategyConfig; sharpe: number} | null = null;
    for (const candidate of grid) {
      const config = {...base, ...candidate, warmup: Math.min(base.warmup, Math.floor(trainBars / 4))};
      const result = backtest(trainX, trainY, config);
      if (result.returns.length < 20) continue;
      trialSharpes.push(sharpe(result.returns));
      if (!best || result.stats.sharpeAnnual > best.sharpe) best = {config, sharpe: result.stats.sharpeAnnual};
    }
    if (!best) continue;

    // The test window is run with the filter warmed on the training data immediately
    // before it, so the out-of-sample period starts with a hedge ratio rather than with
    // a guess — but no test-window observation ever touches the parameter choice.
    const testX = logX.slice(start, start + trainBars + testBars);
    const testY = logY.slice(start, start + trainBars + testBars);
    const full = backtest(testX, testY, {...best.config, warmup: best.config.warmup});
    const oosSlice = full.returns.slice(trainBars - best.config.warmup);

    oosReturns.push(...oosSlice);
    folds.push({
      trainFrom: start,
      trainTo: start + trainBars,
      testTo: start + trainBars + testBars,
      chosen: best.config,
      inSampleSharpe: best.sharpe,
      outOfSampleSharpe: sharpe(oosSlice) * Math.sqrt(BARS_PER_YEAR)
    });
  }

  return {
    returns: oosReturns,
    folds,
    trialSharpes,
    oosSharpeAnnual: sharpe(oosReturns) * Math.sqrt(BARS_PER_YEAR),
    isSharpeAnnual: folds.length ? mean(folds.map(f => f.inSampleSharpe)) : 0
  };
}

/** The parameter grid, small and stated, because its size is part of the result. */
export function defaultGrid(): Partial<StrategyConfig>[] {
  const grid: Partial<StrategyConfig>[] = [];
  for (const entryZ of [1.5, 2, 2.5, 3]) {
    for (const exitZ of [0, 0.5, 1]) {
      for (const delta of [1e-5, 1e-4, 1e-3]) {
        grid.push({entryZ, exitZ, delta});
      }
    }
  }
  return grid;
}
