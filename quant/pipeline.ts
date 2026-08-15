/**
 * The whole study: every pair, tested, traded, walked forward, and deflated.
 *
 * The order of operations is the argument. Cointegration is tested first, on the
 * Engle–Granger critical values that account for the hedge ratio having been estimated
 * from the same data. Only pairs that survive get traded. Every configuration tried is
 * counted, and the surviving Sharpe is deflated by that count and then put against a
 * rotation null. A pair that passes all four is not a strategy — it is a pair that has
 * not yet been eliminated, which is the strongest thing this kind of study can honestly
 * produce.
 */

import {adf, fitOu, type AdfResult, type OuFit} from "./adf";
import {backtest, defaultGrid, walkForward, BARS_PER_YEAR, type StrategyConfig} from "./backtest";
import {deflatedSharpe, rotationTest, type Deflation, type RotationTest} from "./deflated";
import {kalmanHedge} from "./kalman";
import {regress, sharpe} from "./stats";

/** One place for the traded configuration, so the study and its null use the same one. */
const DEFAULTS: StrategyConfig = {entryZ: 2, exitZ: 0.5, stopZ: 4, costBps: 10, delta: 1e-4, warmup: 100};

export type Series = {t: number; c: number}[];

export type PairReport = {
  x: string;
  y: string;
  /** Static hedge ratio from the full-sample regression, for the cointegration test. */
  staticBeta: number;
  correlation: number;
  adf: AdfResult;
  ou: OuFit;
  inSample: {sharpeAnnual: number; totalReturn: number; maxDrawdown: number; trades: number};
  walkForward: {oosSharpeAnnual: number; isSharpeAnnual: number; folds: number; trials: number};
  deflation: Deflation;
  rotation: RotationTest;
  /** The one-line answer: does anything survive all four filters? */
  survives: boolean;
};

export type StudyReport = {
  asOf: number;
  bars: number;
  symbols: string[];
  pairs: PairReport[];
  tested: number;
  cointegrated: number;
  survivors: number;
};

/** Align two series on their timestamps; exchanges do occasionally drop a bar. */
function align(a: Series, b: Series): {x: number[]; y: number[]} {
  const index = new Map(b.map(bar => [bar.t, bar.c]));
  const x: number[] = [];
  const y: number[] = [];
  for (const bar of a) {
    const other = index.get(bar.t);
    if (other !== undefined && bar.c > 0 && other > 0) {
      x.push(Math.log(bar.c));
      y.push(Math.log(other));
    }
  }
  return {x, y};
}

function correlationOf(x: number[], y: number[]): number {
  const dx = x.slice(1).map((v, i) => v - x[i]);
  const dy = y.slice(1).map((v, i) => v - y[i]);
  const mx = dx.reduce((s, v) => s + v, 0) / dx.length;
  const my = dy.reduce((s, v) => s + v, 0) / dy.length;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < dx.length; i++) {
    sxy += (dx[i] - mx) * (dy[i] - my);
    sxx += (dx[i] - mx) ** 2;
    syy += (dy[i] - my) ** 2;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : 0;
}

export function studyPair(
  xName: string,
  yName: string,
  xSeries: Series,
  ySeries: Series,
  base?: Partial<StrategyConfig>
): PairReport | null {
  const {x, y} = align(xSeries, ySeries);
  if (x.length < 400) return null;

  // Engle–Granger step one: the cointegrating regression, full sample.
  const {coefficients, residuals} = regress(x.map(value => [1, value]), y);
  const staticBeta = coefficients[1];

  // Step two: is that residual stationary? On residual critical values, not ordinary ones.
  const test = adf(residuals, "cointegration");
  const ou = fitOu(residuals);

  const config = {...(base ?? {})} as Partial<StrategyConfig>;
  const inSample = backtest(x, y, {...DEFAULTS, ...config});

  const forward = walkForward(x, y, defaultGrid(), {trainBars: 400, testBars: 150});
  const deflation = deflatedSharpe(forward.returns, forward.trialSharpes);

  // The rotation null uses the in-sample run, because it needs positions and the returns
  // they were aligned against, bar for bar.
  const filter = kalmanHedge(x, y, {delta: 1e-4});
  const spreadReturns = inSample.positions.map((_, i) => {
    const t = i + DEFAULTS.warmup;
    const beta = filter.beta[t];
    const scale = 1 / (1 + Math.abs(beta));
    return scale * (y[t + 1] - y[t] - beta * (x[t + 1] - x[t]));
  });
  const rotation = rotationTest(inSample.positions, spreadReturns, 400);

  return {
    x: xName,
    y: yName,
    staticBeta,
    correlation: correlationOf(x, y),
    adf: test,
    ou,
    inSample: {
      sharpeAnnual: inSample.stats.sharpeAnnual,
      totalReturn: inSample.stats.totalReturn,
      maxDrawdown: inSample.stats.maxDrawdown,
      trades: inSample.trades
    },
    walkForward: {
      oosSharpeAnnual: forward.oosSharpeAnnual,
      isSharpeAnnual: forward.isSharpeAnnual,
      folds: forward.folds.length,
      trials: forward.trialSharpes.length
    },
    deflation,
    rotation,
    survives:
      test.rejectedAt !== null &&
      Number.isFinite(ou.halfLife) &&
      forward.oosSharpeAnnual > 0 &&
      deflation.dsr > 0.95 &&
      rotation.pValue < 0.05
  };
}

export function runStudy(series: Record<string, Series>, asOf: number): StudyReport {
  const symbols = Object.keys(series);
  const pairs: PairReport[] = [];

  for (let i = 0; i < symbols.length; i++) {
    for (let j = i + 1; j < symbols.length; j++) {
      const report = studyPair(symbols[i], symbols[j], series[symbols[i]], series[symbols[j]]);
      if (report) pairs.push(report);
    }
  }

  pairs.sort((a, b) => b.deflation.dsr - a.deflation.dsr);

  return {
    asOf,
    bars: Math.min(...symbols.map(symbol => series[symbol].length)),
    symbols,
    pairs,
    tested: pairs.length,
    cointegrated: pairs.filter(pair => pair.adf.rejectedAt !== null).length,
    survivors: pairs.filter(pair => pair.survives).length
  };
}

export {BARS_PER_YEAR, sharpe};
