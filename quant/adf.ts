/**
 * The augmented Dickey–Fuller test, and the Ornstein–Uhlenbeck fit that follows it.
 *
 * A pairs trade is a bet that a spread comes back. That is a testable claim, and the test
 * is the one place where most pairs research quietly cheats: a spread constructed by
 * regressing one price on another *and then* tested for stationarity has already used the
 * data twice, so the ordinary Dickey–Fuller critical values are too generous and the
 * cointegration is over-detected. The Engle–Granger critical values below are the ones
 * for a *residual* series with an estimated cointegrating vector, which is what this
 * spread actually is.
 */

import {regress} from "./stats";

export type AdfResult = {
  statistic: number;
  lags: number;
  n: number;
  /** Critical values for this sample size, at 1%, 5% and 10%. */
  criticalValues: {one: number; five: number; ten: number};
  /** The tightest level at which the unit root is rejected, or null. */
  rejectedAt: 0.01 | 0.05 | 0.1 | null;
  /** Estimated γ in Δy = α + γ·y₍ₜ₋₁₎ + …; negative and significant means reverting. */
  gamma: number;
};

/**
 * MacKinnon (1991, 2010) response surfaces: cv(T) = β∞ + β₁/T + β₂/T².
 *
 * Two sets. `unit-root` is the ordinary ADF case, for a series that was not itself
 * estimated. `cointegration` is the Engle–Granger case for the residual of a regression
 * with one estimated cointegrating coefficient, where the critical values are materially
 * more demanding — at 5%, −3.34 against −2.86. Using the wrong one is the difference
 * between a pair that cointegrates and a pair that appears to.
 */
const SURFACES = {
  "unit-root": {
    one: [-3.43035, -6.5393, -16.786],
    five: [-2.86154, -2.8903, -4.234],
    ten: [-2.56677, -1.5384, -2.809]
  },
  cointegration: {
    one: [-3.89644, -10.9519, -22.527],
    five: [-3.33613, -6.1101, -6.823],
    ten: [-3.04445, -4.2412, -2.72]
  }
} as const;

export type AdfMode = keyof typeof SURFACES;

function criticalValues(n: number, mode: AdfMode) {
  const surface = SURFACES[mode];
  const at = (row: readonly number[]) => row[0] + row[1] / n + row[2] / (n * n);
  return {one: at(surface.one), five: at(surface.five), ten: at(surface.ten)};
}

/**
 * ADF with a constant and no trend, lag order chosen by AIC.
 *
 * Too few lags leaves serial correlation in the residual and the test over-rejects; too
 * many burns degrees of freedom and it under-rejects. AIC over 0…pmax is the usual
 * compromise, with pmax at Schwert's ⌊12(T/100)^¼⌋.
 */
export function adf(series: number[], mode: AdfMode = "cointegration", maxLags?: number): AdfResult {
  const T = series.length;
  if (T < 20) throw new Error("a unit-root test on fewer than twenty observations is decoration");

  const pmax = maxLags ?? Math.floor(12 * Math.pow(T / 100, 0.25));
  let best: {aic: number; result: ReturnType<typeof runAdf>} | null = null;

  for (let p = 0; p <= Math.min(pmax, Math.floor(T / 4)); p++) {
    let candidate: ReturnType<typeof runAdf>;
    try {
      candidate = runAdf(series, p);
    } catch {
      continue;
    }
    const n = candidate.regression.n;
    const k = candidate.regression.k;
    const aic = n * Math.log(candidate.regression.rss / n) + 2 * k;
    if (!best || aic < best.aic) best = {aic, result: candidate};
  }

  if (!best) throw new Error("could not fit the test regression");

  const {statistic, gamma, regression} = best.result;
  const cv = criticalValues(regression.n, mode);

  return {
    statistic,
    lags: best.result.lags,
    n: regression.n,
    criticalValues: cv,
    rejectedAt: statistic < cv.one ? 0.01 : statistic < cv.five ? 0.05 : statistic < cv.ten ? 0.1 : null,
    gamma
  };
}

function runAdf(series: number[], lags: number) {
  // Δy_t = α + γ·y_{t−1} + Σ δ_i·Δy_{t−i} + ε_t
  const diffs = series.slice(1).map((value, i) => value - series[i]);
  const start = lags;
  const rows: number[][] = [];
  const y: number[] = [];

  for (let t = start; t < diffs.length; t++) {
    const row = [1, series[t]];
    for (let i = 1; i <= lags; i++) row.push(diffs[t - i]);
    rows.push(row);
    y.push(diffs[t]);
  }

  if (rows.length <= rows[0].length + 2) throw new Error("not enough observations for this lag order");

  const regression = regress(rows, y);
  return {
    statistic: regression.tStats[1],
    gamma: regression.coefficients[1],
    lags,
    regression
  };
}

export type OuFit = {
  /** Mean-reversion speed, per period. */
  theta: number;
  /** Long-run mean of the spread. */
  mu: number;
  /** Equilibrium standard deviation of the spread. */
  sigmaEq: number;
  /** ln2/θ, in periods. */
  halfLife: number;
  /** AR(1) coefficient; the fit is only meaningful for 0 < b < 1. */
  b: number;
  reverting: boolean;
};

/**
 * Fit an Ornstein–Uhlenbeck process by its exact discretisation.
 *
 * ds = θ(μ − s)dt + σ dW sampled at unit intervals is exactly an AR(1),
 * s_t = a + b·s_{t−1} + ε with b = e^(−θ), so θ = −ln b, μ = a/(1 − b) and the stationary
 * variance is Var(ε)/(1 − b²). No discretisation error, no estimation of a derivative —
 * which matters because the half-life is what decides whether a spread is tradeable
 * against costs, and estimating it from a difference quotient is how it ends up wrong by
 * a factor of two.
 */
export function fitOu(spread: number[]): OuFit {
  const X = spread.slice(0, -1).map(value => [1, value]);
  const y = spread.slice(1);
  const {coefficients, residuals} = regress(X, y);

  const [a, b] = coefficients;
  const reverting = b > 0 && b < 1;
  const theta = reverting ? -Math.log(b) : 0;
  const residualVariance = residuals.reduce((sum, value) => sum + value * value, 0) / Math.max(residuals.length - 2, 1);

  return {
    theta,
    mu: reverting ? a / (1 - b) : spread.reduce((s, v) => s + v, 0) / spread.length,
    sigmaEq: reverting ? Math.sqrt(residualVariance / (1 - b * b)) : Math.sqrt(residualVariance),
    halfLife: theta > 0 ? Math.LN2 / theta : Infinity,
    b,
    reverting
  };
}
