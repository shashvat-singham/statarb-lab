/**
 * What a Sharpe ratio is worth once you admit how many you looked at.
 *
 * Search a hundred parameter combinations on the same data and the best one will have a
 * respectable Sharpe whether or not anything in the data is real: the maximum of a
 * hundred draws from a zero-mean distribution is not zero. That is the whole of the
 * backtest overfitting problem, and it is quantifiable rather than merely regrettable.
 *
 * Two tools here, both from Bailey and López de Prado:
 *
 *   - **Probabilistic Sharpe ratio.** The probability that the true Sharpe exceeds a
 *     benchmark, given the estimate, the sample length, and — crucially — the skew and
 *     kurtosis of the returns. A Sharpe estimated from negatively skewed, fat-tailed
 *     returns carries far more estimation error than the textbook σ/√n suggests, which is
 *     precisely the shape of returns a mean-reversion strategy produces: many small wins
 *     and the occasional spread that never comes back.
 *   - **Deflated Sharpe ratio.** The same probability, benchmarked not against zero but
 *     against the Sharpe one would *expect* the best of N trials to reach by luck alone.
 *
 * And one that is not from a paper: a rotation test. The strategy's own positions are
 * rotated in time against the returns they were meant to predict. Both series keep their
 * distribution and their autocorrelation exactly; only the alignment is destroyed. If the
 * real Sharpe does not stand out against that null, the timing was never worth anything.
 */

import {kurtosis, mean, normCdf, normInv, sharpe, skewness, stdev, variance} from "./stats";

const EULER = 0.5772156649015329;

/**
 * Probabilistic Sharpe ratio: P(true SR > benchmark).
 *
 *   PSR = Φ( (SR − SR*)·√(n−1) / √(1 − γ₃·SR + (γ₄−1)/4·SR²) )
 *
 * All Sharpes here are per-observation, not annualised — mixing the two is the standard
 * way this formula gets misapplied by a factor of √252.
 */
export function probabilisticSharpe(
  observedSharpe: number,
  n: number,
  skew: number,
  kurt: number,
  benchmark = 0
): number {
  if (n < 3) return NaN;
  const denominator = Math.sqrt(
    Math.max(1 - skew * observedSharpe + ((kurt - 1) / 4) * observedSharpe * observedSharpe, 1e-12)
  );
  return normCdf(((observedSharpe - benchmark) * Math.sqrt(n - 1)) / denominator);
}

/**
 * The Sharpe the best of N independent trials reaches by chance.
 *
 *   E[max SR] ≈ σ_trials · [ (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ]
 *
 * with γ the Euler–Mascheroni constant. It grows roughly like √(2 ln N), so the penalty
 * for searching is real but merciful: a hundred trials costs about 2.5 standard errors,
 * not a hundred.
 */
export function expectedMaxSharpe(trialSharpeStdev: number, trials: number): number {
  if (trials < 2) return 0;
  const a = normInv(1 - 1 / trials);
  const b = normInv(1 - 1 / (trials * Math.E));
  return trialSharpeStdev * ((1 - EULER) * a + EULER * b);
}

export type Deflation = {
  observedSharpe: number;
  benchmarkSharpe: number;
  psr: number;
  dsr: number;
  trials: number;
  trialStdev: number;
  n: number;
  skew: number;
  kurtosis: number;
};

/**
 * Deflate an observed Sharpe by the search that produced it.
 *
 * `trialSharpes` must be *every* configuration evaluated, not the survivors. Passing only
 * the good ones understates the spread of the trial distribution and deflates by less
 * than the search deserves.
 */
export function deflatedSharpe(returns: number[], trialSharpes: number[]): Deflation {
  const n = returns.length;
  const sr = sharpe(returns);
  const skew = skewness(returns);
  const kurt = kurtosis(returns);

  const trialStdev = trialSharpes.length > 1 ? stdev(trialSharpes) : 0;
  const benchmark = expectedMaxSharpe(trialStdev, trialSharpes.length);

  return {
    observedSharpe: sr,
    benchmarkSharpe: benchmark,
    psr: probabilisticSharpe(sr, n, skew, kurt, 0),
    dsr: probabilisticSharpe(sr, n, skew, kurt, benchmark),
    trials: trialSharpes.length,
    trialStdev,
    n,
    skew,
    kurtosis: kurt
  };
}

export type RotationTest = {
  observed: number;
  pValue: number;
  nullMean: number;
  nullStdev: number;
  rotations: number;
};

/**
 * Rotate the positions against the returns and see how special the alignment was.
 *
 * A block bootstrap resamples returns and destroys their serial dependence; a rotation
 * keeps every series exactly as it is and moves only the phase between them. For a
 * timing strategy that is the sharper null: it asks whether *this* alignment of signal
 * and outcome beats an arbitrary one, holding everything else — volatility clustering,
 * autocorrelation, the shape of the position series — fixed.
 */
export function rotationTest(positions: number[], spreadReturns: number[], rotations = 500, seed = 1): RotationTest {
  const n = Math.min(positions.length, spreadReturns.length);
  const observed = sharpe(positions.slice(0, n).map((p, i) => p * spreadReturns[i]));

  let state = seed >>> 0;
  const rand = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const nulls: number[] = [];
  for (let r = 0; r < rotations; r++) {
    const offset = 1 + Math.floor(rand() * (n - 2));
    const rotated = positions.slice(offset, n).concat(positions.slice(0, offset));
    nulls.push(sharpe(rotated.map((p, i) => p * spreadReturns[i])));
  }

  const beaten = nulls.filter(value => value >= observed).length;
  return {
    observed,
    // Add-one smoothing: with 500 rotations the smallest reportable p-value is 1/501,
    // and quoting zero would be a claim the sample cannot support.
    pValue: (beaten + 1) / (rotations + 1),
    nullMean: mean(nulls),
    nullStdev: Math.sqrt(variance(nulls)),
    rotations
  };
}
