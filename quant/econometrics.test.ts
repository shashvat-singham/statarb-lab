import {describe, expect, it} from "vitest";
import {adf, fitOu} from "./adf";
import {kalmanHedge, rollingHedge} from "./kalman";
import {deflatedSharpe, expectedMaxSharpe, probabilisticSharpe, rotationTest} from "./deflated";
import {kurtosis, normCdf, normInv, regress, sharpe, skewness, stdev} from "./stats";

const rng = (seed: number) => {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

const normals = (seed: number, n: number) => {
  const rand = rng(seed);
  return Array.from({length: n}, () => {
    const u = Math.max(rand(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  });
};

/** An AR(1) with coefficient b — stationary for |b| < 1, a random walk at b = 1. */
function ar1(seed: number, n: number, b: number, sigma = 1): number[] {
  const shocks = normals(seed, n);
  const series = [0];
  for (let i = 1; i < n; i++) series.push(b * series[i - 1] + sigma * shocks[i]);
  return series;
}

describe("distributions and regression", () => {
  it("inverts its own normal CDF to machine precision", () => {
    for (const p of [0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999]) {
      expect(normCdf(normInv(p))).toBeCloseTo(p, 12);
    }
  });

  it("recovers known regression coefficients and standard errors", () => {
    const noise = normals(3, 500);
    const X = noise.map((_, i) => [1, i / 100, Math.sin(i / 10)]);
    const y = X.map((row, i) => 2 + 3 * row[1] - 1.5 * row[2] + 0.01 * noise[i]);
    const fit = regress(X, y);

    // A trend column and a constant are close to collinear over a short sample, so the
    // intercept carries the most estimation error of the three; two decimals is what the
    // noise level actually supports and claiming more would be theatre.
    expect(fit.coefficients[0]).toBeCloseTo(2, 2);
    expect(fit.coefficients[1]).toBeCloseTo(3, 2);
    expect(fit.coefficients[2]).toBeCloseTo(-1.5, 2);
    expect(fit.r2).toBeGreaterThan(0.999);
    expect(fit.standardErrors.every(se => se > 0)).toBe(true);
  });
});

describe("the unit-root test", () => {
  it("rejects for a plainly stationary series", () => {
    const result = adf(ar1(11, 600, 0.85), "unit-root");
    expect(result.statistic).toBeLessThan(result.criticalValues.one);
    expect(result.rejectedAt).toBe(0.01);
    expect(result.gamma).toBeLessThan(0);
  });

  it("does not reject for a random walk", () => {
    const result = adf(ar1(12, 600, 1), "unit-root");
    expect(result.rejectedAt).toBeNull();
  });

  it("keeps its size — it rejects a true null about as often as it promises", () => {
    // Two hundred independent random walks. A test whose actual size runs well above its
    // nominal one is exactly how "cointegrated" pairs get discovered in noise, so the
    // size is measured rather than trusted. Binomial standard error on 200 draws at a
    // nominal 5% is about 1.5 points, so the bar is set at twice the nominal rate.
    const draws = 200;
    let atFive = 0;
    let atTen = 0;
    for (let seed = 0; seed < draws; seed++) {
      const level = adf(ar1(1000 + seed, 400, 1), "unit-root").rejectedAt;
      if (level !== null && level <= 0.05) atFive++;
      if (level !== null) atTen++;
    }
    expect(atFive / draws).toBeLessThan(0.1);
    expect(atTen / draws).toBeLessThan(0.2);
  });

  it("has power against a mean-reverting series", () => {
    let rejections = 0;
    for (let seed = 0; seed < 100; seed++) {
      const level = adf(ar1(5000 + seed, 400, 0.9), "unit-root").rejectedAt;
      if (level !== null && level <= 0.05) rejections++;
    }
    expect(rejections / 100).toBeGreaterThan(0.5);
  });

  it("demands more of a spread whose hedge ratio was estimated", () => {
    // Engle–Granger critical values are strictly more negative than ordinary ADF ones —
    // using the wrong table is the single most common way pairs research over-detects.
    const series = ar1(21, 500, 0.95);
    const plain = adf(series, "unit-root");
    const residual = adf(series, "cointegration");
    expect(residual.criticalValues.five).toBeLessThan(plain.criticalValues.five);
    expect(residual.criticalValues.one).toBeLessThan(plain.criticalValues.one);
  });
});

describe("the Ornstein–Uhlenbeck fit", () => {
  it("recovers the half-life of a process it did not generate", () => {
    const b = 0.95; // θ = −ln b ⇒ half-life = ln2/θ ≈ 13.5 bars
    const fit = fitOu(ar1(31, 4000, b));

    expect(fit.b).toBeCloseTo(b, 2);
    expect(fit.theta).toBeCloseTo(-Math.log(b), 2);
    expect(fit.halfLife).toBeCloseTo(Math.LN2 / -Math.log(b), 0);
    expect(fit.reverting).toBe(true);
  });

  it("recovers the equilibrium spread of the process", () => {
    const b = 0.9;
    const sigma = 2;
    const fit = fitOu(ar1(32, 6000, b, sigma));
    // Stationary sd of an AR(1) is σ/√(1−b²).
    expect(fit.sigmaEq).toBeCloseTo(sigma / Math.sqrt(1 - b * b), 0);
  });

  it("reports an infinite half-life rather than a fake one for a random walk", () => {
    const fit = fitOu(ar1(33, 2000, 1));
    expect(fit.halfLife).toBeGreaterThan(100);
  });
});

describe("the Kalman hedge ratio", () => {
  it("tracks a hedge ratio that moves", () => {
    // β drifts from 1.0 to 2.0 across the sample; a full-sample regression would report
    // 1.5 everywhere and be wrong at both ends.
    const n = 3000;
    const noise = normals(41, n);
    const x: number[] = [];
    const y: number[] = [];
    let level = 0;
    for (let i = 0; i < n; i++) {
      level += 0.01 * noise[i];
      const beta = 1 + i / n;
      x.push(level);
      y.push(beta * level + 0.001 * noise[(i * 7) % n]);
    }

    const {beta} = kalmanHedge(x, y, {delta: 1e-3, observationVariance: 1e-6});
    expect(beta[Math.floor(n * 0.15)]).toBeLessThan(beta[Math.floor(n * 0.85)]);
    expect(beta[n - 1]).toBeGreaterThan(1.3);
  });

  it("is causal: the past does not change when the future does", () => {
    // The strongest lookahead test there is. Run the filter, then change the tail of the
    // data and run again — every value before the change must be bit-identical.
    const n = 800;
    const noise = normals(42, n);
    const x = noise.map((_, i) => i * 0.001 + noise[i] * 0.01);
    const y = x.map((value, i) => 1.4 * value + 0.002 * noise[(i * 3) % n]);

    const original = kalmanHedge(x, y);
    const tampered = kalmanHedge(x, y.map((value, i) => (i > 600 ? value + 5 : value)));

    for (let i = 0; i <= 600; i++) {
      expect(tampered.beta[i]).toBe(original.beta[i]);
      expect(tampered.z[i]).toBe(original.z[i]);
    }
    expect(tampered.beta[700]).not.toBe(original.beta[700]);
  });

  it("moves less abruptly than a rolling window", () => {
    const n = 1200;
    const noise = normals(43, n);
    const x = noise.map((_, i) => i * 0.002 + noise[i] * 0.02);
    const y = x.map((value, i) => 1.2 * value + 0.01 * noise[(i * 5) % n]);

    const kalman = kalmanHedge(x, y, {delta: 1e-4});
    const rolling = rollingHedge(x, y, 120);

    const jumpiness = (series: number[]) => {
      const clean = series.filter(Number.isFinite).slice(200);
      return stdev(clean.slice(1).map((value, i) => value - clean[i]));
    };
    expect(jumpiness(kalman.beta)).toBeLessThan(jumpiness(rolling.beta));
  });
});

describe("deflating a Sharpe ratio", () => {
  it("grows the luck benchmark like the square root of the log of the trial count", () => {
    const spread = 0.5;
    const ten = expectedMaxSharpe(spread, 10);
    const hundred = expectedMaxSharpe(spread, 100);
    const thousand = expectedMaxSharpe(spread, 1000);

    expect(ten).toBeGreaterThan(0);
    expect(hundred).toBeGreaterThan(ten);
    expect(thousand).toBeGreaterThan(hundred);
    // √(2 ln N) growth: a hundredfold more searching costs about twice the benchmark.
    expect(thousand / ten).toBeLessThan(2.5);
  });

  it("penalises negative skew and fat tails, as it should", () => {
    const n = 1000;
    const symmetric = probabilisticSharpe(0.1, n, 0, 3);
    const skewed = probabilisticSharpe(0.1, n, -1.5, 3);
    const fatTailed = probabilisticSharpe(0.1, n, 0, 12);

    expect(skewed).toBeLessThan(symmetric);
    expect(fatTailed).toBeLessThan(symmetric);
  });

  it("deflates a lucky winner out of significance", () => {
    // Two hundred strategies of pure noise; the best one always looks respectable.
    const trials = Array.from({length: 200}, (_, seed) => sharpe(normals(seed + 1, 500)));
    const bestSeed = trials.indexOf(Math.max(...trials));
    const winner = normals(bestSeed + 1, 500);

    const deflation = deflatedSharpe(winner, trials);
    expect(deflation.observedSharpe).toBeGreaterThan(0);
    expect(deflation.psr).toBeGreaterThan(0.5); // undeflated, it looks fine
    expect(deflation.dsr).toBeLessThan(0.95); // deflated, it does not
  });

  it("leaves a genuinely strong result standing", () => {
    const real = normals(77, 2000).map(value => value * 0.01 + 0.004); // Sharpe ≈ 0.4 per bar
    const trials = Array.from({length: 50}, (_, seed) => sharpe(normals(seed + 500, 2000)));
    const deflation = deflatedSharpe(real, trials);
    expect(deflation.dsr).toBeGreaterThan(0.99);
  });
});

describe("the rotation test", () => {
  it("finds no timing skill where there is none", () => {
    const returns = normals(91, 1500).map(value => value * 0.01);
    const positions = normals(92, 1500).map(value => Math.sign(value));
    const result = rotationTest(positions, returns, 300);
    expect(result.pValue).toBeGreaterThan(0.05);
  });

  it("finds it where there is", () => {
    const returns = normals(93, 1500).map(value => value * 0.01);
    const positions = returns.map(value => Math.sign(value)); // perfect foresight
    const result = rotationTest(positions, returns, 300);
    expect(result.pValue).toBeLessThan(0.01);
    expect(result.observed).toBeGreaterThan(result.nullMean + 3 * result.nullStdev);
  });
});

describe("moment estimators", () => {
  it("measures skew and kurtosis on a distribution with known ones", () => {
    const gaussian = normals(101, 20000);
    expect(skewness(gaussian)).toBeCloseTo(0, 1);
    expect(kurtosis(gaussian)).toBeCloseTo(3, 0);
  });
});
