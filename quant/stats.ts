/**
 * The statistics the rest of the library stands on, written out rather than imported,
 * because every one of them has a convention that matters somewhere downstream: whether
 * a variance divides by n or n−1, whether kurtosis is excess or raw, whether a Sharpe is
 * annualised by the square root of the sampling frequency or of the number of trades.
 * Those conventions are the difference between a deflated Sharpe ratio that means
 * something and one that is off by a factor nobody can find later.
 */

export const mean = (x: number[]): number => x.reduce((sum, value) => sum + value, 0) / (x.length || 1);

/** Sample variance, n−1 in the denominator. */
export function variance(x: number[]): number {
  if (x.length < 2) return 0;
  const m = mean(x);
  return x.reduce((sum, value) => sum + (value - m) ** 2, 0) / (x.length - 1);
}

export const stdev = (x: number[]): number => Math.sqrt(variance(x));

/** Sample skewness, the moment estimator (no small-sample correction). */
export function skewness(x: number[]): number {
  const n = x.length;
  if (n < 3) return 0;
  const m = mean(x);
  const s = Math.sqrt(x.reduce((sum, v) => sum + (v - m) ** 2, 0) / n);
  if (s === 0) return 0;
  return x.reduce((sum, v) => sum + ((v - m) / s) ** 3, 0) / n;
}

/** Raw (not excess) kurtosis — 3 for a Gaussian, which is what the DSR formula expects. */
export function kurtosis(x: number[]): number {
  const n = x.length;
  if (n < 4) return 3;
  const m = mean(x);
  const s = Math.sqrt(x.reduce((sum, v) => sum + (v - m) ** 2, 0) / n);
  if (s === 0) return 3;
  return x.reduce((sum, v) => sum + ((v - m) / s) ** 4, 0) / n;
}

/** Sharpe ratio per period; multiply by √(periods per year) to annualise. */
export function sharpe(returns: number[]): number {
  const s = stdev(returns);
  return s === 0 ? 0 : mean(returns) / s;
}

export function maxDrawdown(returns: number[]): {depth: number; length: number} {
  let equity = 0;
  let peak = 0;
  let depth = 0;
  let peakIndex = 0;
  let length = 0;

  returns.forEach((r, i) => {
    equity += r;
    if (equity > peak) {
      peak = equity;
      peakIndex = i;
    }
    const drop = peak - equity;
    if (drop > depth) {
      depth = drop;
      length = i - peakIndex;
    }
  });

  return {depth, length};
}

/* -------------------------------------------------------------- distributions */

/** Standard normal CDF via Hart's rational approximation — accurate into the tails. */
export function normCdf(x: number): number {
  const z = Math.abs(x);
  if (z > 37) return x > 0 ? 1 : 0;
  const e = Math.exp((-z * z) / 2);
  let p: number;

  if (z < 7.07106781186547) {
    let n = 3.52624965998911e-2 * z + 0.700383064443688;
    n = n * z + 6.37396220353165;
    n = n * z + 33.912866078383;
    n = n * z + 112.079291497871;
    n = n * z + 221.213596169931;
    n = n * z + 220.206867912376;
    let d = 8.83883476483184e-2 * z + 1.75566716318264;
    d = d * z + 16.064177579207;
    d = d * z + 86.7807322029461;
    d = d * z + 296.564248779674;
    d = d * z + 637.333633378831;
    d = d * z + 793.826512519948;
    d = d * z + 440.413735824752;
    p = (e * n) / d;
  } else {
    let f = z + 0.65;
    f = z + 4 / f;
    f = z + 3 / f;
    f = z + 2 / f;
    f = z + 1 / f;
    p = e / (f * Math.sqrt(2 * Math.PI));
  }
  return x > 0 ? 1 - p : p;
}

/** Inverse normal CDF, Acklam's algorithm with one Halley refinement. */
export function normInv(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;

  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];

  const low = 0.02425;
  let x: number;

  if (p < low) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - low) {
    const q = p - 0.5;
    const r = q * q;
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }

  // One Halley step takes Acklam's 1.15e-9 relative error down to machine precision.
  const e = normCdf(x) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
  return x - u / (1 + (x * u) / 2);
}

/* ---------------------------------------------------------------- regression */

export type Regression = {
  coefficients: number[];
  standardErrors: number[];
  tStats: number[];
  residuals: number[];
  r2: number;
  /** Residual sum of squares, kept because the ADF lag selection needs it. */
  rss: number;
  n: number;
  k: number;
};

/**
 * Ordinary least squares by normal equations with Gaussian elimination.
 *
 * Normal equations square the condition number, which is the standard objection and the
 * standard answer is QR. It is not a concern at this size — the design matrices here are
 * a handful of columns of lagged differences — and the alternative would be a hundred
 * lines defending an accuracy nothing downstream can use.
 */
export function regress(X: number[][], y: number[]): Regression {
  const n = y.length;
  const k = X[0].length;

  const XtX = Array.from({length: k}, () => new Array(k).fill(0));
  const Xty = new Array(k).fill(0);

  for (let i = 0; i < n; i++) {
    for (let a = 0; a < k; a++) {
      Xty[a] += X[i][a] * y[i];
      for (let b = 0; b < k; b++) XtX[a][b] += X[i][a] * X[i][b];
    }
  }

  const inverse = invert(XtX);
  if (!inverse) throw new Error("singular design matrix");

  const coefficients = inverse.map(row => row.reduce((sum, value, j) => sum + value * Xty[j], 0));
  const fitted = X.map(row => row.reduce((sum, value, j) => sum + value * coefficients[j], 0));
  const residuals = y.map((value, i) => value - fitted[i]);

  const rss = residuals.reduce((sum, value) => sum + value * value, 0);
  const sigma2 = rss / Math.max(n - k, 1);
  const standardErrors = inverse.map((row, i) => Math.sqrt(Math.max(sigma2 * row[i], 0)));

  const yMean = mean(y);
  const tss = y.reduce((sum, value) => sum + (value - yMean) ** 2, 0);

  return {
    coefficients,
    standardErrors,
    tStats: coefficients.map((value, i) => (standardErrors[i] > 0 ? value / standardErrors[i] : 0)),
    residuals,
    r2: tss > 0 ? 1 - rss / tss : NaN,
    rss,
    n,
    k
  };
}

/** Gauss–Jordan inversion with partial pivoting. */
function invert(A: number[][]): number[][] | null {
  const n = A.length;
  const M = A.map((row, i) => [...row, ...Array.from({length: n}, (_, j) => (i === j ? 1 : 0))]);

  for (let column = 0; column < n; column++) {
    let pivot = column;
    for (let row = column + 1; row < n; row++) {
      if (Math.abs(M[row][column]) > Math.abs(M[pivot][column])) pivot = row;
    }
    if (Math.abs(M[pivot][column]) < 1e-13) return null;
    [M[column], M[pivot]] = [M[pivot], M[column]];

    const divisor = M[column][column];
    for (let j = 0; j < 2 * n; j++) M[column][j] /= divisor;

    for (let row = 0; row < n; row++) {
      if (row === column) continue;
      const factor = M[row][column];
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j++) M[row][j] -= factor * M[column][j];
    }
  }

  return M.map(row => row.slice(n));
}
