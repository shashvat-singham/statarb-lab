/**
 * A Kalman filter for the hedge ratio.
 *
 * A static β from one regression assumes the relationship between two assets is the same
 * today as it was a thousand bars ago. It usually is not, and the failure mode is
 * specific: the spread drifts, the z-score sits pinned at three, and the strategy holds a
 * losing position forever while the backtest calls it a widening opportunity.
 *
 * The state-space form treats the hedge ratio as an unobserved random walk:
 *
 *     observation:  y_t = α_t + β_t·x_t + ε_t,     ε ~ N(0, R)
 *     state:        [α_t, β_t] = [α_{t−1}, β_{t−1}] + η_t,   η ~ N(0, Q)
 *
 * The filter is **causal by construction** — β_t is formed from information up to t−1 and
 * the observation at t — so a strategy built on it cannot look ahead even by accident.
 * That is the real reason to prefer it here over a rolling regression, which is equally
 * causal but has an abrupt window edge, and far preferable to a full-sample regression,
 * which is neither.
 *
 * Q is parameterised as δ/(1−δ)·I in Chan's convention: δ is a single knob for how fast
 * the ratio is allowed to move, from δ → 0 (a constant β) to δ → 1 (β chases every tick).
 */

export type KalmanResult = {
  /** Filtered hedge ratio at each observation. */
  beta: number[];
  /** Filtered intercept at each observation. */
  alpha: number[];
  /** One-step-ahead prediction error — the tradeable spread. */
  residual: number[];
  /** Predicted variance of that error, for standardising it honestly. */
  residualVariance: number[];
  /** Standardised residual: the z-score the strategy actually trades. */
  z: number[];
};

export function kalmanHedge(
  x: number[],
  y: number[],
  {
    delta = 1e-4,
    observationVariance = 1e-6,
    initialVariance = 1,
    adaptDecay = 0.99,
    burnIn = 50
  }: {
    delta?: number;
    observationVariance?: number;
    initialVariance?: number;
    /** EWMA decay for the observation variance; 1 freezes it at its initial value. */
    adaptDecay?: number;
    /** Innovations before this index are excluded from the noise estimate. */
    burnIn?: number;
  } = {}
): KalmanResult {
  const n = Math.min(x.length, y.length);

  // State noise is set *relative to* observation noise: Q = δ/(1−δ)·R.
  //
  // Chan's Q = δ/(1−δ)·I assumes data on a particular scale, and log prices are not on
  // it — an absolute Q that happens to exceed the observation variance makes the filter
  // chase every innovation, which is the opposite of what a hedge ratio should do. Tying
  // Q to R makes δ scale-free: it is the fraction of the observation noise the hedge
  // ratio is allowed to absorb per bar, and it means the same thing on any pair.
  const qScale = delta / (1 - delta);

  // R is estimated online from past innovations rather than fixed.
  //
  // A fixed observation variance has to be guessed, and the guess sets the scale of every
  // z-score the strategy trades: too large and nothing ever looks extreme enough to enter,
  // too small and everything does. Updating it from an EWMA of *past* squared innovations
  // makes the z-score a genuine standardised surprise, adapts to regimes where the pair
  // decouples, and — because the update happens strictly after the innovation is used —
  // keeps the filter causal.
  //
  // The first innovations are excluded from that estimate, and the reason is worth
  // stating: the filter starts at β = 1, so on a pair like ETH against BTC its opening
  // error is the whole log-price gap — around 3, against a steady-state innovation nearer
  // 0.003. One such observation in an exponentially weighted mean poisons R by six orders
  // of magnitude and takes a thousand bars to decay out, and the visible symptom is a
  // z-score that never reaches 2 and a strategy that never trades. Burning the transient
  // costs fifty bars and removes the failure entirely.
  let R = observationVariance;
  const burnInSquares: number[] = [];

  // State [α, β] and its covariance P.
  let state = [0, 1];
  let P = [
    [initialVariance, 0],
    [0, initialVariance]
  ];

  const alpha: number[] = [];
  const beta: number[] = [];
  const residual: number[] = [];
  const residualVariance: number[] = [];
  const z: number[] = [];

  for (let t = 0; t < n; t++) {
    // Predict: the state random-walks, so only the covariance moves.
    const q = qScale * R;
    P = [
      [P[0][0] + q, P[0][1]],
      [P[1][0], P[1][1] + q]
    ];

    const H = [1, x[t]];

    // Innovation, formed from the *prior* state — this is the no-lookahead step.
    const prediction = state[0] * H[0] + state[1] * H[1];
    const error = y[t] - prediction;

    const PH = [P[0][0] * H[0] + P[0][1] * H[1], P[1][0] * H[0] + P[1][1] * H[1]];
    const innovationVariance = H[0] * PH[0] + H[1] * PH[1] + R;

    const gain = [PH[0] / innovationVariance, PH[1] / innovationVariance];

    state = [state[0] + gain[0] * error, state[1] + gain[1] * error];
    P = [
      [P[0][0] - gain[0] * PH[0], P[0][1] - gain[0] * PH[1]],
      [P[1][0] - gain[1] * PH[0], P[1][1] - gain[1] * PH[1]]
    ];

    // Only now, after the innovation has been used, does R learn from it.
    if (t >= burnIn) {
      R = adaptDecay * R + (1 - adaptDecay) * error * error;
    } else if (t >= burnIn / 2) {
      burnInSquares.push(error * error);
      if (t === burnIn - 1 && burnInSquares.length > 0) {
        R = burnInSquares.reduce((sum, value) => sum + value, 0) / burnInSquares.length;
      }
    }

    alpha.push(state[0]);
    beta.push(state[1]);
    residual.push(error);
    residualVariance.push(innovationVariance);
    z.push(innovationVariance > 0 ? error / Math.sqrt(innovationVariance) : 0);
  }

  return {alpha, beta, residual, residualVariance, z};
}

/**
 * A rolling-window OLS hedge ratio, for comparison.
 *
 * Also causal, and much easier to explain to a risk committee. The difference shows up at
 * the window edge: a large observation leaving the back of the window moves β as much as
 * a large observation arriving at the front, which produces hedge-ratio jumps with no
 * corresponding event in the market and turnover that pays for nothing.
 */
export function rollingHedge(x: number[], y: number[], window: number): {beta: number[]; spread: number[]} {
  const n = Math.min(x.length, y.length);
  const beta: number[] = [];
  const spread: number[] = [];

  for (let t = 0; t < n; t++) {
    if (t < window) {
      beta.push(NaN);
      spread.push(NaN);
      continue;
    }
    let sx = 0;
    let sy = 0;
    let sxx = 0;
    let sxy = 0;
    for (let i = t - window; i < t; i++) {
      sx += x[i];
      sy += y[i];
      sxx += x[i] * x[i];
      sxy += x[i] * y[i];
    }
    const denominator = window * sxx - sx * sx;
    const b = denominator === 0 ? NaN : (window * sxy - sx * sy) / denominator;
    const a = (sy - b * sx) / window;
    beta.push(b);
    spread.push(y[t] - (a + b * x[t]));
  }

  return {beta, spread};
}
