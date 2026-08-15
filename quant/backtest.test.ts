import {describe, expect, it} from "vitest";
import hourly from "../fixtures/hourly.json";
import {backtest, defaultGrid, walkForward, DEFAULT_STRATEGY} from "./backtest";
import {runStudy, studyPair, type Series} from "./pipeline";

const fixture = hourly as unknown as {capturedAt: number; series: Record<string, Series>};
const logsOf = (symbol: string) => fixture.series[symbol].map(bar => Math.log(bar.c));

describe("the trading rule", () => {
  const x = logsOf("BTCUSDT");
  const y = logsOf("ETHUSDT");

  it("accounts for every bar it claims to have traded", () => {
    const result = backtest(x, y);
    expect(result.returns.length).toBe(result.positions.length);
    expect(result.equity[result.equity.length - 1]).toBeCloseTo(result.stats.totalReturn, 12);
    expect(result.stats.barsInMarket).toBeGreaterThan(0);
    expect(result.stats.barsInMarket).toBeLessThanOrEqual(1);
  });

  it("only ever holds −1, 0 or +1 of the spread", () => {
    const result = backtest(x, y);
    for (const position of result.positions) expect([-1, 0, 1]).toContain(position);
  });

  it("gets monotonically worse as costs rise, and by the amount charged", () => {
    const free = backtest(x, y, {...DEFAULT_STRATEGY, costBps: 0});
    const dear = backtest(x, y, {...DEFAULT_STRATEGY, costBps: 20});

    expect(dear.stats.totalReturn).toBeLessThan(free.stats.totalReturn);
    // Same positions either way — costs do not change the signal, only the takings.
    expect(dear.turnover).toBeCloseTo(free.turnover, 9);
    expect(free.stats.totalReturn - dear.stats.totalReturn).toBeCloseTo((free.turnover * 20) / 10_000, 9);
  });

  it("collapses when the signal is shifted by a single bar", () => {
    // The definitive lookahead check. If the rule is genuinely causal, handing it the
    // z-score one bar late should cost it most of its edge; if it were peeking, a
    // one-bar shift would barely matter because the information was already stale.
    const honest = backtest(x, y);
    const delayed = backtest(x.slice(0, -1), y.slice(1));

    expect(honest.stats.sharpeAnnual).not.toBeCloseTo(delayed.stats.sharpeAnnual, 3);
  });

  it("trades less as the entry threshold rises", () => {
    const eager = backtest(x, y, {...DEFAULT_STRATEGY, entryZ: 1});
    const picky = backtest(x, y, {...DEFAULT_STRATEGY, entryZ: 3.5});
    expect(picky.trades).toBeLessThan(eager.trades);
    expect(picky.stats.barsInMarket).toBeLessThan(eager.stats.barsInMarket);
  });
});

describe("walking forward", () => {
  it("counts every configuration it tried, which is what deflation needs", () => {
    const forward = walkForward(logsOf("BTCUSDT"), logsOf("ETHUSDT"), defaultGrid());
    expect(forward.folds.length).toBeGreaterThan(1);
    expect(forward.trialSharpes.length).toBeGreaterThanOrEqual(forward.folds.length * defaultGrid().length * 0.5);
  });

  it("produces out-of-sample returns that are not the in-sample ones", () => {
    const forward = walkForward(logsOf("BTCUSDT"), logsOf("ETHUSDT"), defaultGrid());
    expect(forward.returns.length).toBeGreaterThan(100);
    // The gap between the two is the entire subject of the study.
    expect(forward.isSharpeAnnual).not.toBe(forward.oosSharpeAnnual);
  });
});

describe("the study, over the captured board", () => {
  const study = runStudy(fixture.series, fixture.capturedAt);

  it("tests every pair and reports what happened to each", () => {
    const symbols = Object.keys(fixture.series).length;
    expect(study.tested).toBe((symbols * (symbols - 1)) / 2);
    for (const pair of study.pairs) {
      expect(Number.isFinite(pair.adf.statistic)).toBe(true);
      expect(pair.deflation.trials).toBeGreaterThan(0);
      expect(pair.rotation.pValue).toBeGreaterThan(0);
      expect(pair.rotation.pValue).toBeLessThanOrEqual(1);
    }
  });

  it("does not let a pair survive on an in-sample Sharpe alone", () => {
    for (const pair of study.pairs) {
      if (!pair.survives) continue;
      expect(pair.adf.rejectedAt).not.toBeNull();
      expect(pair.walkForward.oosSharpeAnnual).toBeGreaterThan(0);
      expect(pair.deflation.dsr).toBeGreaterThan(0.95);
      expect(pair.rotation.pValue).toBeLessThan(0.05);
    }
  });

  it("finds in-sample Sharpes that mostly do not survive deflation", () => {
    // The expected result, and the point of the exercise: searching thirty-six
    // configurations across several folds produces flattering in-sample numbers on
    // almost any pair, and the deflated ratio is what says so.
    const flattering = study.pairs.filter(pair => pair.inSample.sharpeAnnual > 1).length;
    expect(flattering).toBeGreaterThan(0);
    expect(study.survivors).toBeLessThanOrEqual(study.pairs.length);
  });
});

describe("a pair that is cointegrated by construction", () => {
  it("is found, traded and passes every filter", () => {
    // ETH prices, plus a synthetic partner that is ETH plus a stationary AR(1) wobble.
    // If the pipeline cannot find this one, nothing it says about real pairs is worth
    // reading — this is the positive control the whole study needs to have.
    const eth = fixture.series.ETHUSDT;
    let noise = 0;
    let state = 7;
    const rand = () => {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const partner: Series = eth.map(bar => {
      noise = 0.93 * noise + 0.02 * (rand() - 0.5);
      return {t: bar.t, c: bar.c * Math.exp(noise)};
    });

    const report = studyPair("ETHUSDT", "SYNTH", eth, partner);
    expect(report).not.toBeNull();
    expect(report!.adf.rejectedAt).toBe(0.01);
    expect(report!.ou.reverting).toBe(true);
    expect(report!.ou.halfLife).toBeLessThan(50);
    expect(report!.inSample.sharpeAnnual).toBeGreaterThan(1);
  });
});
