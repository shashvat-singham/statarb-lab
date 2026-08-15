import hourly from "../fixtures/hourly.json";
import PairExplorer from "../components/PairExplorer";
import {runStudy, type Series} from "../quant/pipeline";

const REPO = "https://github.com/shashvat-singham/statarb-lab";

export default function Page() {
  const fixture = hourly as unknown as {capturedAt: number; interval: string; series: Record<string, Series>};
  const report = runStudy(fixture.series, fixture.capturedAt);

  const best = report.pairs[0];
  const captured = new Date(fixture.capturedAt).toISOString().slice(0, 16).replace("T", " ");

  return (
    <main className="wrap">
      <header className="masthead">
        <div className="eyebrow">cointegration · Kalman hedging · deflated Sharpe</div>
        <h1>Most of what a pairs backtest finds is the search.</h1>
        <p className="lede">
          Twenty-eight pairs from eight liquid crypto assets, {report.bars} hourly bars. Each one tested
          for cointegration on Engle–Granger critical values — the ones that account for the hedge ratio
          having been estimated from the same data — then traded with a Kalman filter that is causal by
          construction, walked forward, and finally deflated by the number of configurations the search
          actually consumed.
        </p>
        <p className="lede">
          The best out-of-sample Sharpe on this board is {best ? best.walkForward.oosSharpeAnnual.toFixed(1) : "—"}{" "}
          annualised. After deflation, <strong>{report.survivors}</strong> of {report.tested} pairs survive.
          That is the result, and it is the one worth publishing: a study that reports its winners without
          reporting how many things it looked at is not evidence of anything.
        </p>
        <div className="masthead-links">
          <a href={REPO}>source ↗</a>
          <a href={`${REPO}/blob/main/quant/adf.ts`}>adf.ts ↗</a>
          <a href={`${REPO}/blob/main/quant/kalman.ts`}>kalman.ts ↗</a>
          <a href={`${REPO}/blob/main/quant/deflated.ts`}>deflated.ts ↗</a>
        </div>
      </header>

      <section>
        <div className="stats" style={{border: "1px solid var(--line)", borderRadius: 14, overflow: "hidden"}}>
          <div className="stat">
            <div className="stat-label">Pairs tested</div>
            <div className="stat-value">{report.tested}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Cointegrated</div>
            <div className="stat-value">{report.cointegrated}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Survive deflation</div>
            <div className="stat-value accent">{report.survivors}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Configurations searched</div>
            <div className="stat-value">{best ? best.deflation.trials : 0}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Bars</div>
            <div className="stat-value">{report.bars}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Captured</div>
            <div className="stat-value" style={{fontSize: 13}}>{captured}Z</div>
          </div>
        </div>
      </section>

      <section>
        <h2>The board</h2>
        <p className="section-note">
          Click a pair to trade it. Sorted by deflated Sharpe, which is not the same order as
          out-of-sample Sharpe — that difference is the whole point of the column.
        </p>
        <PairExplorer report={report} series={fixture.series} />
      </section>

      <section>
        <h2>Four filters, in this order</h2>
        <div className="panel">
          <div className="panel-body">
            <table>
              <tbody>
                {[
                  [
                    "1 · Cointegration",
                    "Engle–Granger: regress one log price on the other, then test the residual for a unit root with a lag order chosen by AIC. The critical values are the residual ones — at 5%, −3.34 rather than −2.86 — because the cointegrating vector was estimated from the same sample. Using the ordinary table is the most common way pairs research finds relationships in noise, and the suite measures the test's actual size against two hundred random walks to prove this one does not."
                  ],
                  [
                    "2 · A hedge ratio that is allowed to move",
                    "β is the state of a Kalman filter, not a constant from one regression. It is formed from information strictly before the observation it prices, so the strategy cannot look ahead even by accident — there is a test that changes the future and requires every past value to come back bit-identical."
                  ],
                  [
                    "3 · Walk forward",
                    "Parameters chosen on a training window, traded on the window after it, rolled. This does not make a strategy honest — the grid was still chosen by someone who had seen the data — but it separates parameter fitting from evaluation and, more importantly, produces a count of how many configurations were tried."
                  ],
                  [
                    "4 · Deflate by that count",
                    "The maximum of 144 draws from a zero-mean distribution is not zero. The deflated Sharpe ratio benchmarks the winner against the Sharpe the best of those trials would reach by luck alone, adjusted for the skew and fat tails that mean-reversion returns always have. Then a rotation test moves the positions in time against the returns they were meant to predict, keeping both distributions and all autocorrelation intact and destroying only the alignment."
                  ]
                ].map(([title, body]) => (
                  <tr key={title}>
                    <td style={{width: 260, textAlign: "left", verticalAlign: "top", color: "var(--accent)"}}>{title}</td>
                    <td style={{textAlign: "left", color: "var(--muted)", paddingLeft: 18, lineHeight: 1.6}}>{body}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section>
        <h2>What this does not show</h2>
        <p className="section-note">
          The honest limits, in the order they would matter to anyone thinking of trading it.
        </p>
        <div className="panel">
          <div className="panel-body">
            <table>
              <tbody>
                {[
                  ["Sample length", `${report.bars} hourly bars is about six weeks. A cointegration test on six weeks of crypto is a statement about six weeks of crypto, and the standard errors on everything above are wide enough to say so.`],
                  ["Survivorship", "Eight assets that are liquid today. The ones that were liquid two years ago and are not now would change the answer, and are not here."],
                  ["Execution", "Costs are a flat round-trip in basis points. There is no queue, no partial fill, no borrow, no funding on the short leg — and on an hourly rule that flips this often, the funding alone could be the result."],
                  ["The grid is not the search", "144 configurations are counted. The choice of eight assets, of hourly bars, of a Kalman filter over a rolling window, of this entry rule at all — none of that is in the count, and every one of them was a decision made after seeing data."],
                  ["A null result is still a result", "Nothing here says pairs trading does not work. It says that on this board, over this window, with this rule, nothing survives being counted honestly."]
                ].map(([title, body]) => (
                  <tr key={title}>
                    <td style={{width: 220, textAlign: "left", verticalAlign: "top"}}>{title}</td>
                    <td style={{textAlign: "left", color: "var(--muted)", paddingLeft: 18, lineHeight: 1.6}}>{body}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <footer>
        <span>Shashvat Singham · Engle–Granger, Kalman, Bailey &amp; López de Prado</span>
        <span>
          <a href={REPO}>github.com/shashvat-singham/statarb-lab</a>
        </span>
      </footer>
    </main>
  );
}
