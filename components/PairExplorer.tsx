"use client";

import {useMemo, useState} from "react";
import {backtest, DEFAULT_STRATEGY, type StrategyConfig} from "../quant/backtest";
import type {PairReport, StudyReport} from "../quant/pipeline";

const W = 720;
const M = {top: 16, right: 20, bottom: 26, left: 60};

type Bars = Record<string, {t: number; c: number}[]>;

const fmt = (value: number, digits = 2) => (Number.isFinite(value) ? value.toFixed(digits) : "—");

export default function PairExplorer({report, series}: {report: StudyReport; series: Bars}) {
  const [selected, setSelected] = useState(0);
  const [config, setConfig] = useState<StrategyConfig>(DEFAULT_STRATEGY);

  const pair: PairReport | undefined = report.pairs[selected];

  const run = useMemo(() => {
    if (!pair) return null;
    const index = new Map(series[pair.y].map(bar => [bar.t, bar.c]));
    const x: number[] = [];
    const y: number[] = [];
    for (const bar of series[pair.x]) {
      const other = index.get(bar.t);
      if (other !== undefined) {
        x.push(Math.log(bar.c));
        y.push(Math.log(other));
      }
    }
    return backtest(x, y, config);
  }, [pair, config, series]);

  if (!pair || !run) return <p className="note">No pair had enough overlapping history to study.</p>;

  /* ------------------------------------------------------------------ charts */

  const H = 190;
  const n = run.z.length;
  const px = (i: number) => M.left + (i / Math.max(n - 1, 1)) * (W - M.left - M.right);

  const zMax = Math.max(4.5, ...run.z.map(Math.abs).filter(Number.isFinite));
  const zy = (z: number) => M.top + (1 - (z + zMax) / (2 * zMax)) * (H - M.top - M.bottom);
  const zPath = run.z.map((z, i) => `${i === 0 ? "M" : "L"} ${px(i)} ${zy(Math.max(-zMax, Math.min(zMax, z)))}`).join(" ");

  const equityLo = Math.min(0, ...run.equity);
  const equityHi = Math.max(0, ...run.equity);
  const ey = (value: number) => M.top + (1 - (value - equityLo) / (equityHi - equityLo || 1)) * (H - M.top - M.bottom);
  const equityPath = run.equity.map((value, i) => `${i === 0 ? "M" : "L"} ${px(i)} ${ey(value)}`).join(" ");

  // Where the book was actually on risk, drawn under the equity curve.
  const bands: {from: number; to: number; side: number}[] = [];
  let start = 0;
  run.positions.forEach((position, i) => {
    if (i === 0 || position === run.positions[i - 1]) return;
    if (run.positions[i - 1] !== 0) bands.push({from: start, to: i, side: run.positions[i - 1]});
    start = i;
  });

  return (
    <>
      <div className="panel">
        <div className="panel-head">
          <span className="panel-title">Every pair, and what happened to it</span>
          <span className="note">
            {report.cointegrated} of {report.tested} cointegrate · {report.survivors} survive everything
          </span>
        </div>
        <div className="panel-body" style={{paddingTop: 6, overflowX: "auto"}}>
          <table>
            <thead>
              <tr>
                <th>Pair</th>
                <th>ADF</th>
                <th>Reject</th>
                <th>Half-life</th>
                <th>IS Sharpe</th>
                <th>OOS Sharpe</th>
                <th>Trials</th>
                <th>DSR</th>
                <th>Rotation p</th>
              </tr>
            </thead>
            <tbody>
              {report.pairs.map((entry, index) => (
                <tr
                  key={`${entry.x}-${entry.y}`}
                  onClick={() => setSelected(index)}
                  style={{
                    cursor: "pointer",
                    background: index === selected ? "rgba(95,208,160,0.07)" : undefined
                  }}
                >
                  <td style={{color: index === selected ? "var(--accent)" : undefined}}>
                    {entry.x.replace("USDT", "")}/{entry.y.replace("USDT", "")}
                  </td>
                  <td>{fmt(entry.adf.statistic)}</td>
                  <td style={{color: entry.adf.rejectedAt ? "var(--accent)" : "var(--dim)"}}>
                    {entry.adf.rejectedAt ? `${entry.adf.rejectedAt * 100}%` : "—"}
                  </td>
                  <td>{Number.isFinite(entry.ou.halfLife) ? `${entry.ou.halfLife.toFixed(0)}h` : "∞"}</td>
                  <td>{fmt(entry.inSample.sharpeAnnual)}</td>
                  <td style={{color: entry.walkForward.oosSharpeAnnual > 1 ? "var(--accent)" : undefined}}>
                    {fmt(entry.walkForward.oosSharpeAnnual)}
                  </td>
                  <td style={{color: "var(--dim)"}}>{entry.deflation.trials}</td>
                  <td style={{color: entry.deflation.dsr > 0.95 ? "var(--accent)" : "var(--danger)"}}>
                    {fmt(entry.deflation.dsr, 3)}
                  </td>
                  <td style={{color: entry.rotation.pValue < 0.05 ? "var(--accent)" : undefined}}>
                    {fmt(entry.rotation.pValue, 3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="lab" style={{marginTop: 16}}>
        <div className="panel">
          <div className="panel-head">
            <span className="panel-title">
              {pair.x.replace("USDT", "")} / {pair.y.replace("USDT", "")} · standardised spread and equity
            </span>
            <span className="note">β drifts {fmt(run.beta[0], 3)} → {fmt(run.beta[run.beta.length - 1], 3)}</span>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} style={{width: "100%", height: "auto", display: "block"}}>
            {[-config.entryZ, 0, config.entryZ].map(level => (
              <g key={level}>
                <line
                  x1={M.left}
                  x2={W - M.right}
                  y1={zy(level)}
                  y2={zy(level)}
                  stroke={level === 0 ? "#3b4757" : "#5c4426"}
                  strokeDasharray={level === 0 ? undefined : "4 4"}
                />
                <text x={M.left - 8} y={zy(level) + 3} textAnchor="end">
                  {level.toFixed(1)}
                </text>
              </g>
            ))}
            <path d={zPath} fill="none" stroke="#5fd0a0" strokeWidth={1.3} />
            <text x={M.left + 4} y={M.top + 10} fill="#8b9bb1">
              z-score of the Kalman innovation
            </text>
          </svg>

          <svg viewBox={`0 0 ${W} ${H}`} style={{width: "100%", height: "auto", display: "block", borderTop: "1px solid #161d27"}}>
            {bands.map((band, i) => (
              <rect
                key={i}
                x={px(band.from)}
                y={M.top}
                width={Math.max(px(band.to) - px(band.from), 1)}
                height={H - M.top - M.bottom}
                fill={band.side > 0 ? "rgba(95,208,160,0.09)" : "rgba(242,119,122,0.09)"}
              />
            ))}
            <line x1={M.left} x2={W - M.right} y1={ey(0)} y2={ey(0)} stroke="#3b4757" />
            <path d={equityPath} fill="none" stroke="#f0a44f" strokeWidth={1.8} />
            <text x={M.left - 8} y={ey(equityHi) + 8} textAnchor="end">
              {(equityHi * 100).toFixed(1)}%
            </text>
            <text x={M.left - 8} y={ey(equityLo)} textAnchor="end">
              {(equityLo * 100).toFixed(1)}%
            </text>
            <text x={M.left + 4} y={M.top + 10} fill="#8b9bb1">
              cumulative return, net of costs · shading is time on risk
            </text>
          </svg>

          <div className="stats">
            <div className="stat">
              <div className="stat-label">Sharpe (ann.)</div>
              <div className="stat-value accent">{fmt(run.stats.sharpeAnnual)}</div>
            </div>
            <div className="stat">
              <div className="stat-label">Total return</div>
              <div className="stat-value">{(run.stats.totalReturn * 100).toFixed(1)}%</div>
            </div>
            <div className="stat">
              <div className="stat-label">Max drawdown</div>
              <div className="stat-value">{(run.stats.maxDrawdown * 100).toFixed(1)}%</div>
            </div>
            <div className="stat">
              <div className="stat-label">Trades</div>
              <div className="stat-value">{run.trades}</div>
            </div>
            <div className="stat">
              <div className="stat-label">Time on risk</div>
              <div className="stat-value">{(run.stats.barsInMarket * 100).toFixed(0)}%</div>
            </div>
            <div className="stat">
              <div className="stat-label">Cost drag</div>
              <div className="stat-value">{(run.stats.costDrag * 100).toFixed(2)}%</div>
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <span className="panel-title">Rule</span>
            <button className="tiny ghost" onClick={() => setConfig(DEFAULT_STRATEGY)}>
              reset
            </button>
          </div>
          <div className="panel-body">
            {[
              {key: "entryZ" as const, label: "Entry |z|", min: 0.5, max: 4, step: 0.1},
              {key: "exitZ" as const, label: "Exit |z|", min: 0, max: 2, step: 0.1},
              {key: "stopZ" as const, label: "Stop |z|", min: 2, max: 8, step: 0.25},
              {key: "costBps" as const, label: "Round-trip cost, bps", min: 0, max: 40, step: 1},
              {key: "delta" as const, label: "Kalman δ (×10⁻⁴)", min: 0.1, max: 30, step: 0.1}
            ].map(control => (
              <div className="field" key={control.key}>
                <div className="field-label">
                  <span>{control.label}</span>
                  <span className="field-value">
                    {control.key === "delta" ? (config.delta * 1e4).toFixed(1) : config[control.key]}
                  </span>
                </div>
                <input
                  type="range"
                  min={control.min}
                  max={control.max}
                  step={control.step}
                  value={control.key === "delta" ? config.delta * 1e4 : config[control.key]}
                  onChange={e =>
                    setConfig({
                      ...config,
                      [control.key]: control.key === "delta" ? Number(e.target.value) / 1e4 : Number(e.target.value)
                    })
                  }
                />
              </div>
            ))}

            <p className="note">
              Every number to the left recomputes on release, from the same causal filter the study
              used. Push the cost slider from zero to ten basis points and watch how much of the
              apparent edge was never there — on an hourly rule that flips this often, transaction
              costs are not a haircut, they are the result.
            </p>

            <div className="panel-title" style={{margin: "18px 0 8px"}}>
              This pair, as judged by the study
            </div>
            <table>
              <tbody>
                <tr>
                  <td style={{textAlign: "left"}}>ADF (Engle–Granger)</td>
                  <td>{fmt(pair.adf.statistic)} vs {fmt(pair.adf.criticalValues.five)}</td>
                </tr>
                <tr>
                  <td style={{textAlign: "left"}}>OU half-life</td>
                  <td>{Number.isFinite(pair.ou.halfLife) ? `${pair.ou.halfLife.toFixed(0)} h` : "∞"}</td>
                </tr>
                <tr>
                  <td style={{textAlign: "left"}}>Walk-forward OOS</td>
                  <td>{fmt(pair.walkForward.oosSharpeAnnual)} over {pair.walkForward.folds} folds</td>
                </tr>
                <tr>
                  <td style={{textAlign: "left"}}>Configurations tried</td>
                  <td>{pair.deflation.trials}</td>
                </tr>
                <tr>
                  <td style={{textAlign: "left"}}>Luck benchmark</td>
                  <td>{fmt(pair.deflation.benchmarkSharpe, 3)} per bar</td>
                </tr>
                <tr>
                  <td style={{textAlign: "left"}}>Deflated Sharpe</td>
                  <td style={{color: pair.deflation.dsr > 0.95 ? "var(--accent)" : "var(--danger)"}}>
                    {fmt(pair.deflation.dsr, 3)}
                  </td>
                </tr>
                <tr>
                  <td style={{textAlign: "left"}}>Rotation p-value</td>
                  <td>{fmt(pair.rotation.pValue, 3)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </>
  );
}
