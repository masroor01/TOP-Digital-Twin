import React, { useState, useEffect } from 'react';
import { Card, SectionLabel, Metric, Badge, Spinner, CropBadge, Alert, InfoButton } from '../ui';
import PlotChart from '../PlotChart';
import PolicyAnalogues from '../PolicyAnalogues';
import RegimeNotice from '../RegimeNotice';
import { fmtRs, fmtRsKg, fmtPct, fmtDate, HORIZONS, CROP_ICON, CROP_COLOR } from '../../lib/theme';
import { api } from '../../lib/api';

const SEASON_LABEL = {
  peak_arrival: 'Peak Arrival', lean: 'Lean Season', kharif: 'Kharif Season',
  rabi_arrival: 'Rabi Arrival', harvest: 'Harvest Season', storage: 'Storage Period',
};

export default function SimulationTab({ sim, crop, market, marketId, overrides, horizon }) {
  const [dailyOpen, setDailyOpen] = useState(false);
  const [daily, setDaily] = useState(null);
  const [dailyLoading, setDailyLoading] = useState(false);
  const [reliability, setReliability] = useState([]);
  useEffect(() => { api.horizonReliability().then((r) => setReliability(r.rows || [])).catch(() => setReliability([])); }, []);

  // The daily curve belongs to one crop, market and scenario, so it is re-fetched whenever any of them changes
  // while the section is open (otherwise it would keep showing the market it was first opened for).
  const overridesKey = JSON.stringify(overrides || {});
  useEffect(() => {
    if (!dailyOpen) return undefined;
    let stale = false;
    setDailyLoading(true);
    const timer = setTimeout(() => {
      api.dailyCurve({ crop, marketId, overrides })
        .then((d) => { if (!stale) setDaily(d); })
        .catch(() => { if (!stale) setDaily(null); })
        .finally(() => { if (!stale) setDailyLoading(false); });
    }, 250);
    return () => { stale = true; clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dailyOpen, crop, marketId, overridesKey]);

  if (!sim) return <Spinner label="Running simulation…" />;

  const { ticker, kpis, chart, dataQuality } = sim;
  const cropColor = CROP_COLOR[crop];
  const dq = dataQuality || {};

  function toggleDaily() {
    setDailyOpen((v) => !v);
  }

  const mainTraces = [
    {
      x: chart.history.map((h) => h.weekStart), y: chart.history.map((h) => h.price),
      type: 'scatter', mode: 'lines', name: 'Historical Observed Price', line: { color: cropColor, width: 2 },
    },
    {
      x: [...chart.dates, ...chart.dates.slice().reverse()],
      y: [...chart.bandUpper, ...chart.bandLower.slice().reverse()].map((v) => (v == null ? v : Math.max(0, v))), // a price cannot be below zero
      fill: 'toself', fillcolor: 'rgba(27,67,50,0.10)', line: { width: 0 },
      name: chart.bandKind === 'outcome' ? 'Likely range (80 % of past outcomes in similar situations)' : '±RMSE Uncertainty Range', hoverinfo: 'skip', type: 'scatter',
    },
    {
      x: chart.dates, y: chart.baselineCurve, type: 'scatter', mode: 'lines+markers', name: 'Baseline Forecast',
      line: { color: '#8B9A8F', width: 2.4, dash: 'dot' }, marker: { size: 6, color: '#8B9A8F' },
    },
    {
      x: chart.dates, y: chart.scenarioCurve, type: 'scatter', mode: 'lines+markers', name: 'Scenario Forecast',
      line: { color: '#B45309', width: 2.4, dash: 'dash' }, marker: { size: 6, color: '#B45309' },
    },
    {
      x: [sim.targetDate], y: [kpis.scenario], type: 'scatter', mode: 'markers', name: `Target`,
      marker: { size: 13, symbol: 'star', color: '#2D6A4F', line: { width: 1.5, color: '#0F2D20' } },
      hovertemplate: `Target<br>%{x}<br>₹%{y:,.0f}<extra></extra>`,
    },
  ];

  const deltaTone = kpis.delta > 0 ? 'up' : kpis.delta < 0 ? 'down' : null;

  return (
    <div>
      {dq.dataWeeksStale >= 8 && (
        <Alert tone="warning">⚠️ <b>Feed Staleness:</b> Market data is <b>{dq.dataWeeksStale} weeks</b> behind current calendar date.</Alert>
      )}
      {dq.noForecast && (
        <Alert tone="error">🛑 <b>No forecast for this market:</b> it has no recent price to forecast from
          {kpis.lastObservedDate ? <> (last trade {fmtDate(kpis.lastObservedDate, { year: true })})</> : null}.</Alert>
      )}
      {!dq.noForecast && dq.sufficientHistory === false && (
        <Alert tone="error">🛑 <b>Insufficient History:</b> This market has too little trade data for its forecast to be relied on.</Alert>
      )}
      {dq.staleReference && (dq.sufficientHistory === null || dq.sufficientHistory !== false) && (
        <Alert tone="warning">⚠️ <b>Stale Reference Price:</b> Most recent trade occurred on <b>{fmtDate(kpis.lastObservedDate, { year: true })}</b>.</Alert>
      )}
      {dq.pctImputedLast52w != null && dq.pctImputedLast52w >= 50 && (
        <Alert tone="warning">⚠️ <b>Data Quality:</b> {Math.round(dq.pctImputedLast52w)}% of last 52 weeks are imputed.</Alert>
      )}

      <div className="flex items-center gap-2">
        <SectionLabel>Multi-Horizon Baseline Forecasts</SectionLabel>
        <InfoButton title="Why four horizons?">
          <p className="mb-2">
            The model produces four independent forecasts — <b>1, 4, 13, and 26 weeks</b> ahead — from the same
            reference date, each trained and validated separately rather than derived from one another. Together
            they cover different planning needs: 1W for near-term trading decisions, 4W for monthly procurement
            planning, and 13W/26W for seasonal positioning (sowing, storage, and export/import timing).
          </p>
          <p className="mb-2">
            Accuracy differs by crop and horizon, so read the figure shown for the horizon you are using. A high accuracy
            figure does not by itself mean the forecast is useful: at one week no crop beats a no-change guess (see About).
          </p>
        </InfoButton>
      </div>
      <p className="text-xs text-[var(--text-secondary)] mb-2">
        Forecasts start from the week of <b>{fmtDate(sim.asOf, { year: true })}</b>.
      </p>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
        {ticker.map((t) => (
          <div key={t.horizon}>
            <Metric label={`Horizon ${t.horizon}W · ${fmtDate(t.date)}`} value={fmtRs(t.price, { perQ: true })} sub={fmtRsKg(t.price)}
              spark={t.spark} sparkColor={cropColor} accent={cropColor}
              icon={<CropBadge crop={crop} icon={CROP_ICON[crop]} color={cropColor} size="sm" />}
              help={!dq.noForecast && t.rmse ? `±₹${Math.round(t.rmse).toLocaleString()} (${t.wape.toFixed(0)}% WAPE)` : ''} />
            {new Date(t.date).getTime() + 7 * 86400000 <= Date.now() && (
              <div className="text-center mb-1"><Badge>⏱ This week has already passed</Badge></div>
            )}
            {t.season && (
              <div className="text-center -mt-1.5">
                <Badge>🌾 {SEASON_LABEL[t.season] || t.season}</Badge>
              </div>
            )}
            {(() => {
              const rel = reliability.find((r) => r.crop === crop && r.horizon_weeks === t.horizon);
              if (dq.noForecast || !rel || rel.beats_no_change) return null;
              return (
                <div className="text-center mt-1" title={`Backtest 2022–26: this forecast was ${Math.abs(rel.skill_vs_no_change).toFixed(1)} points worse than simply carrying the last price forward (skill ${rel.skill_vs_no_change.toFixed(1)}). Use the last observed price as the safer reference at this horizon.`}>
                  <Badge tone="up">≈ No better than no-change</Badge>
                </div>
              );
            })()}
          </div>
        ))}
      </div>

      <RegimeNotice regime={sim.regime} horizon={horizon} />
      <p className="text-xs text-[var(--text-secondary)] mb-2">
        Scenario results are model sensitivities, not causal estimates of what a policy or shock would actually do.
        {crop === 'onion' && ' The export ban, minimum export price and export duty are not applied to the forecast, even when one is in force, because their price effect could not be identified; switching one on shows historical analogues below instead.'}
      </p>
      {(() => {
        const flat = (sim.isolatedEffects || []).filter((e) => e.noResponse && !String(e.field).startsWith('export_') && e.field !== 'mep_usd_per_tonne');
        if (!flat.length) return null;
        return (
          <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2 mb-2">
            No model response at this horizon for: {flat.map((e) => e.label).join(', ')}.{' '}
            {flat.some((e) => e.outsideObserved) ? 'Some of these values are outside the range the model was trained on. ' : ''}
            That means the model has not learned a reaction to this move, not that the lever has no real-world effect.
          </p>
        );
      })()}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
        <Metric label={`Baseline`} value={fmtRs(kpis.baseline, { perQ: true })} sub={fmtRsKg(kpis.baseline)} help="Unmodified baseline model projection." />
        <Metric label={`Scenario`} value={fmtRs(kpis.scenario, { perQ: true })} sub={fmtRsKg(kpis.scenario)}
          delta={dq.noForecast ? undefined : `${fmtRs(kpis.delta)} (${fmtPct(kpis.deltaPct)})`} deltaTone={deltaTone}
          help="Model projection with active scenario modifier inputs." />
        <Metric label="Latest Mandi Price"
          value={kpis.lastObservedPrice != null ? fmtRs(kpis.lastObservedPrice, { perQ: true }) : 'N/A'}
          sub={kpis.lastObservedPrice != null
            ? `${fmtRsKg(kpis.lastObservedPrice)}${kpis.lastObservedDate ? ` · week of ${fmtDate(kpis.lastObservedDate, { year: true })}` : ''}`
            : undefined}
          help="Most recent non-imputed trade price reported from the mandi." />
        {dq.noForecast ? (
          <Metric label="Model Accuracy" value="N/A" help="There is no forecast for this market, so there is no accuracy to show." />
        ) : (
          <Metric label="Model Accuracy" value={kpis.wape != null ? `~${Math.max(0, 100 - kpis.wape).toFixed(0)}%` : 'N/A'}
            delta={
              kpis.marketWape != null
                ? `This market: ~${Math.max(0, 100 - kpis.marketWape).toFixed(0)}%` +
                  (kpis.stateWape != null ? ` · State: ~${Math.max(0, 100 - kpis.stateWape).toFixed(0)}%` : '') +
                  ` (${kpis.marketWapeN}wk history)`
                : 'This market: not enough backtest history'
            }
            icon={
              <InfoButton title="How accuracy is calculated">
                <p>
                  Three figures below, each a different level of pooling — they can legitimately differ from
                  one another.
                </p>
                <p>
                  <b>Crop-wide (main number{kpis.wape != null ? `, ~${Math.max(0, 100 - kpis.wape).toFixed(0)}%` : ''}):</b>{' '}
                  100% − WAPE from the shared model's validated backtest across <i>every</i> market of this crop at this
                  horizon (WAPE = total absolute error ÷ total actual value — more robust than a plain average of
                  percentage errors, since one oddly-low-price week can't distort it the way it would a simple average).
                  One model serves all markets, so this is identical no matter which market is selected.
                </p>
                <p>
                  <b>State{market?.state ? ` (${market.state})` : ''}
                  {kpis.stateWape != null ? `, ~${Math.max(0, 100 - kpis.stateWape).toFixed(0)}%` : ''}:</b>{' '}
                  this state's own backtested accuracy, pooling every market in it
                  {kpis.stateWapeN != null ? ` (${kpis.stateWapeN} backtested weeks)` : ''}. Blended ("shrunk") toward
                  the crop-wide figure when the state has too little history to trust on its own.
                </p>
                <p>
                  <b>This market{market?.market ? ` (${market.market})` : ''}
                  {kpis.marketWape != null ? `, ~${Math.max(0, 100 - kpis.marketWape).toFixed(0)}%` : ''}:</b>{' '}
                  this specific market's own backtested accuracy
                  {kpis.marketWapeN != null ? ` (${kpis.marketWapeN} backtested weeks` : ''}
                  {kpis.marketWapeRaw != null ? `, raw un-blended figure ~${Math.max(0, 100 - kpis.marketWapeRaw).toFixed(0)}%)` : kpis.marketWapeN != null ? ')' : ''}.
                  Blended toward its <i>state's</i> estimate (not straight to the crop-wide one) when this market's own
                  history is thin — so a market with little data still shows a trustworthy number instead of a noisy
                  or hidden one.
                </p>
                <p className="text-[var(--text-secondary)] italic opacity-80">
                  Why shrinkage: a market backtested on only a few weeks can show a wildly noisy raw accuracy by chance.
                  Blending it toward its state (and the state toward the crop) pulls thin-data estimates toward a more
                  reliable parent average, weighted by how much data each level actually has.
                </p>
              </InfoButton>
            }
            help={kpis.wape != null
              ? `100% - WAPE (${kpis.wape.toFixed(0)}%), validated across every market for this crop+horizon — one shared model serves all markets, so this figure is the same regardless of which market is selected. "This market" and "State" below are this market's and its state's own backtested accuracy (Script 47), each shrinkage-blended toward its parent level to stay reliable even with thin history` +
                (kpis.marketWapeRaw != null ? ` (this market's raw, un-blended figure: ~${Math.max(0, 100 - kpis.marketWapeRaw).toFixed(0)}%)` : '') +
                ` — these can differ meaningfully from the crop-wide figure.`
              : ''} />
        )}
      </div>

      <PolicyAnalogues crop={crop} overrides={overrides || {}} baseRow={sim.baseRow} />

      <Card className="p-3" accent={cropColor}>
        <PlotChart data={mainTraces} height={440} layout={{
          xaxis: { title: { text: 'Date' } }, yaxis: { title: { text: 'Price (Rs/quintal)' } }, hovermode: 'x unified',
          shapes: [
            { type: 'line', x0: sim.asOf, x1: sim.asOf, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dot', color: '#C9CEC1' } },
            { type: 'line', x0: sim.targetDate, x1: sim.targetDate, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dash', color: '#2D6A4F' } },
          ],
        }} />
      </Card>

      <div className="mt-3">
        <button onClick={toggleDaily} className="text-sm font-semibold rounded-lg border border-[var(--border-color-strong)] bg-[var(--card-bg)] text-[var(--text-primary)] px-4 py-2 hover:bg-[var(--brand)] hover:text-white hover:border-[var(--brand)] transition">
          {dailyOpen ? '🔼 Hide Daily Disaggregation' : '📅 Expand Daily Disaggregation Curve'}
        </button>
      </div>

      {dailyOpen && (
        <Card className="p-4 mt-3">
          {dailyLoading && <Spinner label="Interpolating daily curve…" />}
          {!dailyLoading && daily && daily.points.length === 0 && (
            <p className="text-sm text-[var(--text-secondary)]">No daily curve available (today is beyond this market's horizon, or the crop lacks a daily-noise factor).</p>
          )}
          {!dailyLoading && daily && daily.points.length > 0 && (
            <>
              <div className="marquee-wrap overflow-hidden whitespace-nowrap border border-[var(--border-color)] rounded-lg py-2 mb-3 bg-[var(--bg-app-alt)]">
                <div className="marquee-track text-xs text-[var(--text-primary)]" style={{ animationDuration: `${Math.max(300, daily.points.length * 5)}s` }}>
                  {daily.points.map((p) => (
                    <span key={p.date} className="bg-[var(--card-bg)] px-2 py-0.5 rounded-md border border-[var(--border-color)] mr-4">
                      {fmtDate(p.date)}: <b>{fmtRs(p.price, { perQ: true })}</b> · <b>{fmtRsKg(p.price)}</b>
                    </span>
                  ))}
                </div>
              </div>
              <PlotChart height={360} layout={{
                title: { text: 'Smooth Daily Price Trajectory and Volatility Band', font: { size: 14 } },
                margin: { l: 70, r: 75, t: 70, b: 55 },
                xaxis: { title: { text: 'Date', standoff: 10 }, showgrid: true, gridcolor: '#EEF0EA', zeroline: false, tickfont: { size: 10, color: '#5B6B60' } },
                yaxis: { title: { text: 'Price (Rs/quintal)', standoff: 8 }, showgrid: true, gridcolor: '#EEF0EA', zeroline: false, tickformat: ',.0f', tickfont: { size: 10, color: '#5B6B60' } },
                yaxis2: { title: { text: 'Price (Rs/kg)', standoff: 8 }, overlaying: 'y', side: 'right', showgrid: false, zeroline: false, tickformat: '.1f', tickfont: { size: 10, color: '#5B6B60' } },
                legend: { orientation: 'h', yanchor: 'bottom', y: 1.01, xanchor: 'center', x: 0.5, font: { size: 11, color: '#5B6B60' } },
                hovermode: 'x unified',
              }} data={[
                {
                  x: [...daily.points.map((p) => p.date), ...daily.points.map((p) => p.date).reverse()],
                  y: [...daily.points.map((p) => p.price + p.band), ...daily.points.map((p) => p.price - p.band).reverse()],
                  fill: 'toself', fillcolor: 'rgba(45,106,79,0.12)', line: { width: 0 }, name: 'Daily Noise Band (±1 SD)', hoverinfo: 'skip', type: 'scatter',
                },
                {
                  x: daily.points.map((p) => p.date), y: daily.points.map((p) => p.price),
                  type: 'scatter', mode: 'lines', line: { color: '#2D6A4F', width: 2 }, name: 'PCHIP Daily Trend',
                  hovertemplate: '%{y:,.0f} Rs/quintal (%{customdata:.2f} Rs/kg)<extra></extra>', customdata: daily.points.map((p) => p.price / 100),
                },
                {
                  // invisible trace that gives the right-hand Rs/kg axis the same range as the band
                  x: [...daily.points.map((p) => p.date), ...daily.points.map((p) => p.date).reverse()],
                  y: [...daily.points.map((p) => (p.price + p.band) / 100), ...daily.points.map((p) => (p.price - p.band) / 100).reverse()],
                  yaxis: 'y2', type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false,
                },
              ]} />
            </>
          )}
        </Card>
      )}
    </div>
  );
}
