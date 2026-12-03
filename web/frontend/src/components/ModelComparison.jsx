import React, { useEffect, useState } from 'react';
import { api } from '../lib/api';
import { CROP_ICON, HORIZONS } from '../lib/theme';

const SCALE = 60; // bar half-width covers +/-60 points of skill; larger values are clipped

function Bar({ value, color }) {
  const v = Math.max(-SCALE, Math.min(SCALE, value));
  const w = (Math.abs(v) / SCALE) * 50;
  return (
    <div className="relative h-2 rounded-sm bg-[var(--bg-app-alt)]">
      <span className="absolute top-0 bottom-0 w-px bg-[var(--border-color-strong)]" style={{ left: '50%' }} />
      <span className="absolute top-0 bottom-0 rounded-sm"
        style={{ background: color, width: `${w}%`, left: v >= 0 ? '50%' : `${50 - w}%`, opacity: value >= 0 ? 1 : 0.55 }} />
    </div>
  );
}

const fmt = (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}`;

// Small top-left card: how much the full model (M6) adds over price + arrivals only (M1), per forecast horizon.
export default function ModelComparison({ crop }) {
  const [rows, setRows] = useState(null);
  useEffect(() => { api.modelComparison().then((r) => setRows(r.rows)).catch(() => setRows([])); }, []);
  if (!rows || !rows.length) return null;
  const mine = HORIZONS.map((h) => rows.find((r) => r.crop === crop && r.horizon_weeks === h)).filter(Boolean);
  if (!mine.length) return null;

  return (
    <section aria-label="M1 versus M6 model comparison"
      className="mb-4 w-full sm:max-w-[22rem] rounded-xl border border-[var(--border-color)] bg-[var(--card-bg)] px-3 py-2.5">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="font-display text-[0.8rem] font-bold text-[var(--text-primary)]">
          {CROP_ICON[crop]} M1 vs M6 <span className="capitalize font-semibold text-[var(--text-secondary)]">· {crop}</span>
        </h3>
        <span className="text-[0.65rem] text-[var(--text-muted)]">backtest 2022–26</span>
      </div>
      <div className="flex items-center gap-3 mt-1 mb-1.5 text-[0.65rem] text-[var(--text-secondary)]">
        <span><span className="inline-block w-2 h-2 rounded-sm mr-1 align-baseline" style={{ background: '#94A3B8' }} />M1 price + arrivals</span>
        <span><span className="inline-block w-2 h-2 rounded-sm mr-1 align-baseline" style={{ background: 'var(--brand)' }} />M6 full model</span>
      </div>
      <div className="space-y-1.5">
        {mine.map((r) => {
          const better = r.M6 > r.M1 ? 'M6' : 'M1';
          return (
            <div key={r.horizon_weeks} className="grid grid-cols-[2.2rem_1fr_auto] items-center gap-2">
              <span className="text-[0.7rem] font-semibold text-[var(--text-primary)]">{r.horizon_weeks} wk</span>
              <div className="space-y-0.5">
                <Bar value={r.M1} color="#94A3B8" />
                <Bar value={r.M6} color="var(--brand)" />
              </div>
              <span className="font-mono text-[0.65rem] leading-tight text-right text-[var(--text-secondary)]" title={`${better} is better at ${r.horizon_weeks} weeks`}>
                <span className={better === 'M1' ? 'font-bold text-[var(--text-primary)]' : ''}>{fmt(r.M1)}</span><br />
                <span className={better === 'M6' ? 'font-bold text-[var(--text-primary)]' : ''}>{fmt(r.M6)}</span>
              </span>
            </div>
          );
        })}
      </div>
      <p className="text-[0.65rem] leading-snug text-[var(--text-muted)] mt-2">
        Skill vs a no-change guess (last price carried forward): to the right of the line beats it, to the left is worse.
        M6 adds macro, weather, satellite and policy inputs to M1. Bold = the better of the two.
      </p>
    </section>
  );
}
