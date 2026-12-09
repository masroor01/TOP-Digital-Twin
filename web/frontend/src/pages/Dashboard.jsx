import React, { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import Sidebar from '../components/Sidebar';
import Navbar from '../components/Navbar';
import SimulationTab from '../components/tabs/SimulationTab';
import AttributionTab from '../components/tabs/AttributionTab';
import BenchmarksTab from '../components/tabs/BenchmarksTab';
import MultiMarketTab from '../components/tabs/MultiMarketTab';
import AuditTab from '../components/tabs/AuditTab';
import ValidationTab from '../components/tabs/ValidationTab';
import FeatureImportanceTab from '../components/tabs/FeatureImportanceTab';
import ModelComparison from '../components/ModelComparison';
import { Spinner, Alert } from '../components/ui';
import { api } from '../lib/api';
import { HORIZONS } from '../lib/theme';

const TABS = [
  { key: 'simulation', label: '📈 Simulation' },
  { key: 'attribution', label: '🎯 Attribution' },
  { key: 'benchmarks', label: '🏆 Benchmarks' },
  { key: 'multimarket', label: '🗺️ Multi-Market' },
  { key: 'validation', label: '📐 Validation' },
  { key: 'features', label: '🧬 Feature Importance' },
  { key: 'audit', label: '🔍 Audit' },
];

export default function Dashboard() {
  const [meta, setMeta] = useState(null);
  const [healthy, setHealthy] = useState(false);

  const [crop, setCrop] = useState('tomato');
  const [stateSel, setStateSel] = useState('');
  const [states, setStates] = useState([]);
  const [markets, setMarkets] = useState([]);
  const [market, setMarket] = useState(null);
  const [horizon, setHorizon] = useState(HORIZONS[1]);
  const [overrides, setOverrides] = useState({});

  const [baseRow, setBaseRow] = useState(null);
  const [sim, setSim] = useState(null);
  const [simError, setSimError] = useState(null);
  const [tab, setTab] = useState('simulation');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  useEffect(() => {
    api.meta().then(setMeta);
    api.health().catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    api.health().then((h) => { if (!cancelled) setHealthy(!!h.inference?.ok); }).catch(() => setHealthy(false));
    const id = setInterval(() => {
      api.health().then((h) => setHealthy(!!h.inference?.ok)).catch(() => setHealthy(false));
    }, 15000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);

  // crop change -> reload states
  // The previous crop's state/market/baseline are cleared at once: otherwise the new crop is requested with the old
  // crop's market id (404s on /reference and /simulate until the new market list arrives).
  useEffect(() => {
    let cancelled = false;
    setOverrides({});
    setStates([]); setStateSel(''); setMarkets([]); setMarket(null); setBaseRow(null); setSim(null);
    api.states(crop).then((s) => {
      if (cancelled) return;
      setStates(s);
      setStateSel(s[0] || '');
    });
    return () => { cancelled = true; };
  }, [crop]);

  // state change -> reload markets
  useEffect(() => {
    if (!stateSel) return;
    let cancelled = false;
    api.markets(crop, stateSel).then((list) => {
      if (cancelled) return;
      const m = list.map((x) => ({ ...x, _crop: crop }));   // remembers which crop's list the market came from
      setMarkets(m);
      setMarket(m[0] || null);
    });
    return () => { cancelled = true; };
  }, [crop, stateSel]);

  // market change -> reload baseline reference row
  useEffect(() => {
    if (!market || market._crop !== crop) return;
    let cancelled = false;
    setOverrides({});
    api.reference(crop, market.marketId).then((r) => { if (!cancelled) setBaseRow(r); }).catch(() => { if (!cancelled) setBaseRow(null); });
    return () => { cancelled = true; };
  }, [crop, market?.marketId]);

  // scenario change -> re-run simulation
  useEffect(() => {
    if (!market || market._crop !== crop) return;
    let cancelled = false;
    setSimError(null);
    // Wait for a short pause: a dragged slider fires on every step and would use up the rate limit.
    const timer = setTimeout(() => {
      api.simulate({ crop, marketId: market.marketId, horizon, overrides })
        .then((r) => { if (!cancelled) setSim(r); })
        .catch((e) => { if (!cancelled) setSimError(e?.response?.data?.error || e.message); });
    }, 250);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [crop, market?.marketId, horizon, overrides]);

  const marketCounts = meta?.marketCounts;
  const targetDate = sim?.targetDate;

  return (
    <div className="h-screen flex flex-col">
      <Navbar crop={crop} market={market} healthy={healthy} onMenuClick={() => setSidebarOpen(true)} />
      <div className="flex flex-1 min-h-0 relative">
        {sidebarOpen && (
          <div className="fixed inset-0 bg-[var(--brand-dark)]/40 z-30 md:hidden" onClick={() => setSidebarOpen(false)} />
        )}
        <div className={`fixed inset-y-0 left-0 z-40 transition-transform duration-200 md:static md:translate-x-0 md:z-auto ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}>
          <Sidebar
            meta={meta} crop={crop} setCrop={setCrop}
            states={states} stateSel={stateSel} setStateSel={setStateSel}
            markets={markets} market={market} setMarket={setMarket}
            horizon={horizon} setHorizon={setHorizon}
            baseRow={baseRow} overrides={overrides} setOverrides={setOverrides}
            targetDate={targetDate} marketCounts={marketCounts}
            onClose={() => setSidebarOpen(false)}
          />
        </div>
        <main className="flex-1 min-w-0 overflow-y-auto px-3 sm:px-6 py-5">
          <ModelComparison crop={crop} />
          <div className="flex gap-1 mb-5 border-b border-[var(--border-color)] overflow-x-auto whitespace-nowrap relative">
            {TABS.map((t) => (
              <button key={t.key} onClick={() => setTab(t.key)}
                className={`relative shrink-0 font-display text-sm font-semibold px-3.5 py-2.5 -mb-px transition rounded-t-md ${
                  tab === t.key
                    ? 'text-[var(--brand)] bg-[var(--bg-app-alt)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--brand)] hover:bg-[var(--bg-app-alt)]/60'
                }`}>
                {t.label}
                {tab === t.key && (
                  <motion.span layoutId="tab-underline" className="absolute left-0 right-0 -bottom-[1px] h-[3px] rounded-full"
                    style={{ background: 'var(--accent)' }} transition={{ type: 'spring', stiffness: 500, damping: 35 }} />
                )}
              </button>
            ))}
          </div>

          <p className="text-xs text-[var(--text-secondary)] mb-3">
            Against a no-change guess the models do better for tomato from 4 weeks and for onion at 26 weeks (onion at 13 weeks is marginal); potato is not reliable, and at one week no crop beats it. On the latest two years (2025–26) only tomato and onion at 26 weeks stayed ahead. Rescored 8 Dec 2026 (see About).
          </p>
          {simError && <Alert tone="error">Simulation error: {simError}</Alert>}
          {!meta || !market ? (
            <Spinner label="Loading dashboard…" />
          ) : (
            <AnimatePresence mode="wait">
              <motion.div key={tab}
                initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.18 }}
              >
                {tab === 'simulation' && (
                  <SimulationTab sim={sim} crop={crop} market={market} marketId={market.marketId} overrides={overrides} horizon={horizon} />
                )}
                {tab === 'attribution' && <AttributionTab sim={sim} />}
                {tab === 'benchmarks' && <BenchmarksTab crop={crop} />}
                {tab === 'multimarket' && <MultiMarketTab crop={crop} markets={markets} />}
                {tab === 'validation' && <ValidationTab />}
                {tab === 'features' && <FeatureImportanceTab crop={crop} horizon={horizon} />}
                {tab === 'audit' && <AuditTab sim={sim} overrides={overrides} />}
              </motion.div>
            </AnimatePresence>
          )}
        </main>
      </div>
    </div>
  );
}
