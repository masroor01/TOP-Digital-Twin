import sys, pandas as pd
sys.path.insert(0, 'scripts')
import panel_layers as L
p = pd.read_csv('data/agmarknet_weekly/onion_weekly_panel.csv', parse_dates=['week_start'])
p = p[p.week_start <= '2026-10-26'].copy()
p['crop'] = 'onion'; p['year'] = p.week_start.dt.year; p['month'] = p.week_start.dt.month
sat = L.load_satellite_climate()
print(sat.columns.tolist()[:25])
keys = [k for k in ('crop', 'week_start') if k in sat.columns]
s = sat[keys + ['chirps_rain_mm', 'era5_heat_35', 's2_ndvi_anom']]
p = p.merge(s, on=keys, how='left')
p = L.join_macro(p)
p = p[0] if isinstance(p, tuple) else p
p[['crop','market_id','week_start','modal_price_weighted','imputed','arrivals_tonnes_week','chirps_rain_mm','era5_heat_35','s2_ndvi_anom','diesel_4city_rs_litre']].to_csv(sys.argv[1], index=False)
print(len(p), p.week_start.max(), p[['chirps_rain_mm','era5_heat_35','s2_ndvi_anom','diesel_4city_rs_litre']].notna().mean().round(2).to_dict())
