"""Clean Epoch AI campus timelines into a campus table and a building-delivery event table.

Observed rows are dated on or before the retrieval date (2026-10-30); later rows are Epoch's projections and are used only
for the planned building count. Power columns are Epoch estimates (cooling and chip models) and are tagged as modeled.
"""
import sys, re, numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else '../data_raw'
O = sys.argv[2] if len(sys.argv) > 2 else '../data'
CUT = pd.Timestamp('2026-10-30')
t = pd.read_csv(f'{R}/epoch/data_center_timelines.csv'); t['Date'] = pd.to_datetime(t['Date'], errors='coerce')
d = pd.read_csv(f'{R}/epoch/data_centers.csv')
t = t.sort_values(['Data center', 'Date'])
camp, bev = [], []
for dc, g in t.groupby('Data center'):
    g = g.reset_index(drop=True); obs = g[g.Date <= CUT]
    nb_all = g['Buildings operational'].fillna(0); nb_obs = obs['Buildings operational'].fillna(0)
    planned_B = int(nb_all.max()); it_final = float(g['IT power (MW)'].max()); p_final = float(g['Power (MW)'].max())
    first = obs.iloc[0] if len(obs) else None
    start = first.Date if (first is not None and (0 if pd.isna(first['Buildings operational']) else first['Buildings operational']) == 0) else pd.NaT
    txt = ' '.join(g['Construction status'].fillna('').str.lower())
    cooling = 'air_cooled' if re.search(r'air[- ]cooled|dry cool|condenser', txt) else ('evaporative' if re.search(r'cooling tower|evaporat', txt) else 'unknown')
    gas = bool(re.search(r'turbine|natural gas|on-site gas|behind[- ]the[- ]meter', txt))
    prev = 0
    for _, r in obs.iterrows():
        n = int(0 if pd.isna(r['Buildings operational']) else r['Buildings operational'])
        if n > prev:
            for k in range(prev + 1, n + 1):
                bev.append(dict(dc=dc, k=k, date=r.Date, batch=n - prev, it_mw_cum=float(0 if pd.isna(r['IT power (MW)']) else r['IT power (MW)'])))
            prev = n
    info = d[d.Name == dc]
    camp.append(dict(dc=dc, country=info.Country.iloc[0] if len(info) else '', owner=str(info.Owner.iloc[0]).split('#')[0].strip() if len(info) else '',
                     planned_B=planned_B, it_mw_final=it_final, power_mw_final=p_final, it_mw_per_bld=it_final / max(planned_B, 1),
                     start=start, first_obs=obs.Date.min() if len(obs) else pd.NaT, n_obs_rows=len(obs), n_future_rows=int((g.Date > CUT).sum()),
                     built_obs=int(nb_obs.max()) if len(nb_obs) else 0, cooling=cooling, onsite_gas=gas))
C = pd.DataFrame(camp); E = pd.DataFrame(bev)
E = E.merge(C[['dc', 'start']], on='dc', how='left')
E['months_from_start'] = (E.date - E.start).dt.days / 30.44
f1 = E[E.k == 1].set_index('dc').months_from_start
C['first_op_months'] = C.dc.map(f1)
C.to_csv(f'{O}/campuses.csv', index=False); E.to_csv(f'{O}/building_events.csv', index=False)
print(C[['planned_B', 'it_mw_final', 'it_mw_per_bld', 'built_obs', 'first_op_months']].describe().round(2).to_string())
print('start known', C.start.notna().sum(), '| first op observed with start', C.first_op_months.notna().sum(), '| negative', (C.first_op_months < 0).sum())
print('cooling', C.cooling.value_counts().to_dict(), '| onsite gas', C.onsite_gas.sum(), '| US', (C.country == 'United States').sum())
print('building events observed', len(E), '| campuses with >=2 observed buildings', (C.built_obs >= 2).sum(), '| batch sizes', E.groupby(['dc', 'date']).size().value_counts().sort_index().to_dict())
