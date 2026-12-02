"""Fresh confirmation campuses for the redesigned S13 scheduler (frozen before any scoring).

Campuses used in neither the development nor the test split, with at least two building energizations and a known start.
Unlike build_campuses.py, building dates come from the full Epoch timeline: observed rows up to the retrieval date
(2026-10-30) and Epoch's projected rows after it, which play the role of planned energization dates in an order book.
"""
import json, hashlib, pandas as pd

R, O = '../data_raw/epoch', '../data'
CUT = pd.Timestamp('2026-10-30')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
C = pd.read_csv(f'{O}/campuses.csv', parse_dates=['start'])
split = json.load(open('../results/s13_split.json')); used = set(split['dev']) | set(split['test'])
t = pd.read_csv(f'{R}/data_center_timelines.csv'); t['Date'] = pd.to_datetime(t['Date'], errors='coerce')
t = t.sort_values(['Data center', 'Date'])
rows = []
for dc, g in t.groupby('Data center'):
    if dc in used:
        continue
    prev = 0
    for _, r in g.iterrows():
        n = int(0 if pd.isna(r['Buildings operational']) else r['Buildings operational'])
        if n > prev:
            for k in range(prev + 1, n + 1):
                rows.append(dict(dc=dc, k=k, date=r.Date, batch=n - prev, projected=bool(r.Date > CUT)))
            prev = n
E = pd.DataFrame(rows).merge(C[['dc', 'start']], on='dc', how='left')
E['months_from_start'] = (E.date - E.start).dt.days / 30.44
n_b = E.groupby('dc').k.max()
fresh = sorted(dc for dc in n_b.index if n_b[dc] >= 2 and E[E.dc == dc].start.notna().all())
E = E[E.dc.isin(fresh)].reset_index(drop=True)
E.to_csv(f'{O}/building_events_fresh.csv', index=False)
out = {'fresh': fresh, 'rule': 'not in s13_split.json; >= 2 building energizations in the full timeline; start known',
       'buildings': int(len(E)), 'buildings_projected': int(E.projected.sum()),
       'timelines_sha256': sha(f'{R}/data_center_timelines.csv'), 'events_sha256': sha(f'{O}/building_events_fresh.csv'),
       'frozen': '2026-10-31, before any scoring on these campuses'}
json.dump(out, open('../results/s13_fresh_split.json', 'w'), indent=1)
print(len(fresh), 'campuses;', len(E), 'buildings;', int(E.projected.sum()), 'projected')
