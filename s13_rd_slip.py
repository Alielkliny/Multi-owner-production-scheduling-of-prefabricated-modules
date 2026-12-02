"""Date-slip replay on fresh order books (plan: results/s13_rd_extra_plan.json): plans are made on the projected
energization dates, and each plan's shipment dates are replayed against realized due dates in which projected buildings
move by a campus-level shift and a building-level jitter; buildings with observed dates keep their dates."""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import s13_core as S
from s13_redesign import rational
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events_fresh.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
FRESH = json.load(open('../results/s13_fresh_split.json'))['fresh']
B = 20000; rng = np.random.default_rng(5050); rows = []
for p in range(10):
    mk = lambda: S.make_instance(np.random.default_rng(1300 + p), FRESH, E, 0.9)
    I0 = mk(); g = S.grouped_edd(I0); start = min([g, S.atc(I0)], key=I0.f)
    sel = np.random.default_rng(1300 + p).choice(FRESH, 4, replace=False)          # same first draw as make_instance
    proj = np.concatenate([E[E.dc == c].sort_values('k').projected.values for c in sel]).astype(bool)
    assert len(proj) == len(I0.mw_b)
    sols = {'grouped_edd': g, 'sa': S.sa(mk(), start, B, np.random.default_rng(0))[0], 'ig': S.ig(mk(), start, B, np.random.default_rng(0))[0],
            'proposed': rational(mk, 'cap', B, 0)}
    ship = {}
    for k, sq in sols.items():
        I0.f(sq); ship[k] = I0.ship.copy()
    mw = np.bincount(I0.client_b, weights=I0.mw_b); res = {k: [] for k in sols}; resw = {k: [] for k in sols}
    for r in range(100):
        shift = rng.uniform(-90, 180, len(mw))[I0.client_b] + rng.uniform(-30, 30, len(I0.mw_b))
        due = I0.due_b + np.where(proj, shift, 0.0)
        for k in sols:
            late = np.maximum(ship[k] - due, 0) * I0.mw_b; cd = np.bincount(I0.client_b, weights=late, minlength=len(mw))
            res[k].append(late.sum()); resw[k].append((cd / mw).max())
    rows.append(dict(inst=p, buildings=len(I0.mw_b), projected=int(proj.sum()), **{f'{k}_total': float(np.mean(v)) for k, v in res.items()},
                     **{f'{k}_worst': float(np.mean(v)) for k, v in resw.items()}))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('../results/s13_rd_slip.csv', index=False)
out = {}
for m in ['grouped_edd', 'sa', 'ig']:
    for met in ['total', 'worst']:
        d = R[f'{m}_{met}'] - R[f'proposed_{met}']
        out[f'{met}_vs_{m}'] = dict(reduction=float(1 - R[f'proposed_{met}'].sum() / R[f'{m}_{met}'].sum()), wins=int((d > 1e-6).sum()),
                                    losses=int((d < -1e-6).sum()), p=float(wilcoxon(d).pvalue) if (d.abs() > 1e-6).any() else 1.0)
json.dump(out, open('../results/s13_rd_slip_summary.json', 'w'), indent=1); print(json.dumps(out, indent=1))
