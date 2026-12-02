"""Joint (global) sensitivity of the frozen client-bounded scheduler to all assumed factory parameters at once
(plan: results/s13_rd_extra_plan.json). Usage: python s13_rd_gsa.py point_from point_to out.csv"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import qmc
import s13_core as S
from s13_redesign import rational
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events_fresh.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
FRESH = json.load(open('../results/s13_fresh_split.json'))['fresh']
B = 20000
LO = np.array([0.7] * 9 + [0.0, 2.0, 180, 0.80]); HI = np.array([1.3] * 9 + [2.0, 4.0, 300, 1.00])
X = qmc.scale(qmc.LatinHypercube(d=13, seed=4040).random(40), LO, HI)
PT0, SETUP0 = S.PT.copy(), S.SETUP
rows = []
for k in range(a, b):
    x = X[k]
    S.PT[:] = PT0 * x[:9].reshape(3, 3); S.SETUP = float(x[9])
    for p in range(4):
        mk = lambda: S.make_instance(np.random.default_rng(1300 + p), FRESH, E, float(x[12]), mod_mw=float(x[10]), lead=float(x[11]))
        I0 = mk(); g = S.grouped_edd(I0); start = min([g, S.atc(I0)], key=I0.f); mw = np.bincount(I0.client_b, weights=I0.mw_b)
        sols = {'grouped_edd': g, 'sa': S.sa(mk(), start, B, np.random.default_rng(0))[0], 'proposed': rational(mk, 'cap', B, 0)}
        r = dict(point=k, inst=p, **{f'x{j}': float(x[j]) for j in range(13)})
        for name, sq in sols.items():
            d = I0.client_delays(sq); r[name] = float(d.sum()); r[f'{name}_worst'] = float((d / mw).max())
        rows.append(r)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('point', k, flush=True)
S.PT[:] = PT0; S.SETUP = SETUP0
