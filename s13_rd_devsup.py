"""Complete the development roster for the chosen client-rational variant: CP-SAT (60 s, 1 worker, practice warm start)
and the chosen variant without interleaving, on the same 30 development books. Usage: python s13_rd_devsup.py u variant out.csv"""
import sys, json, time, numpy as np, pandas as pd
import s13_core as S, s13_cpsat as CP
from s13_redesign import rational
u, VAR, out = float(sys.argv[1]), sys.argv[2], sys.argv[3]
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
camps = json.load(open('../results/s13_split.json'))['dev']
rows = []; t0 = time.time()
for p in range(10):
    mk = lambda: S.make_instance(np.random.default_rng(500 + p), camps, E, u)
    I0 = mk(); g = S.grouped_edd(I0); mw = np.bincount(I0.client_b, weights=I0.mw_b); ref = I0.client_delays(g)
    sq, v, st = CP.solve(mk(), 60.0, 1, g)
    sols = {'cpsat': sq if sq is not None else g, 'ablation_no_interleave': rational(mk, VAR, 20000, 0, use_interleave=False)}
    for name, s in sols.items():
        d = I0.client_delays(s)
        rows.append(dict(split='dev', u=u, inst=p, method=name, jobs=len(I0.typ), buildings=len(I0.mw_b), clients=len(mw),
                         mw_days_delay=float(d.sum()), worst_client_delay_days=float((d / mw).max()),
                         clients_worse_than_practice=int((d > ref + 1e-6).sum()), cpsat_status=st if name == 'cpsat' else ''))
    pd.DataFrame(rows).to_csv(out, index=False)
    print('devsup', u, p, f'{time.time() - t0:.0f}s', flush=True)
