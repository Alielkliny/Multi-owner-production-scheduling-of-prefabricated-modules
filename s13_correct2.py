"""Exact correctness check: tiny instances (one campus, 20 MW modules, tight lead) with changeover set to zero so the
CP-SAT model is exact; CP-SAT proves the optimum and the proposed scheduler is compared with it."""
import json, numpy as np, pandas as pd
import s13_core as S, s13_cpsat as CP
S.SETUP = 0.0
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
TEST = json.load(open('../results/s13_split.json'))['test']
rows = []
for p in range(12):
    mk = lambda: S.make_instance(np.random.default_rng(3000 + p), TEST, E, 0.9, n_camp=1, mod_mw=20.0, lead=60, site=0)
    I0 = mk(); g = S.grouped_edd(I0)
    sp, vp = S.bbig(mk(), list(np.argsort(I0.due_b, kind='stable')), 5000, np.random.default_rng(0))
    Ic = mk(); sq, vc, st = CP.solve(Ic, 120.0, 2, g)
    rows.append(dict(inst=p, modules=len(I0.typ), buildings=len(I0.mw_b), practice=I0.f(g), proposed=vp, cpsat_decoded=vc, cpsat_objective=Ic.cp_objective, cpsat_bound=Ic.cp_bound, cpsat_status=st))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv('../results/s13_correctness_exact.csv', index=False); print(R.to_string())
