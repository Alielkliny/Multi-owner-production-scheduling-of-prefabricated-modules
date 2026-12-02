"""Client-rational scheduler on the 30 order books of the first held-out evaluation (23 campuses, seeds 900+p), where the
efficiency-only scheduler raised the worst-off client delay. Not a confirmation: these books motivated the redesign.
Same protocol as s13_experiment.py (3 runs per book). Usage: python s13_rd_revisit.py u out.csv"""
import sys, json, numpy as np, pandas as pd
import s13_core as S
from s13_redesign import rational
u, out = float(sys.argv[1]), sys.argv[2]
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
TEST = json.load(open('../results/s13_split.json'))['test']
rows = []
for p in range(10):
    mk = lambda: S.make_instance(np.random.default_rng(900 + p), TEST, E, u)
    I0 = mk(); mw = np.bincount(I0.client_b, weights=I0.mw_b); ref = I0.client_delays(S.grouped_edd(I0))
    for k in range(3):
        d = I0.client_delays(rational(mk, 'cap', 20000, k))
        rows.append(dict(split='test', u=u, inst=p, seed=k, method='client_rational', mw_days_delay=float(d.sum()),
                         worst_client_delay_days=float((d / mw).max()), clients_worse_than_practice=int((d > ref + 1e-6).sum())))
    pd.DataFrame(rows).to_csv(out, index=False)
    print('revisit', u, p, flush=True)
