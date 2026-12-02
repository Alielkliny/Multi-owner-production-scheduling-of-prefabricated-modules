"""Built-in client bound against post-hoc selection on a fairness front (fresh campuses, 90% utilization, 10 order books).
Front: efficiency scheduler with fairness weight lambda in {0, 0.25, 0.5, 1, 2, 4} (lambda x total MW x worst-client days per MW
added to the objective). Selection rules on the front: efficiency only, max-min, entropy-weighted TOPSIS and Nash bargaining
(clients as players, practice schedule as disagreement point). Usage: python s13_rd_front.py inst_from inst_to out.csv"""
import sys, json, numpy as np, pandas as pd
import s13_core as S
from s13_redesign import rational
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events_fresh.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
FRESH = json.load(open('../results/s13_fresh_split.json'))['fresh']
B = 20000


class FairInstance(S.Instance):
    lam = 0.0

    def f(self, seq):
        tot = S.Instance.f(self, seq)
        if self.lam == 0: return tot
        cd = np.bincount(self.client_b, weights=np.maximum(self.ship - self.due_b, 0) * self.mw_b); mw = np.bincount(self.client_b, weights=self.mw_b)
        return tot + self.lam * self.mw_b.sum() * (cd / mw).max()


rows = []
for p in range(a, b):
    mk = lambda: S.make_instance(np.random.default_rng(1300 + p), FRESH, E, 0.9)
    I0 = mk(); ref = I0.client_delays(S.grouped_edd(I0)); mw = np.bincount(I0.client_b, weights=I0.mw_b)
    plans = []
    for lam in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
        I = mk(); I.__class__ = FairInstance; I.lam = lam
        plans.append((f'lam{lam}', S.bbig(I, list(np.argsort(I.due_b, kind='stable')), B, np.random.default_rng(0))[0]))
    plans.append(('proposed', rational(mk, 'cap', B, 0)))
    for name, seq in plans:
        cd = I0.client_delays(seq)
        rows.append(dict(inst=p, plan=name, total=float(cd.sum()), worst=float((cd / mw).max()), **{f'client{c}': float(cd[c]) for c in range(len(cd))},
                         **{f'ref{c}': float(ref[c]) for c in range(len(ref))}, **{f'mw{c}': float(mw[c]) for c in range(len(mw))}))
    pd.DataFrame(rows).to_csv(out, index=False)
    print('front', p, flush=True)
