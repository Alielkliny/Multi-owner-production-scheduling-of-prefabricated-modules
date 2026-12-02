"""S13 experiment runner (same protocol for development and test). Usage: split u_list inst_from inst_to seeds out.csv
Methods: fifo (naive), grouped_edd (practice), atc, sa, ga, ig, cpsat (60 s, 1 worker, warm start from practice),
proposed (building-block iterated greedy with type interleaving), ablation_no_interleave. Equal evaluation budget 20,000."""
import sys, json, time, numpy as np, pandas as pd
import s13_core as S, s13_cpsat as CP
split, ul, a, b, ns, out = sys.argv[1], [float(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
BUDGET = 20000
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
camps = json.load(open('../results/s13_split.json'))[split]
base_seed = 500 if split == 'dev' else 900
rows = []; t0 = time.time()
def metrics(I, seq):
    d = I.client_delays(seq); mw = np.bincount(I.client_b, weights=I.mw_b)
    return float(d.sum()), float((d / mw).max())
for u in ul:
    for p in range(a, b):
        mk = lambda: S.make_instance(np.random.default_rng(base_seed + p), camps, E, u)
        I0 = mk(); g = S.grouped_edd(I0); start = min([g, S.atc(I0)], key=I0.f); order0 = list(np.argsort(I0.due_b, kind='stable'))
        sols = {'fifo': [S.fifo(I0)], 'grouped_edd': [g], 'atc': [S.atc(I0)]}
        sq, v, st = CP.solve(mk(), 60.0, 1, g); sols['cpsat'] = [sq if sq is not None else g]
        for name, fn in [('sa', lambda I, r: S.sa(I, start, BUDGET, r)), ('ga', lambda I, r: S.ga(I, start, BUDGET, r)), ('ig', lambda I, r: S.ig(I, start, BUDGET, r)),
                         ('proposed', lambda I, r: S.bbig(I, order0, BUDGET, r)), ('ablation_no_interleave', lambda I, r: S.bbig(I, order0, BUDGET, r, use_interleave=False))]:
            sols[name] = [fn(mk(), np.random.default_rng(seed))[0] for seed in range(ns)]
        for name, ss in sols.items():
            for k, sq in enumerate(ss):
                tot, worst = metrics(I0, sq)
                rows.append(dict(split=split, u=u, inst=p, seed=k, method=name, jobs=len(I0.typ), buildings=len(I0.mw_b), mw_days_delay=tot, worst_client_delay_days=worst))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(split, u, p, f'{time.time() - t0:.0f}s', flush=True)
