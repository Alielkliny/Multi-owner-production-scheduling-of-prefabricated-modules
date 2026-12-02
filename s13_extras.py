"""S13 further analyses on the test split (run after the sealed comparison). Usage: python s13_extras.py <part>
parts: correctness, sensitivity, robustness, fairness, demo. Single process, below-normal priority."""
import sys, json, time, numpy as np, pandas as pd
import s13_core as S, s13_cpsat as CP
PART = sys.argv[1]
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
TEST = json.load(open('../results/s13_split.json'))['test']
B = 20000

def solve_all(mk, seed=0, methods=('grouped_edd', 'sa', 'proposed')):
    I0 = mk(); g = S.grouped_edd(I0); start = min([g, S.atc(I0)], key=I0.f); order0 = list(np.argsort(I0.due_b, kind='stable')); out = {}
    if 'grouped_edd' in methods: out['grouped_edd'] = g
    if 'sa' in methods: out['sa'] = S.sa(mk(), start, B, np.random.default_rng(seed))[0]
    if 'ig' in methods: out['ig'] = S.ig(mk(), start, B, np.random.default_rng(seed))[0]
    if 'proposed' in methods: out['proposed'] = S.bbig(mk(), order0, B, np.random.default_rng(seed))[0]
    return I0, out

if PART == 'correctness':
    rows = []
    # (a) hand calculation: one building, one module of each type, single bay per stage
    I = S.Instance(np.array([1, 2, 0]), np.array([0, 0, 0]), np.array([3.0]), np.array([20.0]), np.array([0]), 1.0)
    I.nb_fab = I.nb_int = I.st_p = I.st_c = 1
    seq = np.array([0, 1, 2]); v = I.f(seq)
    # power: fab 0-5, int 5-15, FAT stand P 15-18; cooling: fab 5-10, int 15+1-23 (changeover), FAT stand C 23-25; IT: fab 10-16, int 23+1-32, FAT stand P 32-34
    rows.append(dict(check='hand_calculation', expected_ship=34.0, decoder_ship=float(I.ship[0]), expected_delay=3.0 * (34 - 20), decoder_delay=v))
    # (b) small instances: CP-SAT with a long limit vs proposed
    for p in range(6):
        mk = lambda: S.make_instance(np.random.default_rng(2000 + p), TEST, E, 0.9, n_camp=1, mod_mw=12.0)
        I0, sol = solve_all(mk, methods=('grouped_edd', 'proposed'))
        sq, cv, st = CP.solve(mk(), 120.0, 2, sol['grouped_edd'])
        rows.append(dict(check='small_instance', inst=p, jobs=len(I0.typ), practice=I0.f(sol['grouped_edd']), proposed=I0.f(sol['proposed']), cpsat=cv, cpsat_status=st))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('../results/s13_correctness.csv', index=False); print(pd.DataFrame(rows).to_string())

if PART == 'sensitivity':
    rows = []
    base = dict(PT=S.PT.copy(), SETUP=S.SETUP)
    settings = [('base', {}), ('module_2MW', {'mod_mw': 2.0}), ('module_4MW', {'mod_mw': 4.0}), ('integration_-20%', {'pt_int': 0.8}), ('integration_+20%', {'pt_int': 1.2}),
                ('changeover_0d', {'setup': 0.0}), ('changeover_2d', {'setup': 2.0}), ('lead_180d', {'lead': 180}), ('lead_300d', {'lead': 300}),
                ('utilization_0.80', {'u': 0.80}), ('utilization_1.00', {'u': 1.00})]
    for name, kw in settings:
        S.PT[:] = base['PT']; S.SETUP = base['SETUP']
        if 'pt_int' in kw: S.PT[:, 1] = base['PT'][:, 1] * kw['pt_int']
        if 'setup' in kw: S.SETUP = kw['setup']
        for p in range(6):
            mk = lambda: S.make_instance(np.random.default_rng(900 + p), TEST, E, kw.get('u', 0.9), mod_mw=kw.get('mod_mw', 3.0), lead=kw.get('lead', 240))
            I0, sol = solve_all(mk)
            rows.append(dict(setting=name, inst=p, **{k: I0.f(v) for k, v in sol.items()}))
        print(name, pd.DataFrame(rows)[lambda d: d.setting == name][['grouped_edd', 'sa', 'proposed']].mean().round(1).to_dict(), flush=True)
    pd.DataFrame(rows).to_csv('../results/s13_sensitivity.csv', index=False)

if PART == 'robustness':
    rows = []; rng = np.random.default_rng(77)
    for p in range(10):
        mk = lambda: S.make_instance(np.random.default_rng(900 + p), TEST, E, 0.9)
        I0, sol = solve_all(mk, methods=('grouped_edd', 'sa', 'ig', 'proposed'))
        base_pt = I0.PT.copy(); res = {k: [] for k in sol}
        for r in range(100):
            I0.PT[:] = base_pt * rng.lognormal(-0.5 * np.log(1 + 0.15 ** 2), np.sqrt(np.log(1 + 0.15 ** 2)), base_pt.shape)
            for k, v in sol.items(): res[k].append(I0.f(v))
        I0.PT[:] = base_pt
        rows.append(dict(inst=p, **{f'{k}_mean': float(np.mean(v)) for k, v in res.items()}, **{f'{k}_p90': float(np.quantile(v, .9)) for k, v in res.items()}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('../results/s13_robustness.csv', index=False)

if PART == 'fairness':
    class FairInstance(S.Instance):
        lam = 0.0
        def f(self, seq):
            tot = super().f(seq)
            if self.lam == 0: return tot
            late = np.maximum(self.ship - self.due_b, 0) * self.mw_b; cd = np.bincount(self.client_b, weights=late); mw = np.bincount(self.client_b, weights=self.mw_b)
            return tot + self.lam * self.mw_b.sum() * (cd / mw).max()
    rows = []
    for p in range(9):
        I0 = S.make_instance(np.random.default_rng(900 + p), TEST, E, 0.9)
        ref = I0.client_delays(S.grouped_edd(I0))                         # disagreement point: practice schedule
        mw = np.bincount(I0.client_b, weights=I0.mw_b)
        for lam in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
            I = S.make_instance(np.random.default_rng(900 + p), TEST, E, 0.9); I.__class__ = FairInstance; I.lam = lam
            seq, _ = S.bbig(I, list(np.argsort(I.due_b, kind='stable')), B, np.random.default_rng(0))
            cd = I0.client_delays(seq)
            rows.append(dict(inst=p, lam=lam, total=float(cd.sum()), worst=float((cd / mw).max()), **{f'client{c}': float(cd[c]) for c in range(len(cd))},
                             **{f'ref{c}': float(ref[c]) for c in range(len(ref))}))
        print(p, flush=True)
    pd.DataFrame(rows).to_csv('../results/s13_fairness_front.csv', index=False)

if PART == 'demo':
    rng = np.random.default_rng(900)
    mk = lambda: S.make_instance(np.random.default_rng(900), TEST, E, 0.9)
    I0, sol = solve_all(mk, methods=('grouped_edd', 'proposed'))
    sel = np.random.default_rng(900).choice(TEST, 4, replace=False)
    recs = []
    for k, seq in sol.items():
        T = CP.timings(I0, seq)
        for j in range(len(I0.typ)):
            recs.append(dict(method=k, module=j, type=int(I0.typ[j]), building=int(I0.bld[j]), client=int(I0.client_b[I0.bld[j]]), fab=T[j, 0], integ=T[j, 1], fat=T[j, 2]))
    pd.DataFrame(recs).to_csv('../results/s13_demo_timings.csv', index=False)
    bl = pd.DataFrame(dict(building=range(len(I0.mw_b)), client=I0.client_b, campus=[sel[c] for c in I0.client_b], mw=I0.mw_b, due=I0.due_b))
    for k, seq in sol.items():
        I0.f(seq); bl[f'ship_{k}'] = I0.ship.copy()
    bl.to_csv('../results/s13_demo_buildings.csv', index=False); print(bl.to_string())
