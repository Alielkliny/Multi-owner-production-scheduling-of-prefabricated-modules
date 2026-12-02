"""Further analyses for the client-rational scheduler on the fresh campuses (run after the confirmation comparison).
Usage: python s13_rd_extras.py <part> <variant>   parts: correctness, sensitivity, robustness, demo. Below-normal priority."""
import sys, json, numpy as np, pandas as pd
import s13_core as S, s13_cpsat as CP
from s13_redesign import rational
PART, VAR = sys.argv[1], sys.argv[2]
C = pd.read_csv('../data/campuses.csv')
E = pd.read_csv('../data/building_events_fresh.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
FRESH = json.load(open('../results/s13_fresh_split.json'))['fresh']
B = 20000


def solve_all(mk, methods=('grouped_edd', 'sa', 'proposed')):
    I0 = mk(); g = S.grouped_edd(I0); start = min([g, S.atc(I0)], key=I0.f); out = {}
    if 'grouped_edd' in methods: out['grouped_edd'] = g
    if 'sa' in methods: out['sa'] = S.sa(mk(), start, B, np.random.default_rng(0))[0]
    if 'ig' in methods: out['ig'] = S.ig(mk(), start, B, np.random.default_rng(0))[0]
    if 'proposed' in methods: out['proposed'] = rational(mk, VAR, B, 0)
    return I0, out


def scores(I0, sol):
    mw = np.bincount(I0.client_b, weights=I0.mw_b); o = {}
    for k, v in sol.items():
        d = I0.client_delays(v); o[k] = float(d.sum()); o[f'{k}_worst'] = float((d / mw).max())
    return o


if PART == 'correctness':
    # exact check: two-campus books with 20 MW modules, a 60-day window, no site time and no changeover; due dates are made
    # integer and capacities rounded to 0.1 MW so the CP-SAT model (with the same worst-client bound) scores every schedule
    # exactly as the decoder does; CP-SAT certifies the bounded minimum
    S.SETUP = 0.0; rows = []

    def exact_instance(p):
        I = S.make_instance(np.random.default_rng(3300 + p), FRESH, E, 0.9, n_camp=2, mod_mw=20.0, lead=60, site=0)
        I.due_b = np.floor(I.due_b); I.mw_b = np.round(I.mw_b, 1)
        return I
    for p in range(12):
        mk = lambda: exact_instance(p)
        I0 = mk(); g = S.grouped_edd(I0); mw = np.bincount(I0.client_b, weights=I0.mw_b)
        cap = float((I0.client_delays(g) / mw).max())
        sp = rational(mk, VAR, 5000, 0); dp = I0.client_delays(sp)
        Ic = mk(); sq, vc, st = CP.solve(Ic, 120.0, 1, g, client_cap=cap)
        rows.append(dict(inst=p, modules=len(I0.typ), buildings=len(I0.mw_b), practice=I0.f(g), practice_worst=cap, proposed=float(dp.sum()),
                         proposed_worst=float((dp / mw).max()), cpsat_decoded=vc, cpsat_objective=getattr(Ic, 'cp_objective', np.nan),
                         cpsat_bound=getattr(Ic, 'cp_bound', np.nan), cpsat_status=st))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv('../results/s13_rd_correctness.csv', index=False)

if PART == 'sensitivity':
    rows = []; base = dict(PT=S.PT.copy(), SETUP=S.SETUP)
    settings = [('base', {}), ('module_2MW', {'mod_mw': 2.0}), ('module_4MW', {'mod_mw': 4.0}), ('integration_-20%', {'pt_int': 0.8}), ('integration_+20%', {'pt_int': 1.2}),
                ('changeover_0d', {'setup': 0.0}), ('changeover_2d', {'setup': 2.0}), ('lead_180d', {'lead': 180}), ('lead_300d', {'lead': 300}),
                ('utilization_0.80', {'u': 0.80}), ('utilization_1.00', {'u': 1.00})]
    for name, kw in settings:
        S.PT[:] = base['PT']; S.SETUP = base['SETUP']
        if 'pt_int' in kw: S.PT[:, 1] = base['PT'][:, 1] * kw['pt_int']
        if 'setup' in kw: S.SETUP = kw['setup']
        for p in range(6):
            mk = lambda: S.make_instance(np.random.default_rng(1300 + p), FRESH, E, kw.get('u', 0.9), mod_mw=kw.get('mod_mw', 3.0), lead=kw.get('lead', 240))
            I0, sol = solve_all(mk)
            rows.append(dict(setting=name, inst=p, **scores(I0, sol)))
        print(name, pd.DataFrame(rows)[lambda d: d.setting == name][['grouped_edd', 'sa', 'proposed']].mean().round(1).to_dict(), flush=True)
        pd.DataFrame(rows).to_csv('../results/s13_rd_sensitivity.csv', index=False)

if PART == 'robustness':
    rows = []; rng = np.random.default_rng(77)
    for p in range(10):
        mk = lambda: S.make_instance(np.random.default_rng(1300 + p), FRESH, E, 0.9)
        I0, sol = solve_all(mk, methods=('grouped_edd', 'sa', 'ig', 'proposed'))
        base_pt = I0.PT.copy(); res = {k: [] for k in sol}
        for r in range(100):
            I0.PT[:] = base_pt * rng.lognormal(-0.5 * np.log(1 + 0.15 ** 2), np.sqrt(np.log(1 + 0.15 ** 2)), base_pt.shape)
            for k, v in sol.items(): res[k].append(I0.f(v))
        I0.PT[:] = base_pt
        rows.append(dict(inst=p, **{f'{k}_mean': float(np.mean(v)) for k, v in res.items()}, **{f'{k}_p90': float(np.quantile(v, .9)) for k, v in res.items()}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('../results/s13_rd_robustness.csv', index=False)

if PART == 'demo':
    # worked example: the fresh order book at 90% utilization on which the bound changed the worst-off client delay most
    # (largest efficiency-only minus proposed worst-client delay in s13_rd_fresh_090.csv, seed 0); pass its index as argv[3]
    P_DEMO = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    mk = lambda: S.make_instance(np.random.default_rng(1300 + P_DEMO), FRESH, E, 0.9)
    I0, sol = solve_all(mk, methods=('grouped_edd', 'proposed'))
    sol['efficiency_only'] = S.bbig(mk(), list(np.argsort(I0.due_b, kind='stable')), B, np.random.default_rng(0))[0]
    sel = np.random.default_rng(1300 + P_DEMO).choice(FRESH, 4, replace=False)
    recs = []
    for k, seq in sol.items():
        T = CP.timings(I0, seq)
        for j in range(len(I0.typ)):
            recs.append(dict(method=k, module=j, type=int(I0.typ[j]), building=int(I0.bld[j]), client=int(I0.client_b[I0.bld[j]]), fab=T[j, 0], integ=T[j, 1], fat=T[j, 2]))
    pd.DataFrame(recs).to_csv('../results/s13_rd_demo_timings.csv', index=False)
    bl = pd.DataFrame(dict(building=range(len(I0.mw_b)), client=I0.client_b, campus=[sel[c] for c in I0.client_b], mw=I0.mw_b, due=I0.due_b))
    for k, seq in sol.items():
        I0.f(seq); bl[f'ship_{k}'] = I0.ship.copy()
    bl.to_csv('../results/s13_rd_demo_buildings.csv', index=False); print(bl.to_string())
