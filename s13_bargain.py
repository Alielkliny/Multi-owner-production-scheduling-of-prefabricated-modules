"""Client-balance selection on the trade-off front (planned stakeholder step). Plans: proposed scheduler run with
fairness weight lambda in {0, 0.25, 0.5, 1, 2, 4}. Selection rules: Nash bargaining (clients as players, practice schedule
as disagreement point, product of client delay reductions over individually rational plans), entropy-weighted TOPSIS on
(total delay, worst-client delay), efficiency only (lambda = 0) and max-min (lowest worst-client delay)."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import mcdm
F = pd.read_csv('../results/s13_fairness_front.csv')
ncl = len([c for c in F.columns if c.startswith('client')])
import s13_core as S
C_ = pd.read_csv('../data/campuses.csv'); E_ = pd.read_csv('../data/building_events.csv').merge(C_[['dc', 'it_mw_per_bld']], on='dc')
TEST = json.load(open('../results/s13_split.json'))['test']
MW = {p: np.bincount((I := S.make_instance(np.random.default_rng(900 + p), TEST, E_, 0.9)).client_b, weights=I.mw_b) for p in F.inst.unique()}
rows = []
for inst, g in F.groupby('inst'):
    g = g.reset_index(drop=True)
    cl = g[[f'client{c}' for c in range(ncl)]].values; ref = g[[f'ref{c}' for c in range(ncl)]].values[0]
    mw_share = None
    # practice reference metrics
    ref_total = ref.sum()
    # worst-client delay per MW is stored in 'worst' for plans; for the practice schedule recompute from client delays using the plans' MW ratio
    mw = MW[inst]; ref_worst = float((ref / mw).max())
    u = ref[None, :] - cl                                      # delay reduction per client vs practice
    ir = (u >= -1e-6).all(1)
    if ir.any():
        prod = np.where(ir, np.prod(np.maximum(u, 1e-6), axis=1), -np.inf); nash = int(np.argmax(prod))
    else:
        nash = int(np.argmax(u.min(1)))
    M = g[['total', 'worst']].values; dirs = np.array([-1, -1.0])
    Mp = M - M.min(0) + 1e-6
    w = mcdm.entropy_weights(Mp, dirs); topsis = int(np.argmax(mcdm.topsis(Mp, dirs, w)))
    sel = {'efficiency_only': int(np.argmin(g.lam.values)), 'max_min': int(np.argmin(g.worst.values)), 'entropy_topsis': topsis, 'nash_bargaining': nash}
    for k, i in sel.items():
        rows.append(dict(inst=inst, rule=k, lam=g.lam[i], total=g.total[i], worst=g.worst[i], ref_total=ref_total, ref_worst=ref_worst, clients_better_or_equal=int((u[i] >= -1e-6).sum()), clients=ncl,
                         individually_rational=bool(ir[i])))
R = pd.DataFrame(rows)
# practice worst-client delay per MW: recover from the lambda runs' instance (stored in ref columns as MW-days); per-MW worst needs client MW
R.to_csv('../results/s13_bargaining.csv', index=False)
S = R.groupby('rule').agg(total=('total', 'mean'), worst=('worst', 'mean'), ref_total=('ref_total', 'mean'), ref_worst=('ref_worst', 'mean'), all_clients_no_worse=('individually_rational', 'mean')).round(2)
S['total_reduction_vs_practice'] = 1 - R.groupby('rule').total.sum() / R.groupby('rule').ref_total.sum()
S['worst_reduction_vs_practice'] = 1 - R.groupby('rule').worst.sum() / R.groupby('rule').ref_worst.sum()
R['dominates_practice'] = (R.total <= R.ref_total + 1e-6) & (R.worst <= R.ref_worst + 1e-6)
S['share_dominating_practice'] = R.groupby('rule').dominates_practice.mean()
print(S.to_string()); print(R.groupby('rule').lam.value_counts().unstack(fill_value=0))
json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in S.to_dict('index').items()}, open('../results/s13_bargaining_summary.json', 'w'), indent=1)
