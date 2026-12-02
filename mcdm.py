"""Practice multi-criteria site scoring: entropy, CRITIC and game-theory combined weights with TOPSIS."""
import numpy as np

# criterion -> direction (+1 benefit, -1 cost); the criteria set used in data center site-selection practice
CRITERIA = {'log_pop': 1, 'pop_growth5': 1, 'log_pop_100km': 1, 'log_fac_100km': 1, 'log_est_dc_host': 1, 'mepcon_per_1k': 1,
            'gen_cap_100km_MW': 1, 'max_kv_50km': 1, 'price_ind_c_kwh': -1, 'grid_co2_lb_mwh': -1, 'nri_risk': -1,
            'water_stress': -1, 'tmean_F': -1}


def _norm(M, dirs):
    lo, hi = M.min(0), M.max(0)
    Z = (M - lo) / np.where(hi > lo, hi - lo, 1)
    return np.where(dirs > 0, Z, 1 - Z)


def entropy_weights(M, dirs):
    Z = _norm(M, dirs) + 1e-12
    P = Z / Z.sum(0)
    E = -(P * np.log(P)).sum(0) / np.log(len(M))
    d = 1 - E
    return d / d.sum()


def critic_weights(M, dirs):
    Z = _norm(M, dirs)
    sd = Z.std(0)
    R = np.corrcoef(Z, rowvar=False)
    c = sd * (1 - R).sum(0)
    return c / c.sum()


def game_theory_combine(ws):
    """Combination weighting by the cooperative game model: find a minimising ||sum_k a_k w_k - w_j|| for all j."""
    W = np.array(ws)
    A = W @ W.T
    b = np.diag(A)
    a = np.linalg.solve(A, b)
    a = np.abs(a) / np.abs(a).sum()
    w = a @ W
    return w / w.sum()


def topsis(M, dirs, w):
    V = M / np.sqrt((M ** 2).sum(0) + 1e-12) * w
    best = np.where(dirs > 0, V.max(0), V.min(0)); worst = np.where(dirs > 0, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1)); dn = np.sqrt(((V - worst) ** 2).sum(1))
    return dn / (dp + dn + 1e-12)


def score(Xdf_eval, method='entropy'):
    cols = list(CRITERIA); dirs = np.array([CRITERIA[c] for c in cols], float)
    M = Xdf_eval[cols].values.astype(float)
    M = M - M.min(0) + 1e-6  # TOPSIS vector normalisation needs non-negative values
    if method == 'entropy': w = entropy_weights(M, dirs)
    elif method == 'critic': w = critic_weights(M, dirs)
    elif method == 'equal': w = np.ones(len(cols)) / len(cols)
    else: w = game_theory_combine([entropy_weights(M, dirs), critic_weights(M, dirs)])
    return topsis(M, dirs, w), dict(zip(cols, w))
