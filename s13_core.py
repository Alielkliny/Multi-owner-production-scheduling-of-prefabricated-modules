"""S13 core: instances, decoder and solvers for energization-driven production scheduling of prefabricated data center modules."""
import os, numpy as np, pandas as pd
from numba import njit
try:
    import psutil; psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

PT = np.array([[6, 8, 2], [5, 10, 3], [5, 7, 2]], np.float64)   # days: type (0 IT pod, 1 power skid, 2 cooling module) x stage
STAND = np.array([0, 0, 1], np.int64)                             # factory acceptance test stand used by each type
SETUP = 1.0                                                       # integration-bay changeover between module types, days


@njit(cache=True)
def decode(seq, typ, bld, mw_b, due_b, nb_fab, nb_int, st_p, st_c, ship, PT, SETUP):
    fab = np.zeros(nb_fab); integ = np.zeros(nb_int); last_t = -np.ones(nb_int, np.int64)
    s0 = np.zeros(st_p); s1 = np.zeros(st_c)
    for b in range(ship.shape[0]): ship[b] = 0.0
    for idx in range(seq.shape[0]):
        j = seq[idx]; t = typ[j]
        f = np.argmin(fab); e1 = fab[f] + PT[t, 0]; fab[f] = e1
        best = 0; bt = 1e18
        for k in range(nb_int):
            s = max(integ[k], e1) + (SETUP if (last_t[k] >= 0 and last_t[k] != t) else 0.0)
            if s < bt: bt = s; best = k
        e2 = bt + PT[t, 1]; integ[best] = e2; last_t[best] = t
        if STAND[t] == 0:
            k = np.argmin(s0); e3 = max(s0[k], e2) + PT[t, 2]; s0[k] = e3
        else:
            k = np.argmin(s1); e3 = max(s1[k], e2) + PT[t, 2]; s1[k] = e3
        if e3 > ship[bld[j]]: ship[bld[j]] = e3
    obj = 0.0
    for b in range(mw_b.shape[0]):
        if ship[b] > due_b[b]: obj += mw_b[b] * (ship[b] - due_b[b])
    return obj


class Instance:
    def __init__(self, typ, bld, mw_b, due_b, client_b, u):
        self.typ, self.bld, self.mw_b, self.due_b, self.client_b, self.u = typ, bld, mw_b, due_b, client_b, u
        H = max(due_b.max(), 30.0)
        w = [PT[typ, s].sum() for s in range(3)]
        self.nb_fab = max(1, int(np.ceil(w[0] / (u * H)))); self.nb_int = max(1, int(np.ceil(w[1] / (u * H))))
        self.st_p = max(1, int(np.ceil(PT[typ[STAND[typ] == 0], 2].sum() / (u * H))))
        self.st_c = max(1, int(np.ceil(PT[typ[STAND[typ] == 1], 2].sum() / (u * H))))
        self.ship = np.zeros(len(mw_b)); self.evals = 0; self.PT = PT.copy(); self.setup = float(SETUP)
        self.mods = [np.flatnonzero(bld == b) for b in range(len(mw_b))]

    def f(self, seq):
        self.evals += 1
        return decode(seq, self.typ, self.bld, self.mw_b, self.due_b, self.nb_fab, self.nb_int, self.st_p, self.st_c, self.ship, self.PT, self.setup)

    def client_delays(self, seq):
        self.f(seq); late = np.maximum(self.ship - self.due_b, 0) * self.mw_b
        return np.bincount(self.client_b, weights=late)


def make_instance(rng, camps, E, u, n_camp=4, mod_mw=3.0, lead=240, site=60):
    sel = rng.choice(camps, n_camp, replace=False); typ, bld, mw_b, due_b, cl = [], [], [], [], []; b = 0
    for ci, c in enumerate(sel):
        ev = E[E.dc == c].sort_values('k'); off = rng.uniform(0, 180)
        mwb = float(min(max(ev.it_mw_per_bld.iloc[0], 6.0), 60.0)); t0 = ev.months_from_start.iloc[0] * 30.44
        for _, r in ev.iterrows():
            due = off + (r.months_from_start * 30.44 - t0) + lead - site
            n = int(np.ceil(mwb / mod_mw))
            for t, k in [(0, n), (1, n + 1), (2, n + 1)]: typ += [t] * k; bld += [b] * k
            mw_b.append(mwb); due_b.append(due); cl.append(ci); b += 1
    return Instance(np.array(typ, np.int64), np.array(bld, np.int64), np.array(mw_b), np.array(due_b), np.array(cl, np.int64), u)


# ---------------------------------------------------------------- rules
def fifo(I):  # by client then building index (order of arrival)
    return np.lexsort((I.typ, I.bld, I.client_b[I.bld])).astype(np.int64)

def grouped_edd(I):
    return np.lexsort((I.typ, I.bld, I.due_b[I.bld])).astype(np.int64)

def atc(I, k=2.0):
    """Apparent tardiness cost at building level, modules released building by building."""
    p = np.array([PT[I.typ[m]].sum() for m in range(len(I.typ))]); pb = np.bincount(I.bld, weights=p) / max(I.nb_int, 1)
    order = []; t = 0.0; left = list(range(len(I.mw_b))); pbar = pb.mean()
    while left:
        sc = [I.mw_b[b] / pb[b] * np.exp(-max(I.due_b[b] - pb[b] - t, 0) / (k * pbar)) for b in left]
        b = left.pop(int(np.argmax(sc))); order.append(b); t += pb[b]
    return np.concatenate([I.mods[b][np.argsort(I.typ[I.mods[b]], kind='stable')] for b in order]).astype(np.int64)


# ---------------------------------------------------------------- generic metaheuristics on the module permutation
def sa(I, seq0, budget, rng):
    seq = seq0.copy(); cur = I.f(seq); best, bs = cur, seq.copy(); n = len(seq); T0 = max(cur, 1.0) * 0.002
    for it in range(budget):
        T = T0 * (1 - it / budget) + 1e-9; s2 = seq.copy(); a, b = rng.integers(n, size=2)
        if rng.random() < 0.5: s2[a], s2[b] = s2[b], s2[a]
        else: x = s2[a]; s2 = np.insert(np.delete(s2, a), b, x)
        v = I.f(s2)
        if v <= cur or rng.random() < np.exp(-(v - cur) / T): seq, cur = s2, v
        if v < best: best, bs = v, s2.copy()
    return bs, best

def ga(I, seq0, budget, rng, pop=40):
    n = len(seq0); P = [seq0.copy()] + [rng.permutation(seq0) if i % 2 else _perturb(seq0, rng, 30) for i in range(pop - 1)]
    F = [I.f(p) for p in P]; used = pop
    while used < budget:
        i, j = rng.integers(pop, size=2); a = P[i] if F[i] < F[j] else P[j]
        i, j = rng.integers(pop, size=2); b = P[i] if F[i] < F[j] else P[j]
        c = _ox(a, b, rng)
        if rng.random() < 0.3: c = _perturb(c, rng, 3)
        v = I.f(c); used += 1; w = int(np.argmax(F))
        if v < F[w]: P[w], F[w] = c, v
    k = int(np.argmin(F)); return P[k], F[k]

def _ox(a, b, rng):
    n = len(a); i, j = sorted(rng.integers(n, size=2)); child = -np.ones(n, np.int64); child[i:j] = a[i:j]
    s = set(a[i:j].tolist()); fill = [x for x in b if x not in s]; child[child < 0] = fill; return child

def _perturb(s, rng, k):
    s = s.copy()
    for _ in range(k):
        a, b = rng.integers(len(s), size=2); s[a], s[b] = s[b], s[a]
    return s

def ig(I, seq0, budget, rng, d=4, Tf=0.4):
    """Iterated greedy for flow shops (destruction-construction with acceptance), insertion positions sampled to fit the budget."""
    seq = seq0.copy(); cur = I.f(seq); best, bs = cur, seq.copy(); n = len(seq)
    while I.evals < budget:
        s = list(seq); rem = [s.pop(rng.integers(len(s))) for _ in range(d)]
        for x in rem:
            pos = rng.choice(len(s) + 1, size=min(12, len(s) + 1), replace=False); bv, bp = 1e18, 0
            for p in pos:
                t = np.array(s[:p] + [x] + s[p:], np.int64); v = I.f(t)
                if v < bv: bv, bp = v, p
            s.insert(bp, x)
        s = np.array(s, np.int64); v = I.f(s)
        if v < cur or rng.random() < np.exp(-(v - cur) / (Tf * max(cur, 1) * 0.01 + 1e-9)): seq, cur = s, v
        if v < best: best, bs = v, s.copy()
    return bs, best


# ---------------------------------------------------------------- proposed: building-block iterated greedy with type interleaving
def assemble(I, order, mode):
    out = []
    for b in order:
        m = I.mods[b]
        if mode[b] == 0:
            out.append(m[np.argsort(I.typ[m], kind='stable')])          # type-blocked
        else:
            groups = [list(m[I.typ[m] == t]) for t in (1, 2, 0)]        # interleave power, cooling, IT to balance test stands
            seq = []
            while any(groups):
                for g in groups:
                    if g: seq.append(g.pop(0))
            out.append(np.array(seq, np.int64))
    return np.concatenate(out).astype(np.int64)

def bbig(I, order0, budget, rng, d=3, use_blocks=True, use_interleave=True, polish=0.2):
    B = len(I.mw_b); order = list(order0); mode = np.zeros(B, np.int64)
    cur = I.f(assemble(I, order, mode)); best, bo, bm = cur, list(order), mode.copy()
    limit = int(budget * (1 - polish))
    while I.evals < limit:
        o = list(order); m = mode.copy()
        if use_blocks:
            rem = [o.pop(rng.integers(len(o))) for _ in range(min(d, len(o)))]
            for x in rem:
                bv, bp = 1e18, 0
                for p in range(len(o) + 1):
                    v = I.f(assemble(I, o[:p] + [x] + o[p:], m))
                    if v < bv: bv, bp = v, p
                o.insert(bp, x)
        if use_interleave:
            for x in rng.choice(B, size=min(2, B), replace=False):
                m2 = m.copy(); m2[x] = 1 - m2[x]
                if I.f(assemble(I, o, m2)) < I.f(assemble(I, o, m)): m = m2
        v = I.f(assemble(I, o, m))
        if v <= cur or rng.random() < 0.05: order, mode, cur = o, m, v
        if v < best: best, bo, bm = v, list(o), m.copy()
    seq = assemble(I, bo, bm)
    if budget - I.evals > 0:   # module-level polishing on the remaining budget
        s2, v2 = sa(I, seq, budget - I.evals, rng)
        if v2 < best: return s2, v2
    return seq, best
