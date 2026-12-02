"""Exhaustive check of the client-bounded search on small fresh order books: every building order and every per-building
release mode (type block or interleave) is scored by the bounded objective of Eq. (5), and the search result is compared
with the enumerated minimum. Same instances as the CP-SAT exact check (seeds 3300+p); books with at most 7 buildings."""
import json, itertools, numpy as np, pandas as pd
import s13_core as S
from s13_redesign import ClientRational, rational
C = pd.read_csv('../data/campuses.csv'); E = pd.read_csv('../data/building_events_fresh.csv').merge(C[['dc', 'it_mw_per_bld']], on='dc')
FRESH = json.load(open('../results/s13_fresh_split.json'))['fresh']
S.SETUP = 0.0
MAXB = 7


def exact_instance(p):
    I = S.make_instance(np.random.default_rng(3300 + p), FRESH, E, 0.9, n_camp=2, mod_mw=20.0, lead=60, site=0)
    I.due_b = np.floor(I.due_b); I.mw_b = np.round(I.mw_b, 1)
    return I


rows = []
for p in range(40):
    I = exact_instance(p); B = len(I.mw_b)
    if B > MAXB:
        continue
    I.__class__ = ClientRational; I.variant = 'cap'; I.setup_reference()
    best = np.inf
    for order in itertools.permutations(range(B)):
        for modes in itertools.product((0, 1), repeat=B):
            v = I.f(S.assemble(I, list(order), np.array(modes, np.int64)))
            if v < best: best = v
    sp = rational(lambda: exact_instance(p), 'cap', 5000, 0)
    Ie = exact_instance(p); Ie.__class__ = ClientRational; Ie.variant = 'cap'; Ie.setup_reference(); vs = Ie.f(sp)
    g = S.grouped_edd(Ie)
    rows.append(dict(inst=p, buildings=B, modules=len(I.typ), practice=float(S.Instance.f(Ie, g)), enumerated_min=float(best), proposed=float(vs),
                     plans=int(__import__("math").factorial(B) * 2 ** B)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('../results/s13_rd_enum.csv', index=False)
    if len(rows) == 12:
        break
