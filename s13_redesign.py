"""Client-rational scheduler: the S13 building-block search with the practice schedule built in as the disagreement point.
Usage: python s13_redesign.py split u_list inst_from inst_to out.csv [chosen_variant]
split dev uses the development campuses (seeds 500+p) and runs both variants; split fresh uses the frozen fresh campuses
(seeds 1300+p), runs only the variant chosen on development data as 'proposed', its ablation without interleaving, and CP-SAT."""
import sys, json, time, numpy as np, pandas as pd
import s13_core as S

M_PEN = 10.0


class ClientRational(S.Instance):
    """variant 'ir': penalize each client's delay above its delay under practice; variant 'cap': penalize the worst
    client's days per MW above the practice value."""
    variant = 'ir'

    def setup_reference(self):
        self.mw_c = np.bincount(self.client_b, weights=self.mw_b)
        S.Instance.f(self, S.grouped_edd(self))
        self.ref_c = np.bincount(self.client_b, weights=np.maximum(self.ship - self.due_b, 0) * self.mw_b, minlength=len(self.mw_c))
        self.ref_worst = float((self.ref_c / self.mw_c).max()); self.evals = 0

    def f(self, seq):
        tot = S.Instance.f(self, seq)
        cd = np.bincount(self.client_b, weights=np.maximum(self.ship - self.due_b, 0) * self.mw_b, minlength=len(self.mw_c))
        if self.variant == 'ir':
            return tot + M_PEN * np.maximum(cd - self.ref_c, 0).sum()
        return tot + M_PEN * self.mw_b.sum() * max(0.0, (cd / self.mw_c).max() - self.ref_worst)


def rational(I0_factory, variant, budget, seed, use_interleave=True):
    I = I0_factory(); I.__class__ = ClientRational; I.variant = variant; I.setup_reference()
    return S.bbig(I, list(np.argsort(I.due_b, kind='stable')), budget, np.random.default_rng(seed), use_interleave=use_interleave)[0]


if __name__ == '__main__':
    split, ul, a, b, out = sys.argv[1], [float(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    BUDGET = 20000
    C = pd.read_csv('../data/campuses.csv')
    if split == 'dev':
        E = pd.read_csv('../data/building_events.csv'); camps = json.load(open('../results/s13_split.json'))['dev']; base = 500
    else:
        E = pd.read_csv('../data/building_events_fresh.csv'); camps = json.load(open('../results/s13_fresh_split.json'))['fresh']; base = 1300
    E = E.merge(C[['dc', 'it_mw_per_bld']], on='dc')
    rows = []; t0 = time.time()
    for u in ul:
        for p in range(a, b):
            mk = lambda: S.make_instance(np.random.default_rng(base + p), camps, E, u)
            I0 = mk(); g = S.grouped_edd(I0); start = min([g, S.atc(I0)], key=I0.f); order0 = list(np.argsort(I0.due_b, kind='stable'))
            NS = 1 if split == 'dev' else 3          # independent runs per search method (held-out protocol: 3)
            sols = {'fifo': [S.fifo(I0)], 'grouped_edd': [g], 'atc': [S.atc(I0)]}
            for k in range(NS):
                for name, fn in [('sa', lambda: S.sa(mk(), start, BUDGET, np.random.default_rng(k))[0]),
                                 ('ga', lambda: S.ga(mk(), start, BUDGET, np.random.default_rng(k))[0]),
                                 ('ig', lambda: S.ig(mk(), start, BUDGET, np.random.default_rng(k))[0]),
                                 ('efficiency_only', lambda: S.bbig(mk(), order0, BUDGET, np.random.default_rng(k))[0])]:
                    sols.setdefault(name, []).append(fn())
                if split == 'dev':
                    sols.setdefault('rational_ir', []).append(rational(mk, 'ir', BUDGET, k))
                    sols.setdefault('rational_cap', []).append(rational(mk, 'cap', BUDGET, k))
                else:
                    chosen = sys.argv[6]
                    sols.setdefault('proposed', []).append(rational(mk, chosen, BUDGET, k))
                    sols.setdefault('ablation_no_interleave', []).append(rational(mk, chosen, BUDGET, k, use_interleave=False))
            if split != 'dev':
                import s13_cpsat as CP
                sq, v, st = CP.solve(mk(), 60.0, 1, g); sols['cpsat'] = [sq if sq is not None else g]
            mw = np.bincount(I0.client_b, weights=I0.mw_b); ref = I0.client_delays(g)
            for name, seqs in sols.items():
                for k, sq in enumerate(seqs):
                    d = I0.client_delays(sq)
                    rows.append(dict(split=split, u=u, inst=p, seed=k, method=name, jobs=len(I0.typ), buildings=len(I0.mw_b), clients=len(mw),
                                     mw_days_delay=float(d.sum()), worst_client_delay_days=float((d / mw).max()),
                                     clients_worse_than_practice=int((d > ref + 1e-6).sum())))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(split, u, p, f'{time.time() - t0:.0f}s', flush=True)
