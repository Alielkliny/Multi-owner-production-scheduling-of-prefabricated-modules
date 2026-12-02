"""CP-SAT comparator for S13: cumulative stage resources (fabrication bays, integration bays, power and cooling test stands),
precedence across stages, building ship time and MW-weighted tardiness; changeovers are left to the shared decoder, which
evaluates the CP-SAT integration-start order. Warm-started with the practice schedule."""
import numpy as np
from ortools.sat.python import cp_model
import s13_core as S


def timings(I, seq):
    """Stage start times of a sequence under the decoder's dispatching (integer days; changeovers included)."""
    fab = np.zeros(I.nb_fab); integ = np.zeros(I.nb_int); last = -np.ones(I.nb_int, int); s0 = np.zeros(I.st_p); s1 = np.zeros(I.st_c)
    out = np.zeros((len(I.typ), 3))
    for j in seq:
        t = I.typ[j]; f = np.argmin(fab); out[j, 0] = fab[f]; e1 = fab[f] + S.PT[t, 0]; fab[f] = e1
        cand = [max(integ[k], e1) + (S.SETUP if (last[k] >= 0 and last[k] != t) else 0.0) for k in range(I.nb_int)]; k = int(np.argmin(cand))
        out[j, 1] = cand[k]; e2 = cand[k] + S.PT[t, 1]; integ[k] = e2; last[k] = t
        st = s0 if S.STAND[t] == 0 else s1; k = int(np.argmin(st)); out[j, 2] = max(st[k], e2); st[k] = out[j, 2] + S.PT[t, 2]
    return out


def solve(I, time_limit=60.0, workers=2, hint_seq=None, client_cap=None):
    m = cp_model.CpModel(); n = len(I.typ); P = S.PT[I.typ].astype(int)
    H = int(P.sum() + I.due_b.max() + 10)
    s = [[m.NewIntVar(0, H, f's{j}_{k}') for k in range(3)] for j in range(n)]
    iv = [[m.NewIntervalVar(s[j][k], int(P[j, k]), s[j][k] + int(P[j, k]), f'i{j}_{k}') for k in range(3)] for j in range(n)]
    for j in range(n):
        m.Add(s[j][1] >= s[j][0] + int(P[j, 0])); m.Add(s[j][2] >= s[j][1] + int(P[j, 1]))
    m.AddCumulative([iv[j][0] for j in range(n)], [1] * n, I.nb_fab)
    m.AddCumulative([iv[j][1] for j in range(n)], [1] * n, I.nb_int)
    pw = [j for j in range(n) if S.STAND[I.typ[j]] == 0]; cl = [j for j in range(n) if S.STAND[I.typ[j]] == 1]
    m.AddCumulative([iv[j][2] for j in pw], [1] * len(pw), I.st_p); m.AddCumulative([iv[j][2] for j in cl], [1] * len(cl), I.st_c)
    B = len(I.mw_b); C = [m.NewIntVar(0, H, f'C{b}') for b in range(B)]; T = [m.NewIntVar(0, H, f'T{b}') for b in range(B)]
    for j in range(n): m.Add(C[I.bld[j]] >= s[j][2] + int(P[j, 2]))
    for b in range(B): m.Add(T[b] >= C[b] - int(np.floor(I.due_b[b])))
    w = np.maximum(1, np.round(I.mw_b * 10)).astype(int)
    if client_cap is not None:   # worst-off client bound: delay per MW of every client at most client_cap days
        mw_c = np.bincount(I.client_b, weights=I.mw_b)
        for k in range(len(mw_c)):
            m.Add(sum(int(w[b]) * T[b] for b in range(B) if I.client_b[b] == k) <= int(np.floor(client_cap * mw_c[k] * 10 + 1e-6)))
    m.Minimize(sum(int(w[b]) * T[b] for b in range(B)))
    if hint_seq is not None:   # exact stage start times of the practice schedule as the warm start
        st = timings(I, hint_seq)
        for j in range(n):
            for k in range(3): m.AddHint(s[j][k], int(round(st[j, k])))
    sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = time_limit; sv.parameters.num_workers = workers
    st = sv.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE): return None, np.inf, sv.StatusName(st)
    starts = np.array([sv.Value(s[j][1]) for j in range(n)])
    seq = np.lexsort((I.typ, starts)).astype(np.int64)
    I.cp_objective = sv.ObjectiveValue() / 10.0; I.cp_bound = sv.BestObjectiveBound() / 10.0
    return seq, I.f(seq), sv.StatusName(st)
