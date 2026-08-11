# An-approach-to-certify-AI-computation
import time
import itertools
import numpy as np
import scipy.optimize as opt
from enum import Enum, auto
from typing import Dict, List, Tuple, Set, Optional, NamedTuple
from dataclasses import dataclass, field

# ==============================================================================
# ENUMS AND CORE DATA STRUCTURES
# ==============================================================================

class CandidateStatus(Enum):
    UNSAT_SUPPORT = auto()
    NONEXTENDABLE = auto()
    EXTENDABLE = auto()
    QP_FAILURE = auto()
    LP_FAILURE = auto()

class QPStatus(Enum):
    SOLVED = auto()
    NUMERICAL_FAILURE = auto()

class RelaxationStatus(Enum):
    FEASIBLE = auto()
    INFEASIBLE = auto()
    NUMERICAL_FAILURE = auto()

class PolicyName(Enum):
    STATIC = "P_static"
    EXHAUSTIVE = "P_exhaustive"
    ADAPTIVE_RHO = "P_rho"
    ADAPTIVE_SCORE = "P_score"
    ADAPTIVE_FIRST_OBSTRUCTION = "P_first_obstruction"
    ADAPTIVE_GREEDY = "P_greedy"

class OutcomeType(Enum):
    EXACT_CERTIFIED = auto()
    UNSAT_CERTIFIED = auto()
    NO_OBSTRUCTION = auto()
    HORIZON_EXHAUSTED = auto()
    BUDGET_EXHAUSTED = auto()
    NUMERICAL_ABSTAIN = auto()

@dataclass
class QPResult:
    status: QPStatus
    rho: float
    primal_simplex_error: float
    min_coordinate: float
    iterations: int

@dataclass
class TraceRecord:
    policy: PolicyName
    c_state: float
    c_raw: float
    c_interface_state: float
    c_interface_raw: float
    n_lifts: int
    n_qp: int
    t_qp: float
    t_relax: float
    max_width: int
    outcome: OutcomeType
    certified: bool

class CandidateEvaluation(NamedTuple):
    candidate: Tuple[int, ...]
    status: CandidateStatus
    residual_rho: float
    cost_delta: float
    admissible_support: Set[Tuple[int, ...]]

@dataclass
class TopologyCertificate:
    exact: bool
    certifying_bags: List[Tuple[int, ...]] = field(default_factory=list)
    tree_edges: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = field(default_factory=list)

# ==============================================================================
# CSP AND CLUSTER SYSTEM CORE
# ==============================================================================

@dataclass
class Constraint:
    scope: Tuple[int, ...]
    allowed_tuples: Set[Tuple[int, ...]]

    def __post_init__(self):
        original_scope = tuple(self.scope)
        sorted_scope = tuple(sorted(original_scope))
        if sorted_scope != original_scope:
            perm = np.argsort(original_scope)
            permuted_tuples = {tuple(t[i] for i in perm) for t in self.allowed_tuples}
            self.scope = sorted_scope
            self.allowed_tuples = permuted_tuples
        else:
            self.scope = original_scope

class CSPInstance:
    def __init__(self, num_vars: int, domain_sizes: List[int], constraints: List[Constraint]):
        self.n = num_vars
        self.domains = domain_sizes
        self.constraints = constraints
        self._supp_cache: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}

    def compile_support(self, cluster: Tuple[int, ...]) -> Set[Tuple[int, ...]]:
        cluster = tuple(sorted(cluster))
        if any(v < 0 or v >= self.n for v in cluster):
            raise IndexError(f"cluster {cluster} references variable outside 0..{self.n-1}")
        if cluster in self._supp_cache:
            return self._supp_cache[cluster]
        relevant_constraints = [c for c in self.constraints if set(c.scope).issubset(set(cluster))]
        shape = tuple(self.domains[v] for v in cluster)
        valid_tuples = set()
        for idx in np.ndindex(shape):
            satisfies = True
            for c in relevant_constraints:
                sub_tuple = tuple(idx[cluster.index(v)] for v in c.scope)
                if sub_tuple not in c.allowed_tuples:
                    satisfies = False
                    break
            if satisfies:
                valid_tuples.add(idx)
        self._supp_cache[cluster] = valid_tuples
        return valid_tuples

class ClusterSystem:
    def __init__(self, csp: CSPInstance, initial_clusters: List[Tuple[int, ...]]):
        self.csp = csp
        self.clusters = sorted(set(tuple(sorted(c)) for c in initial_clusters))
        self.tree_edges = []
        self._rebuild_closure()

    def _rebuild_closure(self):
        closure = set(self.clusters)
        added = True
        while added:
            new_clusters = set()
            for c1 in closure:
                for c2 in closure:
                    inter = tuple(sorted(set(c1).intersection(c2)))
                    if inter and inter not in closure:
                        new_clusters.add(inter)
            if not new_clusters:
                added = False
            else:
                closure.update(new_clusters)
        self.closure = sorted(closure, key=lambda x: (len(x), x))

    def get_maximal_bags(self):
        return sorted({c for c in self.clusters if not any(set(c) < set(o) for o in self.clusters)})

    def c_raw(self):
        return sum(float(np.prod([self.csp.domains[v] for v in c])) for c in self.closure)

    def c_state(self):
        return sum(float(len(self.csp.compile_support(c))) for c in self.closure)

    def _get_unique_separators(self):
        max_bags = self.get_maximal_bags()
        seps = set()
        for i in range(len(max_bags)):
            for j in range(i + 1, len(max_bags)):
                inter = tuple(sorted(set(max_bags[i]).intersection(max_bags[j])))
                if inter:
                    seps.add(inter)
        return seps

    def c_interface_state(self):
        return sum(float(len(self.csp.compile_support(s))) for s in self._get_unique_separators())

    def c_interface_raw(self):
        return sum(float(np.prod([self.csp.domains[v] for v in s])) for s in self._get_unique_separators())

    def max_width(self):
        return max((len(c) for c in self.closure), default=1) - 1

    def clone_with_addition(self, candidate):
        return ClusterSystem(self.csp, list(set(self.clusters).union({tuple(sorted(candidate))})))

    def predict_delta_c_state(self, candidate):
        return self.clone_with_addition(candidate).c_state() - self.c_state()

# ==============================================================================
# TOPOLOGY AND SUBSYSTEM CERTIFICATION
# ==============================================================================

def _verify_subsystem_rip_and_edges(csp, subsystem_bags):
    if not subsystem_bags:
        return False, []
    for c in csp.constraints:
        if not any(set(c.scope).issubset(b) for b in subsystem_bags):
            return False, []
    # Every variable must occur in at least one bag (Phase X global coverage)
    for v in range(csp.n):
        if not any(v in b for b in subsystem_bags):
            return False, []
    if len(subsystem_bags) == 1:
        return True, []
    edges = []
    for i in range(len(subsystem_bags)):
        for j in range(i + 1, len(subsystem_bags)):
            inter = set(subsystem_bags[i]).intersection(subsystem_bags[j])
            if inter:
                edges.append((len(inter), i, j))
    edges.sort(reverse=True, key=lambda x: x[0])
    parent = list(range(len(subsystem_bags)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri == rj:
            return False
        parent[ri] = rj
        return True

    tree_edges = []
    for _, u, v in edges:
        if union(u, v):
            tree_edges.append((subsystem_bags[u], subsystem_bags[v]))
    adj = {b: [] for b in subsystem_bags}
    for b1, b2 in tree_edges:
        adj[b1].append(b2)
        adj[b2].append(b1)
    for v in range(csp.n):
        vb = [b for b in subsystem_bags if v in b]
        if not vb:
            return False, []
        vis = {vb[0]}
        q = [vb[0]]
        while q:
            cur = q.pop(0)
            for nb in adj[cur]:
                if v in nb and nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        if len(vis) != len(vb):
            return False, []
    return True, tree_edges

def certify_current_topology(csp, system):
    maximal = system.get_maximal_bags()
    for k in range(1, len(maximal) + 1):
        for sub in itertools.combinations(maximal, k):
            valid, edges = _verify_subsystem_rip_and_edges(csp, list(sub))
            if valid:
                return TopologyCertificate(True, list(sub), edges)
    return TopologyCertificate(False)

# ==============================================================================
# LP / QP SOLVERS AND RELAXATIONS
# ==============================================================================

def check_interface_discrepancy_invariant(beliefs, csp, tolerance=1e-5):
    max_eta = 0.0
    clusters = list(beliefs)
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            c1, c2 = clusters[i], clusters[j]
            inter = tuple(sorted(set(c1).intersection(c2)))
            if not inter:
                continue
            q1, q2 = beliefs[c1], beliefs[c2]
            a1 = tuple(k for k, v in enumerate(c1) if v not in inter)
            a2 = tuple(k for k, v in enumerate(c2) if v not in inter)
            m1 = np.sum(q1, axis=a1) if a1 else q1
            m2 = np.sum(q2, axis=a2) if a2 else q2
            max_eta = max(max_eta, float(np.linalg.norm(m1 - m2)))
    return max_eta

def extract_canonical_interfaces(candidate, beliefs):
    cand = tuple(sorted(candidate))
    out = {}
    for c in sorted(beliefs, key=lambda x: (len(x), x)):
        inter = tuple(sorted(set(cand).intersection(c)))
        if inter and inter not in out:
            qc = beliefs[c]
            axes = tuple(i for i, v in enumerate(c) if v not in inter)
            out[inter] = np.sum(qc, axis=axes) if axes else qc
    return out

def solve_candidate_lp_extendibility(candidate, beliefs, csp):
    cand = tuple(sorted(candidate))
    supp = sorted(csp.compile_support(cand))
    if not supp:
        return CandidateStatus.UNSAT_SUPPORT, None
    interfaces = extract_canonical_interfaces(cand, beliefs)
    if not interfaces:
        return CandidateStatus.EXTENDABLE, np.ones(len(supp)) / len(supp)
    rows = []
    rhs = []
    for inter, target in interfaces.items():
        ilist = sorted(csp.compile_support(inter))
        inds = [cand.index(v) for v in inter]
        for si in ilist:
            row = np.array([1.0 if tuple(sc[i] for i in inds) == si else 0.0 for sc in supp])
            rows.append(row)
            rhs.append(target[si])
    rows.append(np.ones(len(supp)))
    rhs.append(1.0)
    res = opt.linprog(np.zeros(len(supp)), A_eq=np.array(rows), b_eq=np.array(rhs), bounds=(0, 1), method='highs')
    if res.status == 0:
        return CandidateStatus.EXTENDABLE, res.x
    if res.status == 2:
        return CandidateStatus.NONEXTENDABLE, None
    return CandidateStatus.LP_FAILURE, None

def compute_candidate_qp_residual(candidate, beliefs, csp, tolerance=1e-5):
    cand = tuple(sorted(candidate))
    supp = sorted(csp.compile_support(cand))
    if not supp:
        return QPResult(QPStatus.NUMERICAL_FAILURE, float('inf'), 0, 0, 0)
    interfaces = extract_canonical_interfaces(cand, beliefs)
    if not interfaces:
        return QPResult(QPStatus.SOLVED, 0, 0, 0, 0)
    mats = []
    for inter, target in interfaces.items():
        ilist = sorted(csp.compile_support(inter))
        inds = [cand.index(v) for v in inter]
        M = np.zeros((len(ilist), len(supp)))
        tv = np.zeros(len(ilist))
        for r, si in enumerate(ilist):
            tv[r] = target[si]
            for col, sc in enumerate(supp):
                if tuple(sc[i] for i in inds) == si:
                    M[r, col] = 1
        mats.append((M, tv))

    def obj(x):
        return sum(np.sum((M @ x - t) ** 2) for M, t in mats)

    res = opt.minimize(
        obj,
        np.ones(len(supp)) / len(supp),
        bounds=[(0, 1)] * len(supp),
        constraints=[{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}],
        method='SLSQP'
    )
    if not res.success:
        return QPResult(QPStatus.NUMERICAL_FAILURE, float('nan'), float('nan'), float('nan'), res.nit)
    se = abs(np.sum(res.x) - 1)
    mc = float(np.min(res.x))
    if se > tolerance or mc < -tolerance:
        return QPResult(QPStatus.NUMERICAL_FAILURE, float('nan'), se, mc, res.nit)
    return QPResult(QPStatus.SOLVED, float(res.fun), se, mc, res.nit)

def solve_local_consistency_relaxation(system, objective_weights=None):
    t0 = time.time()
    csp = system.csp
    clusters = system.closure
    var_map = {}
    idx = 0
    for c in clusters:
        supp = sorted(csp.compile_support(c))
        if not supp:
            return {}, time.time() - t0, RelaxationStatus.INFEASIBLE
        var_map[c] = (idx, len(supp), supp)
        idx += len(supp)
    if idx == 0:
        return {}, time.time() - t0, RelaxationStatus.INFEASIBLE
    rows = []
    rhs = []
    for c in clusters:
        off, n, _ = var_map[c]
        row = np.zeros(idx)
        row[off:off + n] = 1
        rows.append(row)
        rhs.append(1)
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            c1, c2 = clusters[i], clusters[j]
            inter = tuple(sorted(set(c1).intersection(c2)))
            if not inter:
                continue
            isupp = sorted(csp.compile_support(inter))
            o1, _, s1 = var_map[c1]
            o2, _, s2 = var_map[c2]
            p1 = [c1.index(v) for v in inter]
            p2 = [c2.index(v) for v in inter]
            for si in isupp:
                row = np.zeros(idx)
                for k, x in enumerate(s1):
                    if tuple(x[p] for p in p1) == si:
                        row[o1 + k] = 1
                for k, x in enumerate(s2):
                    if tuple(x[p] for p in p2) == si:
                        row[o2 + k] -= 1
                rows.append(row)
                rhs.append(0)
    obj = np.zeros(idx)
    if objective_weights:
        for c, w in objective_weights.items():
            if c in var_map:
                off, _, supp = var_map[c]
                for k, s in enumerate(supp):
                    obj[off + k] = w[s]
    res = opt.linprog(obj, A_eq=np.array(rows), b_eq=np.array(rhs), bounds=(0, 1), method='highs')
    dt = time.time() - t0
    if res.status == 2:
        return {}, dt, RelaxationStatus.INFEASIBLE
    if res.status != 0:
        return {}, dt, RelaxationStatus.NUMERICAL_FAILURE
    beliefs = {}
    for c in clusters:
        off, n, supp = var_map[c]
        shape = tuple(csp.domains[v] for v in c)
        q = np.zeros(shape)
        for val, st in zip(res.x[off:off + n], supp):
            q[st] = val
        beliefs[c] = q
    return beliefs, dt, RelaxationStatus.FEASIBLE

def construct_certified_junction_tree(csp):
    adj = {i: set() for i in range(csp.n)}
    for c in csp.constraints:
        for a in c.scope:
            for b in c.scope:
                if a != b:
                    adj[a].add(b)
    rem = set(range(csp.n))
    cliques = []
    while rem:
        best = None
        score = None
        for v in sorted(rem):
            nbr = sorted(adj[v] & rem)
            fill = sum(1 for i in range(len(nbr)) for j in range(i + 1, len(nbr)) if nbr[j] not in adj[nbr[i]])
            key = (fill, v)
            if score is None or key < score:
                score = key
                best = v
        nbr = adj[best] & rem
        cliques.append(tuple(sorted(nbr | {best})))
        nl = list(nbr)
        for i in range(len(nl)):
            for j in range(i + 1, len(nl)):
                adj[nl[i]].add(nl[j])
                adj[nl[j]].add(nl[i])
        rem.remove(best)
    ns = []
    for c in cliques:
        if not any(set(c).issubset(o) for o in cliques if c != o) and c not in ns:
            ns.append(c)
    system = ClusterSystem(csp, ns)
    cert = certify_current_topology(csp, system)
    system.tree_edges = cert.tree_edges
    return system, cert.exact

def make_trace(system, policy, n_lifts, n_qp, t_qp, t_relax, outcome, certified):
    return TraceRecord(
        policy, system.c_state(), system.c_raw(), system.c_interface_state(), system.c_interface_raw(),
        n_lifts, n_qp, t_qp, t_relax, system.max_width(), outcome, certified
    )

# ==============================================================================
# POLICY HARNESS
# ==============================================================================

def execute_policy_harness(csp, policy, candidate_horizon, max_lifts=10, eta_tolerance=1e-5):
    if policy == PolicyName.STATIC:
        system, sc = construct_certified_junction_tree(csp)
        beliefs, tr, rs = solve_local_consistency_relaxation(system)
        if rs == RelaxationStatus.FEASIBLE:
            if check_interface_discrepancy_invariant(beliefs, csp) > eta_tolerance:
                return system, make_trace(system, policy, 0, 0, 0, tr, OutcomeType.NUMERICAL_ABSTAIN, False)
            return system, make_trace(system, policy, 0, 0, 0, tr, OutcomeType.EXACT_CERTIFIED if sc else OutcomeType.NO_OBSTRUCTION, sc)
        if rs == RelaxationStatus.INFEASIBLE:
            return system, make_trace(system, policy, 0, 0, 0, tr, OutcomeType.UNSAT_CERTIFIED, True)
        return system, make_trace(system, policy, 0, 0, 0, tr, OutcomeType.NUMERICAL_ABSTAIN, False)

    base = [c.scope for c in csp.constraints if len(c.scope) >= 2]
    # Ensure unconstrained variables still occur in topology as singleton bags
    covered = set(itertools.chain.from_iterable(base))
    base += [(i,) for i in range(csp.n) if i not in covered]
    if not base:
        base = [(i,) for i in range(csp.n)]

    system = ClusterSystem(csp, base)
    nl = nq = 0
    tq = tr = 0.0
    cands = list(candidate_horizon)

    while nl < max_lifts:
        beliefs, dt, rs = solve_local_consistency_relaxation(system)
        tr += dt
        if rs == RelaxationStatus.INFEASIBLE:
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.UNSAT_CERTIFIED, True)
        if rs == RelaxationStatus.NUMERICAL_FAILURE:
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.NUMERICAL_ABSTAIN, False)
        if check_interface_discrepancy_invariant(beliefs, csp) > eta_tolerance:
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.NUMERICAL_ABSTAIN, False)

        cert = certify_current_topology(csp, system)
        if cert.exact:
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.EXACT_CERTIFIED, True)
        if not cands:
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.HORIZON_EXHAUSTED, False)

        evals = []
        fails = []
        for cand in cands:
            t = time.time()
            ls, _ = solve_candidate_lp_extendibility(cand, beliefs, csp)
            rho = 0.0
            st = ls
            if ls == CandidateStatus.NONEXTENDABLE:
                qr = compute_candidate_qp_residual(cand, beliefs, csp)
                nq += 1
                if qr.status == QPStatus.SOLVED:
                    rho = qr.rho
                else:
                    st = CandidateStatus.QP_FAILURE
            tq += time.time() - t
            e = CandidateEvaluation(cand, st, rho, system.predict_delta_c_state(cand), csp.compile_support(cand))
            (fails if st in {CandidateStatus.LP_FAILURE, CandidateStatus.QP_FAILURE} else evals).append(e)

        if any(e.status == CandidateStatus.UNSAT_SUPPORT for e in evals):
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.UNSAT_CERTIFIED, True)
        if fails and not evals:
            return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.NUMERICAL_ABSTAIN, False)

        if policy == PolicyName.EXHAUSTIVE:
            # Canonical structural ordering: smaller scopes first, then lexicographic
            cand = min(cands, key=lambda x: (len(x), x))
            sel = next(
                (e for e in evals if e.candidate == cand),
                CandidateEvaluation(cand, CandidateStatus.EXTENDABLE, 0.0, system.predict_delta_c_state(cand), csp.compile_support(cand))
            )
        else:
            obs = [e for e in evals if e.status == CandidateStatus.NONEXTENDABLE]
            if not obs:
                return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.NO_OBSTRUCTION, False)
            if policy == PolicyName.ADAPTIVE_RHO:
                sel = max(obs, key=lambda e: e.residual_rho)
            elif policy == PolicyName.ADAPTIVE_SCORE:
                sel = max(obs, key=lambda e: e.residual_rho / max(e.cost_delta, 1e-6))
            elif policy == PolicyName.ADAPTIVE_FIRST_OBSTRUCTION:
                sel = obs[0]
            else:
                sel = min(obs, key=lambda e: e.cost_delta)

        system = system.clone_with_addition(sel.candidate)
        cands.remove(sel.candidate)
        nl += 1

    return system, make_trace(system, policy, nl, nq, tq, tr, OutcomeType.BUDGET_EXHAUSTED, False)

# ==============================================================================
# VERIFICATION SUITE
# ==============================================================================

def execute_v10_freeze_gate_verification():
    global solve_candidate_lp_extendibility, compute_candidate_qp_residual

    print("=" * 80)
    print("PHASE XI V1.0-RC3 CLEAN-PROCESS FREEZE GATE VERIFICATION SUITE")
    print("=" * 80)

    allowed_neq = {p for p in itertools.product(range(3), repeat=2) if p[0] != p[1]}
    csp_cycle = CSPInstance(
        3, [3, 3, 3],
        [Constraint((0, 1), allowed_neq), Constraint((1, 2), allowed_neq), Constraint((0, 2), allowed_neq)]
    )

    assert len(csp_cycle.compile_support((0, 1, 2))) == 6
    print("[PASS] Gate 1")

    sys_pre = ClusterSystem(csp_cycle, [(0, 1), (1, 2), (0, 2)])
    sep_weights = {p: -1.0 * np.eye(3)[::-1] for p in [(0, 1), (1, 2), (0, 2)]}
    q_pre, _, rs = solve_local_consistency_relaxation(sys_pre, sep_weights)
    assert rs == RelaxationStatus.FEASIBLE

    qr = compute_candidate_qp_residual((0, 1, 2), q_pre, csp_cycle)
    assert qr.status == QPStatus.SOLVED
    assert 0.0 < qr.rho < float('inf'), qr.rho

    q_post, _, post = solve_local_consistency_relaxation(sys_pre.clone_with_addition((0, 1, 2)))
    assert post == RelaxationStatus.FEASIBLE
    disp = sum(np.linalg.norm(q_post[p] - q_pre[p]) for p in [(0, 1), (1, 2), (0, 2)])
    assert disp > 1
    print(f"[PASS] Gate 2 rho={qr.rho:.6f} disp={disp:.6f}")

    _, tr = execute_policy_harness(csp_cycle, PolicyName.ADAPTIVE_RHO, [(0, 1, 2)])
    assert tr.outcome == OutcomeType.EXACT_CERTIFIED and tr.certified
    print("[PASS] Gate 3")

    # Gate 4: Fixed 4-variable fixture using fractional cycle beliefs on (0,1,2) + uniform on variable 3
    csp_g4 = CSPInstance(
        4, [3, 3, 3, 3],
        [Constraint((0, 1), allowed_neq), Constraint((1, 2), allowed_neq), Constraint((0, 2), allowed_neq)]
    )
    beliefs_g4 = {(0, 1): q_pre[(0, 1)], (1, 2): q_pre[(1, 2)], (0, 2): q_pre[(0, 2)], (3,): np.ones(3) / 3}
    lp0, _ = solve_candidate_lp_extendibility((0, 3), beliefs_g4, csp_g4)
    lp1, _ = solve_candidate_lp_extendibility((0, 1, 2), beliefs_g4, csp_g4)
    print("Gate4 statuses", lp0, lp1)
    assert lp0 == CandidateStatus.EXTENDABLE and lp1 == CandidateStatus.NONEXTENDABLE

    sys_ex, tr_ex = execute_policy_harness(csp_g4, PolicyName.EXHAUSTIVE, [(0, 3), (0, 1, 2)], max_lifts=1)
    assert (0, 3) in sys_ex.clusters, sys_ex.clusters
    print("[PASS] Gate 4")

    csp_unsat = CSPInstance(2, [2, 2], [Constraint((0, 1), set())])
    su = ClusterSystem(csp_unsat, [(0, 1)])
    _, _, rus = solve_local_consistency_relaxation(su)
    assert rus == RelaxationStatus.INFEASIBLE
    _, tu = execute_policy_harness(csp_unsat, PolicyName.ADAPTIVE_RHO, [(0, 1)])
    assert tu.outcome == OutcomeType.UNSAT_CERTIFIED
    print("[PASS] Gate 5")

    olp = solve_candidate_lp_extendibility
    oqp = compute_candidate_qp_residual
    try:
        solve_candidate_lp_extendibility = lambda c, b, csp: (CandidateStatus.LP_FAILURE, None)
        _, tf = execute_policy_harness(csp_cycle, PolicyName.ADAPTIVE_RHO, [(0, 1, 2)])
        assert tf.outcome == OutcomeType.NUMERICAL_ABSTAIN and not tf.certified

        solve_candidate_lp_extendibility = lambda c, b, csp: (CandidateStatus.NONEXTENDABLE, None)
        compute_candidate_qp_residual = lambda c, b, csp: QPResult(QPStatus.NUMERICAL_FAILURE, float('nan'), float('nan'), float('nan'), 0)
        _, tf = execute_policy_harness(csp_cycle, PolicyName.ADAPTIVE_RHO, [(0, 1, 2)])
        assert tf.outcome == OutcomeType.NUMERICAL_ABSTAIN and not tf.certified
    finally:
        solve_candidate_lp_extendibility = olp
        compute_candidate_qp_residual = oqp
    print("[PASS] Gate 6")

    bad = {(0, 1): np.array([[0.5, 0.5], [0, 0]]), (1, 2): np.array([[0, 0], [0.5, 0.5]])}
    assert check_interface_discrepancy_invariant(bad, csp_cycle) > 1e-5
    print("[PASS] Gate 7")

    sm = ClusterSystem(csp_cycle, [(0, 1), (1, 2), (0, 2)])
    assert sm.c_interface_state() <= sm.c_interface_raw()
    print("[PASS] Gate 8")

    neq2 = {(0, 1), (1, 0)}
    c4 = CSPInstance(4, [2] * 4, [Constraint((0, 1), neq2), Constraint((1, 2), neq2), Constraint((2, 3), neq2)])
    s4 = ClusterSystem(c4, [(0, 1, 2), (1, 2, 3)])
    assert certify_current_topology(c4, s4).exact

    so = s4.clone_with_addition((0, 2, 3))
    co = certify_current_topology(c4, so)
    assert co.exact and len(co.certifying_bags) == 2
    vr, _ = _verify_subsystem_rip_and_edges(c4, co.certifying_bags)
    assert vr
    vo, _ = _verify_subsystem_rip_and_edges(c4, [(0, 1, 2), (1, 2, 3)])
    assert vo
    print(f"[PASS] Gate 9 witness={co.certifying_bags}")

    # Asymmetric relation canonicalization regression
    asym = {(0, 1), (1, 1)}
    cc = Constraint((2, 0), asym)
    assert cc.scope == (0, 2)
    assert cc.allowed_tuples == {(1, 0), (1, 1)}, cc.allowed_tuples
    print("[PASS] Gate 9b scope-permutation regression")

    print("\nPolicy smoke:")
    for p in PolicyName:
        _, tt = execute_policy_harness(csp_cycle, p, [(0, 1, 2)])
        print(p.value, tt.outcome.name, tt.certified, tt.n_lifts, tt.c_state)

    print("=" * 80)
    print("ALL CLEAN-PROCESS GATES PASSED")
    print("=" * 80)
    return True

if __name__ == "__main__":
    execute_v10_freeze_gate_verification()
