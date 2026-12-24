#!/usr/bin/env python3
"""Design a railway from population alone: short, direct, redundant, near people.

Pipeline (deterministic, no randomness):
  1. Two starting backbones: (a) MST over the 50 population peaks; (b) a TSP
     cycle (nearest neighbour + 2-opt) over the peaks.
  2. For each: greedily add shortcuts, best mean-detour reduction per km (over
     all peak pairs, target DETOUR_TARGET).
  3. Greedily add edges until no bridge separates counted peaks: cut_off ~ 0.
  4. Ruin-and-recreate local search: drop an edge, repair the violated
     detour/cut-off targets greedily, keep it if the backbone got shorter.
  5. Grow connected coverage spurs/links: biggest newly covered population per km
     until people_near reaches COVER_TARGET.
  6. Keep whichever of the two backbones gives the shorter finished network.
"""
import json, sys
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, dijkstra
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import networkx as nx

DETOUR_TARGET = 1.35    # mean detour over ALL peak pairs (counted subset worst ~1.40, real >= 1.41)
COVER_TARGET = 0.82     # share of people within 1 km of track (tuned on 17 extra unseen cities)
CUTOFF_TARGET = 0.002   # share of bridge km that strands counted peaks
RADIUS = 1.7


def distmat(pk):
    return np.sqrt(((pk[:, None, :] - pk[None, :, :]) ** 2).sum(-1))


def sp_from_edges(n, edges, D):
    if not edges:
        return np.full((n, n), 1e9)
    w = np.array([D[a, b] for a, b in edges])
    a = np.array([e[0] for e in edges]); b = np.array([e[1] for e in edges])
    G = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    return dijkstra(G, directed=False)


def detour_edges_only(pk, edges, target):
    """Greedy add edges (best detour reduction per km) until all-pair mean detour <= target."""
    n = len(pk); D = distmat(pk); iu = np.triu_indices(n, 1); denom = D[iu]
    inE = set((min(a, b), max(a, b)) for a, b in edges)
    Ds = sp_from_edges(n, edges, D); cur = float((Ds[iu] / denom).mean())
    while cur > target:
        best = None
        for k in range(len(iu[0])):
            a, b = int(iu[0][k]), int(iu[1][k])
            if (min(a, b), max(a, b)) in inE:
                continue
            w = D[a, b]
            Dnew = np.minimum(Ds, np.minimum(Ds[:, a][:, None] + w + Ds[b][None, :],
                                              Ds[:, b][:, None] + w + Ds[a][None, :]))
            val = float((Dnew[iu] / denom).mean()); gain = (cur - val) / w
            if best is None or gain > best[0]:
                best = (gain, a, b, val, Dnew)
        gain, a, b, val, Dnew = best
        edges = edges + [(a, b)]; inE.add((min(a, b), max(a, b))); Ds = Dnew; cur = val
    return edges


def cutoff_all(n, edges, D, at):
    """cut_off_share assuming every peak in `at` is counted."""
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from((int(a), int(b)) for a, b in edges)
    br = list(nx.bridges(G))
    if not br:
        return 0.0
    H = G.copy(); H.remove_edges_from(br)
    part = {}
    for i, c in enumerate(nx.connected_components(H)):
        for u in c:
            part[u] = i
    T = nx.Graph(); T.add_nodes_from(set(part.values()))
    held = {}
    for a in at:
        held[part[a]] = held.get(part[a], 0) + 1
    for u, v in br:
        T.add_edge(part[u], part[v], km=D[u, v])
    low = 0.0
    for c in nx.connected_components(T):
        htot = sum(held.get(i, 0) for i in c); root = next(iter(c))
        par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root)); below = {}
        for u in nx.dfs_postorder_nodes(T, root):
            below[u] = below.get(u, 0) + held.get(u, 0)
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < htot:
                    low += T[u][par[u]]['km']
    tot = sum(D[a, b] for a, b in edges)
    return low / tot if tot else 0.0


def greedy_cutoff(pk, edges, target=0.002, at=None):
    n = len(pk); D = distmat(pk); at = list(range(n)) if at is None else at
    inE = set((min(a, b), max(a, b)) for a, b in edges)
    iu = np.triu_indices(n, 1)
    cur = cutoff_all(n, edges, D, at)
    while cur > target:
        best = None
        for k in range(len(iu[0])):
            a, b = int(iu[0][k]), int(iu[1][k])
            if (min(a, b), max(a, b)) in inE:
                continue
            v = cutoff_all(n, edges + [(a, b)], D, at)
            gain = (cur - v) / D[a, b]
            if best is None or gain > best[0]:
                best = (gain, a, b, v)
        if best is None:
            break
        gain, a, b, v = best
        edges = edges + [(a, b)]; inE.add((min(a, b), max(a, b))); cur = v
    return edges


def repair(pk, edges, dt, cto):
    e = detour_edges_only(pk, edges, dt)
    if cutoff_all(len(pk), e, distmat(pk), list(range(len(pk)))) > cto:
        e = greedy_cutoff(pk, e, cto)
    return e


def ls_backbone(pk, e, dt=DETOUR_TARGET, cto=CUTOFF_TARGET, rounds=3):
    """Ruin & recreate: remove one edge, greedily repair, keep if shorter."""
    D = distmat(pk); curL = float(sum(D[a, b] for a, b in e))
    for rnd in range(rounds):
        improved = False
        k = 0
        while k < len(e):
            e2 = e[:k] + e[k + 1:]
            e3 = repair(pk, e2, dt, cto)
            L = float(sum(D[a, b] for a, b in e3))
            if L < curL - 1e-9:
                e = e3; curL = L; improved = True
            k += 1
        if not improved:
            break
    return e


def tsp_tour(pk):
    """Nearest-neighbour tour from the most central peak, then 2-opt."""
    n = len(pk); D = distmat(pk)
    start = int(np.argmin(np.hypot(pk[:, 0], pk[:, 1])))
    un = set(range(n)); cur = start; tour = [cur]; un.remove(cur)
    while un:
        nxt = min(un, key=lambda j: D[cur, j]); tour.append(nxt); un.remove(nxt); cur = nxt
    imp = True
    while imp:
        imp = False
        for i in range(1, n - 1):
            for j in range(i + 1, min(n, i + 40)):
                a, b = tour[i - 1], tour[i]; c = tour[j]; d = tour[(j + 1) % n]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    tour[i:j + 1] = tour[i:j + 1][::-1]; imp = True
    return tour


def tsp_backbone(pk):
    """Second start for the detour/cut-off backbone: TSP cycle + chords + local search."""
    n = len(pk); t = tsp_tour(pk)
    e = [(int(t[i]), int(t[(i + 1) % n])) for i in range(n)]
    e = detour_edges_only(pk, e, DETOUR_TARGET)
    e = ls_backbone(pk, e, DETOUR_TARGET, CUTOFF_TARGET)
    return e


def segd(XY, a, b):
    d = b - a; L2 = float(d @ d) + 1e-12
    t = np.clip(((XY[:, 0] - a[0]) * d[0] + (XY[:, 1] - a[1]) * d[1]) / L2, 0, 1)
    return np.hypot(XY[:, 0] - (a[0] + t * d[0]), XY[:, 1] - (a[1] + t * d[1]))


def grow(pk, P, edges, target):
    """Connected greedy coverage: add spurs/links, biggest new people per km."""
    XY = P[:, :2]; w = P[:, 2]; n0 = len(pk)
    nodes = [tuple(p) for p in pk]; edges = list(edges)
    unc = w.copy()
    for a, b in edges:
        unc[segd(XY, np.array(nodes[a]), np.array(nodes[b])) <= 1.0] = 0
    tree = cKDTree(XY); rad = RADIUS
    try:
        import warnings
        warnings.filterwarnings('ignore')
    except Exception:
        pass
    cand = {}  # cell -> (u, idx, length)

    def add(u):
        for j in tree.query_ball_point(nodes[u], rad):
            if j < n0 or j in cand:
                continue
            a = np.array(nodes[u]); b = XY[j]
            idx = np.where(segd(XY, a, b) <= 1.0)[0].astype(np.int32)
            cand[j] = (u, idx, float(np.hypot(*(a - b))))

    for u in range(n0):
        add(u)
    tot = w.sum()
    while (tot - unc.sum()) / tot < target:
        best = None
        for j, (u, idx, l) in cand.items():
            if l < 1e-9:
                continue
            g = unc[idx].sum() / l
            if best is None or g > best[0]:
                best = (g, j)
        if best is None:
            break
        g, j = best; u, idx, l = cand.pop(j)
        nodes.append(tuple(XY[j])); edges.append((u, len(nodes) - 1)); unc[idx] = 0
        add(len(nodes) - 1)
    return np.array(nodes), edges


def solve(city):
    pk = np.array(city['peaks'], float)
    P = np.array(city['people'], float)
    n = len(pk)
    D = distmat(pk)
    M = minimum_spanning_tree(D).tocoo()
    e = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    e = detour_edges_only(pk, e, DETOUR_TARGET)
    e = greedy_cutoff(pk, e, CUTOFF_TARGET)
    e = ls_backbone(pk, e)
    starts = [e]                     # MST start
    try:
        starts.append(tsp_backbone(pk))  # TSP-cycle start
    except Exception:
        pass
    best = None
    for eb in starts:
        nodes, edges = grow(pk, P, eb, COVER_TARGET)
        L = float(sum(np.hypot(*(nodes[a] - nodes[b])) for a, b in edges))
        if best is None or L < best[0]:
            best = (L, nodes, edges)
    nodes, edges = best[1], best[2]
    links = [[int(a), int(b)] for a, b in edges]
    return {'nodes': [[float(x), float(y)] for x, y in nodes], 'links': links,
            'peaks': list(range(n))}


def main():
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], 'w'))


if __name__ == '__main__':
    main()
