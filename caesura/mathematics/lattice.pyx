# cython: language_level=3, boundscheck=True, wraparound=True
"""Exact analysis of a finite ordered DAG of abstract integer-labelled paths.

No connection to tokenizer input, files, external text, or runtime state.
Integer costs and counts use arbitrary precision. Rankings order by
(total cost, tuple of edge labels), even when many paths have equal cost.
"""

cdef tuple _validated(object vertices, object edges, object k):
    cdef int n, u, v
    cdef list rows
    cdef set labels = set()
    cdef object row, label, cost
    if type(vertices) is not int or not 1 <= vertices <= 128:
        raise ValueError("vertices must be an integer in 1..128")
    if type(k) is not int or not 1 <= k <= 32:
        raise ValueError("rank limit must be an integer in 1..32")
    n = vertices
    if not isinstance(edges, (tuple, list)) or len(edges) > 4096:
        raise ValueError("expected at most 4096 explicit mathematical edges")
    rows = []
    for row in edges:
        if not isinstance(row, (tuple, list)) or len(row) != 4:
            raise ValueError("edge must be (source, destination, label, integer cost)")
        if any(type(x) is not int for x in row):
            raise ValueError("edge coordinates, label and cost must be integers")
        if not 0 <= row[0] < row[1] < n:
            raise ValueError("edges must follow the strict vertex order")
        u, v, label, cost = row
        if label < 0 or label > 2147483647 or label in labels:
            raise ValueError("edge labels must be unique nonnegative 31-bit integers")
        if not -(1 << 63) <= cost < (1 << 63):
            raise ValueError("edge costs must fit signed 64 bits")
        labels.add(label)
        rows.append((u, v, label, cost))
    rows.sort(key=lambda e: e[2])
    return n, rows, k


def analyze_lattice(vertices, edges, k=1):
    """Return exact counts, minimum cost, k ranked paths and edge marginals.

    Vertex 0 is source and vertices-1 is sink. Parallel edges are distinct
    by label. A graph without a path has minimum_cost=None and no rankings.
    The one-vertex graph has one empty path with cost zero.
    Counts are integer weights, not floating probabilities. Reduce an edge's
    path count over the total path count for its uniform-path marginal.
    """
    cdef int n, limit, u, v
    cdef object label, cost, candidate, current, edge, best
    cdef list rows, outgoing, prefix, suffix, pcost, scost, pbest, sbest
    cdef list ranks, options, edge_counts
    n, rows, limit = _validated(vertices, edges, k)
    outgoing = [[] for _ in range(n)]
    for edge in rows:
        outgoing[edge[0]].append(edge)

    # Reachability, exact path count, optimum and count of tied optima.
    prefix = [0] * n
    pcost = [None] * n
    pbest = [0] * n
    prefix[0], pcost[0], pbest[0] = 1, 0, 1
    for u in range(n):
        for _, v, label, cost in outgoing[u]:
            prefix[v] += prefix[u]
            if pcost[u] is None:
                continue
            candidate = pcost[u] + cost
            current = pcost[v]
            if current is None or candidate < current:
                pcost[v], pbest[v] = candidate, pbest[u]
            elif candidate == current:
                pbest[v] += pbest[u]

    # Reverse recurrence over suffixes, retaining only the best k paths per
    # vertex. Prepending a fixed edge preserves the suffix ranking, so no
    # omitted suffix can occur among the global best k.
    suffix = [0] * n
    scost = [None] * n
    sbest = [0] * n
    ranks = [[] for _ in range(n)]
    suffix[n-1], scost[n-1], sbest[n-1] = 1, 0, 1
    ranks[n-1] = [(0, ())]
    for u in range(n-2, -1, -1):
        options = []
        for _, v, label, cost in outgoing[u]:
            suffix[u] += suffix[v]
            if scost[v] is None:
                continue
            candidate = cost + scost[v]
            current = scost[u]
            if current is None or candidate < current:
                scost[u], sbest[u] = candidate, sbest[v]
            elif candidate == current:
                sbest[u] += sbest[v]
            for suffix_cost, suffix_labels in ranks[v]:
                options.append((cost + suffix_cost, (label,) + suffix_labels))
        options.sort()
        ranks[u] = options[:limit]

    best = pcost[n-1]
    edge_counts = []
    for u, v, label, cost in rows:
        all_count = prefix[u] * suffix[v]
        optimal_count = 0
        if best is not None and pcost[u] is not None and scost[v] is not None:
            if pcost[u] + cost + scost[v] == best:
                optimal_count = pbest[u] * sbest[v]
        edge_counts.append((label, all_count, optimal_count))
    if prefix[n-1] != suffix[0] or pbest[n-1] != sbest[0] or best != scost[0]:
        raise AssertionError("independent forward and reverse recurrences disagree")
    return {
        "vertices": n,
        "path_count": prefix[n-1],
        "minimum_cost": best,
        "optimal_count": pbest[n-1],
        "ranked": tuple(ranks[0]),
        "edge_counts": tuple(edge_counts),
    }
