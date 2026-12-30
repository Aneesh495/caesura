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


cdef tuple _compute_lattice(object vertices, object edges, object k):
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
    report = {
        "vertices": n,
        "path_count": prefix[n-1],
        "minimum_cost": best,
        "optimal_count": pbest[n-1],
        "ranked": tuple(ranks[0]),
        "edge_counts": tuple(edge_counts),
    }
    proof = tuple((prefix[u], pcost[u], pbest[u], suffix[u], scost[u], sbest[u], tuple(ranks[u])) for u in range(n))
    return report, proof


def analyze_lattice(vertices, edges, k=1):
    """Compute the exact finite path report, without returning a witness."""
    return _compute_lattice(vertices, edges, k)[0]


def prove_lattice(vertices, edges, k=1):
    """Return a report and a detached per-vertex recurrence witness."""
    return _compute_lattice(vertices, edges, k)


cdef bint _valid_state(object state, int k):
    cdef object value, paths, path, label
    if type(state) is not tuple or len(state) != 7:
        return False
    for value in (state[0], state[2], state[3], state[5]):
        if type(value) is not int or value < 0:
            return False
    for value in (state[1], state[4]):
        if value is not None and type(value) is not int:
            return False
    paths = state[6]
    if type(paths) is not tuple or len(paths) > k:
        return False
    for path in paths:
        if type(path) is not tuple or len(path) != 2:
            return False
        if type(path[0]) is not int or type(path[1]) is not tuple or len(path[1]) > 127:
            return False
        for label in path[1]:
            if type(label) is not int or not 0 <= label <= 2147483647:
                return False
    return True


cdef tuple _reduce_options(list options):
    """Independent reduction of (count, minimum, optimum-count) triples."""
    cdef object count = sum(item[0] for item in options)
    cdef list reachable = [item for item in options if item[1] is not None]
    cdef object minimum
    if not reachable:
        return count, None, 0
    minimum = min(item[1] for item in reachable)
    return count, minimum, sum(item[2] for item in reachable if item[1] == minimum)


def verify_lattice(vertices, edges, k, report, proof):
    """Verify a mathematical witness without calling the generating analyzer.

    Every local forward and backward recurrence is checked. Ranked witnesses
    are replayed by a k-way merge of the child lists rather than sorting all
    generated suffixes. A report is accepted only if it is derived from the
    independently checked states. Invalid mathematical inputs raise ValueError;
    a false witness returns False.
    """
    import heapq
    cdef int n, limit, u, v, j, i
    cdef list rows, incoming, outgoing, opts, heap, top, counts
    cdef object edge, label, cost, state, other, pair, best, result
    n, rows, limit = _validated(vertices, edges, k)
    if type(proof) is not tuple or len(proof) != n:
        return False
    if not all(_valid_state(state, limit) for state in proof):
        return False
    incoming = [[] for _ in range(n)]
    outgoing = [[] for _ in range(n)]
    for edge in rows:
        incoming[edge[1]].append(edge)
        outgoing[edge[0]].append(edge)
    # Check forward recurrences by incoming edges rather than propagation.
    for v in range(n):
        state = proof[v]
        opts = []
        if v == 0:
            opts.append((1, 0, 1))
        for u, _, label, cost in incoming[v]:
            other = proof[u]
            opts.append((other[0], None if other[1] is None else other[1] + cost, other[2]))
        if state[:3] != _reduce_options(opts):
            return False
    # Check suffix counts, minima, multiplicity and ranked list at each vertex.
    for u in range(n-1, -1, -1):
        state = proof[u]
        opts = []
        if u == n-1:
            if state[3:] != (1, 0, 1, ((0, ()),)):
                return False
            continue
        for _, v, label, cost in outgoing[u]:
            other = proof[v]
            opts.append((other[3], None if other[4] is None else other[4] + cost, other[5]))
        if state[3:6] != _reduce_options(opts):
            return False
        heap = []
        top = []
        for j in range(len(outgoing[u])):
            _, v, label, cost = outgoing[u][j]
            if proof[v][6]:
                pair = proof[v][6][0]
                heapq.heappush(heap, (cost + pair[0], (label,) + pair[1], j, 0))
        while heap and len(top) < limit:
            total, labels, j, i = heapq.heappop(heap)
            top.append((total, labels))
            _, v, label, cost = outgoing[u][j]
            if i+1 < len(proof[v][6]):
                pair = proof[v][6][i+1]
                heapq.heappush(heap, (cost + pair[0], (label,) + pair[1], j, i+1))
        if state[6] != tuple(top):
            return False
    # Reconstruct the published report from checked states.
    best = proof[n-1][1]
    counts = []
    for u, v, label, cost in rows:
        a, b = proof[u], proof[v]
        optimal = 0
        if best is not None and a[1] is not None and b[4] is not None and a[1] + cost + b[4] == best:
            optimal = a[2] * b[5]
        counts.append((label, a[0] * b[3], optimal))
    result = {"vertices": n, "path_count": proof[n-1][0], "minimum_cost": best,
              "optimal_count": proof[n-1][2], "ranked": proof[0][6],
              "edge_counts": tuple(counts)}
    if type(report) is not dict or set(report) != set(result):
        return False
    # Check exact types: bools must not masquerade as integer counts.
    for label in ("vertices", "path_count", "optimal_count"):
        if type(report[label]) is not int:
            return False
    if report["minimum_cost"] is not None and type(report["minimum_cost"]) is not int:
        return False
    if type(report["ranked"]) is not tuple or type(report["edge_counts"]) is not tuple:
        return False
    for pair in report["ranked"]:
        if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not int or type(pair[1]) is not tuple:
            return False
        if any(type(label) is not int for label in pair[1]):
            return False
    for edge in report["edge_counts"]:
        if type(edge) is not tuple or len(edge) != 3 or any(type(value) is not int for value in edge):
            return False
    return report == result


def encode_lattice_certificate(vertices, edges, k=1):
    """Canonical detached mathematical certificate, containing its exact graph."""
    import json
    n, rows, limit = _validated(vertices, edges, k)
    report, proof = prove_lattice(n, rows, limit)
    document = {"version": 1, "vertices": n, "edges": rows, "k": limit,
                "report": report, "proof": proof}
    data = json.dumps(document, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("mathematical certificate exceeds supported envelope size")
    return data


def replay_lattice_certificate(data):
    """Return the report only for a canonical, independently verified envelope.

    Structural or mathematical mismatch returns None. The exact finite graph
    and rank limit are part of the certificate, rather than implicit context.
    """
    import json
    if type(data) is not bytes or len(data) > 16 * 1024 * 1024:
        return None
    try:
        doc = json.loads(data.decode("ascii"))
        if type(doc) is not dict or set(doc) != {"version", "vertices", "edges", "k", "report", "proof"}:
            return None
        if type(doc["version"]) is not int or doc["version"] != 1:
            return None
        if json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii") != data:
            return None
        n, rows, limit = _validated(doc["vertices"], doc["edges"], doc["k"])
        if [list(row) for row in rows] != doc["edges"]:
            return None
        report = doc["report"]
        if type(report) is not dict or set(report) != {"vertices", "path_count", "minimum_cost",
                                                       "optimal_count", "ranked", "edge_counts"}:
            return None
        # Empty arrays carry a distinct mathematical schema. Do not coerce
        # an unrelated empty collection into an empty ranked path/edge table.
        if type(report["ranked"]) is not list or type(report["edge_counts"]) is not list:
            return None
        report = dict(report)
        report["ranked"] = tuple((item[0], tuple(item[1])) for item in report["ranked"]
                                 if type(item) is list and len(item) == 2 and type(item[1]) is list)
        report["edge_counts"] = tuple(tuple(row) for row in report["edge_counts"])
        if len(report["ranked"]) != len(doc["report"]["ranked"]):
            return None
        proof = []
        if type(doc["proof"]) is not list or len(doc["proof"]) != n:
            return None
        for row in doc["proof"]:
            if type(row) is not list or len(row) != 7 or type(row[6]) is not list:
                return None
            paths = tuple((item[0], tuple(item[1])) for item in row[6]
                          if type(item) is list and len(item) == 2 and type(item[1]) is list)
            if len(paths) != len(row[6]):
                return None
            proof.append(tuple(row[:6]) + (paths,))
        if not verify_lattice(n, rows, limit, report, tuple(proof)):
            return None
        return report
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        return None


def edge_deletion_profile(vertices, edges):
    """Exact single-edge deletion sensitivity for an abstract finite lattice.

    Use path marginals to derive all surviving counts. Recompute the optimum
    only for a label appearing on every optimal path when other complete
    paths remain. All such labels belong to any one optimal path, so there
    are at most vertices-1 recomputations even with many parallel edges.
    """
    cdef int n
    cdef list rows
    cdef list results = []
    cdef list recomputed = []
    cdef object base, entry, label, all_count, best_count, remaining, surviving
    cdef object reduced, new_best, new_best_count
    n, rows, _ = _validated(vertices, edges, 1)
    base = analyze_lattice(n, rows, 1)
    for entry in base["edge_counts"]:
        label, all_count, best_count = entry
        remaining = base["path_count"] - all_count
        surviving = base["optimal_count"] - best_count
        if remaining == 0:
            new_best, new_best_count = None, 0
        elif surviving:
            new_best, new_best_count = base["minimum_cost"], surviving
        else:
            # There are remaining paths, but none attaining the old minimum.
            # A strictly worse optimum must be evaluated on this subgraph.
            reduced = analyze_lattice(n, [row for row in rows if row[2] != label], 1)
            if reduced["path_count"] != remaining:
                raise AssertionError("path marginal and restricted count differ")
            new_best, new_best_count = reduced["minimum_cost"], reduced["optimal_count"]
            recomputed.append(label)
        results.append((label, remaining, new_best, new_best_count))
    if len(recomputed) > n-1:
        raise AssertionError("critical optimum labels exceed maximum path length")
    return {"baseline": base, "deletions": tuple(results), "recomputed_labels": tuple(recomputed)}

class LatticeLexIndex:
    """Reusable exact lexicographic indexing of all or only minimum-cost paths.

    A rank is zero-based by edge-label tuple, not by cost. Subtree block
    cardinalities are exact arbitrary-precision integers, computed once.
    """
    def __init__(self, vertices, edges, optimal_only=False):
        if type(optimal_only) is not bool:
            raise ValueError("optimal_only must be a boolean")
        n, rows, _ = _validated(vertices, edges, 1)
        report, proof = _compute_lattice(n, rows, 1)
        blocks = [[] for _ in range(n)]
        totals = [0] * n
        for u, v, label, cost in rows:
            child = proof[v]
            if optimal_only:
                if child[4] is None or proof[u][4] is None or cost + child[4] != proof[u][4]:
                    continue
                count = child[5]
            else:
                count = child[3]
            if count == 0:
                continue
            start = totals[u]
            totals[u] += count
            blocks[u].append((label, v, start, totals[u]))
        self._n = n
        self._size = report["optimal_count" if optimal_only else "path_count"]
        self._blocks = tuple(tuple(row) for row in blocks)
        self._ends = tuple(tuple(block[3] for block in row) for row in blocks)
        self._by_label = tuple({block[0]: block for block in row} for row in blocks)
        for u in range(n - 1):
            if totals[u] != proof[u][5 if optimal_only else 3]:
                raise AssertionError("lexicographic blocks do not partition suffix paths")

    @property
    def count(self):
        return self._size

    def unrank(self, rank):
        """Return the complete label tuple at the given zero-based rank."""
        from bisect import bisect_right
        if type(rank) is not int or not 0 <= rank < self._size:
            raise ValueError("rank must index a complete path")
        u = 0
        labels = []
        while u != self._n - 1:
            block = self._blocks[u][bisect_right(self._ends[u], rank)]
            labels.append(block[0])
            u = block[1]
            rank -= block[2]
        return tuple(labels)

    def rank(self, labels):
        """Return the exact rank of a complete eligible path."""
        if type(labels) not in (tuple, list) or len(labels) > self._n - 1:
            raise ValueError("labels must identify a complete finite path")
        if self._size == 0:
            raise ValueError("there are no eligible complete paths")
        u = 0
        result = 0
        for label in labels:
            if type(label) is not int or label not in self._by_label[u]:
                raise ValueError("label does not extend an eligible complete path")
            block = self._by_label[u][label]
            result += block[2]
            u = block[1]
        if u != self._n - 1:
            raise ValueError("label sequence is not a complete path")
        return result


def joint_edge_profile(vertices, edges, pairs):
    """Exact joint path marginals for pairs of abstract edge labels.

    The covariance numerator is J*T-A*B, with denominator T^2.
    It is absent when the corresponding finite path set is empty.
    """
    cdef int n, u, v, start
    cdef list rows, outgoing, results
    cdef dict by_label, marginal, cache
    n, rows, _ = _validated(vertices, edges, 1)
    if type(pairs) not in (tuple, list) or len(pairs) > 4096:
        raise ValueError("expected at most 4096 label pairs")
    by_label = {row[2]: row for row in rows}
    for pair in pairs:
        if type(pair) not in (tuple, list) or len(pair) != 2 or any(type(label) is not int or label not in by_label for label in pair):
            raise ValueError("pair must contain two existing integer labels")
    report, proof = _compute_lattice(n, rows, 1)
    marginal = {label: (count, optimal) for label, count, optimal in report["edge_counts"]}
    outgoing = [[] for _ in range(n)]
    for row in rows:
        outgoing[row[0]].append(row)
    cache = {}
    results = []
    for a, b in pairs:
        if a == b:
            count, optimal = marginal[a]
        else:
            first, second = by_label[a], by_label[b]
            if second[1] <= first[0]:
                first, second = second, first
            count, optimal = 0, 0
            if first[1] <= second[0]:
                start = first[1]
                if start not in cache:
                    # A single exact forward recurrence per distinct bridge
                    # origin, including the singleton zero-edge bridge.
                    bridge_counts = [0] * n
                    bridge_costs = [None] * n
                    bridge_optimal = [0] * n
                    bridge_counts[start] = bridge_optimal[start] = 1
                    bridge_costs[start] = 0
                    for u in range(start, n):
                        for _, v, _, weight in outgoing[u]:
                            bridge_counts[v] += bridge_counts[u]
                            if bridge_costs[u] is not None:
                                value = bridge_costs[u] + weight
                                if bridge_costs[v] is None or value < bridge_costs[v]:
                                    bridge_costs[v], bridge_optimal[v] = value, bridge_optimal[u]
                                elif value == bridge_costs[v]:
                                    bridge_optimal[v] += bridge_optimal[u]
                    cache[start] = (bridge_counts, bridge_costs, bridge_optimal)
                counts, costs, optima = cache[start]
                prefix, suffix = proof[first[0]], proof[second[1]]
                end = second[0]
                count = prefix[0] * counts[end] * suffix[3]
                if (report["minimum_cost"] is not None and prefix[1] is not None
                        and costs[end] is not None and suffix[4] is not None
                        and prefix[1] + first[3] + costs[end] + second[3] + suffix[4] == report["minimum_cost"]):
                    optimal = prefix[2] * optima[end] * suffix[5]
        ac, ao = marginal[a]
        bc, bo = marginal[b]
        total, best = report["path_count"], report["optimal_count"]
        if not 0 <= count <= min(ac, bc) or not 0 <= optimal <= min(ao, bo):
            raise AssertionError("joint marginals exceed single-edge counts")
        covariance = count * total - ac * bc if total else None
        optimal_covariance = optimal * best - ao * bo if best else None
        results.append((a, b, count, optimal, covariance, optimal_covariance))
    return {"path_count": report["path_count"], "optimal_count": report["optimal_count"],
            "pairs": tuple(results), "bridge_origins": len(cache)}


def mathematical_command(argv=None):
    """Read a finite graph or replay certificate from standard input."""
    import argparse
    import json
    import sys
    parser = argparse.ArgumentParser(
        prog="python -m caesura.mathematics",
        description="Exact finite labelled path mathematics (abstract integer graphs).")
    parser.add_argument("operation", choices=("analyze", "certificate", "replay", "deletions", "rank", "unrank", "joint"))
    arguments = parser.parse_args(argv)
    try:
        data = sys.stdin.buffer.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("input exceeds the mathematical document limit")
        if arguments.operation == "replay":
            result = replay_lattice_certificate(data)
            if result is None:
                raise ValueError("certificate did not verify")
        else:
            doc = json.loads(data.decode("ascii"))
            if type(doc) is not dict:
                raise ValueError("expected a graph object")
            keys = {"vertices", "edges"} if arguments.operation == "deletions" else {"vertices", "edges", "k"}
            if arguments.operation == "joint":
                keys = {"vertices", "edges", "pairs"}
            elif arguments.operation == "rank":
                keys = {"vertices", "edges", "labels", "optimal_only"}
            elif arguments.operation == "unrank":
                keys = {"vertices", "edges", "rank", "optimal_only"}
            if set(doc) != keys:
                raise ValueError("unexpected graph fields")
            if arguments.operation == "certificate":
                sys.stdout.buffer.write(encode_lattice_certificate(doc["vertices"], doc["edges"], doc["k"]))
                return 0
            if arguments.operation == "analyze":
                result = analyze_lattice(doc["vertices"], doc["edges"], doc["k"])
            elif arguments.operation == "deletions":
                result = edge_deletion_profile(doc["vertices"], doc["edges"])
            elif arguments.operation == "joint":
                result = joint_edge_profile(doc["vertices"], doc["edges"], doc["pairs"])
            else:
                index = LatticeLexIndex(doc["vertices"], doc["edges"], doc["optimal_only"])
                if arguments.operation == "rank":
                    result = {"count": index.count, "rank": index.rank(doc["labels"])}
                else:
                    result = {"count": index.count, "labels": index.unrank(doc["rank"])}
        # Produce a single complete report only after mathematical validation.
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                             allow_nan=False).encode("ascii")
        sys.stdout.buffer.write(encoded + b"\n")
        return 0
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        print("mathematical input: " + str(exc), file=sys.stderr)
        return 2
