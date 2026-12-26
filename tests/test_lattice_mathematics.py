"""Independent enumeration of small finite labelled mathematical DAGs."""
from caesura.mathematics.lattice import analyze_lattice, prove_lattice, verify_lattice, encode_lattice_certificate, replay_lattice_certificate


def enumerate_paths(n, edges):
    def visit(u, cost=0, labels=()):
        if u == n - 1:
            yield cost, labels
        for a, b, label, weight in edges:
            if a == u:
                yield from visit(b, cost + weight, labels + (label,))
    return sorted(visit(0))


def check_oracle(n, edges, k):
    paths = enumerate_paths(n, edges)
    minimum = paths[0][0] if paths else None
    optimum = [p for p in paths if p[0] == minimum]
    expected_edges = tuple(
        (label, sum(label in p[1] for p in paths), sum(label in p[1] for p in optimum))
        for _, _, label, _ in sorted(edges, key=lambda e: e[2])
    )
    actual = analyze_lattice(n, edges, k)
    assert actual == {
        "vertices": n, "path_count": len(paths), "minimum_cost": minimum,
        "optimal_count": len(optimum), "ranked": tuple(paths[:k]),
        "edge_counts": expected_edges,
    }
    assert analyze_lattice(n, list(reversed(edges)), k) == actual
    report, witness = prove_lattice(n, edges, k)
    assert report == actual
    assert verify_lattice(n, list(reversed(edges)), k, report, witness)


def test_every_five_vertex_ordered_dag_against_enumeration():
    possible = [(u, v, i, (i % 5) - 2)
                for i, (u, v) in enumerate((u, v) for u in range(5) for v in range(u+1, 5))]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        check_oracle(5, edges, 7)


def test_parallel_ties_disconnected_and_empty_paths():
    check_oracle(3, [(0, 1, 9, -3), (0, 1, 1, -3), (1, 2, 4, 5),
                     (0, 2, 2, 2), (1, 2, 7, 6)], 5)
    check_oracle(4, [(0, 1, 1, 3), (2, 3, 2, -5)], 3)
    check_oracle(1, [], 1)


def test_exact_counts_and_costs_far_beyond_machine_word():
    edges = [(i, i+1, 2*i+j, (1 << 63)-1) for i in range(80) for j in (0, 1)]
    report = analyze_lattice(81, edges, 4)
    assert report["path_count"] == report["optimal_count"] == 2**80
    assert report["minimum_cost"] == 80*((1 << 63)-1)
    assert report["edge_counts"] == tuple((i, 2**79, 2**79) for i in range(160))
    ranked = report["ranked"]
    assert len(ranked) == 4
    assert ranked[0][1] == tuple(range(0, 160, 2))
    assert ranked == tuple(sorted(ranked))


def test_excluded_domains_are_mathematically_explicit():
    import pytest
    for n, edges, k in [
        (0, [], 1), (1, [], 0), (1, [], 33), (2, [(1, 0, 0, 0)], 1),
        (2, [(0, 1, 1, 0), (0, 1, 1, 1)], 1), (2, [(0, 1, 1, 0.5)], 1),
        (2, [(0, 1, 1, 1 << 63)], 1),
    ]:
        with pytest.raises(ValueError):
            analyze_lattice(n, edges, k)


def test_detached_recurrence_rejects_changed_counts_costs_paths_and_edges():
    edges = [(0, 1, 1, 1), (1, 2, 2, 1), (0, 2, 3, 2)]
    report, witness = prove_lattice(3, edges, 3)
    assert verify_lattice(3, edges, 3, report, witness)
    for index in range(len(witness)):
        for field in range(6):
            bad = list(witness)
            row = list(bad[index])
            row[field] = (0 if row[field] is None else row[field] + 1)
            bad[index] = tuple(row)
            assert not verify_lattice(3, edges, 3, report, tuple(bad))
    assert not verify_lattice(3, edges, 3, dict(report, path_count=True), witness)
    assert not verify_lattice(3, edges, 3, dict(report, ranked=tuple(reversed(report["ranked"]))), witness)
    assert not verify_lattice(3, edges[:-1], 3, report, witness)
    assert not verify_lattice(3, edges, 3, report, witness[:-1])
    bad = list(witness)
    row = list(bad[0])
    row[6] = ((2, (99,)),)
    bad[0] = tuple(row)
    assert not verify_lattice(3, edges, 3, report, tuple(bad))


def test_seeded_parallel_signed_graphs_against_independent_oracle():
    import random
    rng = random.Random(20261226)
    for _ in range(1500):
        n = rng.randrange(1, 9)
        edges = []
        for u in range(n):
            for v in range(u+1, n):
                for _ in range(rng.choices([0, 1, 2], [6, 3, 1])[0]):
                    edges.append((u, v, len(edges), rng.randrange(-5, 6)))
        check_oracle(n, edges, rng.randrange(1, 9))


def test_canonical_detached_envelopes_replay_distinct_graphs():
    import json
    possible = [(u, v, i, (i % 5)-2)
                for i, (u, v) in enumerate((u, v) for u in range(5) for v in range(u+1, 5))]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        data = encode_lattice_certificate(5, edges, 7)
        assert data == encode_lattice_certificate(5, list(reversed(edges)), 7)
        assert replay_lattice_certificate(data) == analyze_lattice(5, edges, 7)
    edges = [(0, 1, 1, 1), (1, 2, 2, 1), (0, 2, 3, 2)]
    encoded = encode_lattice_certificate(3, edges, 3)
    assert replay_lattice_certificate(encoded + b" ") is None
    assert replay_lattice_certificate(encoded[:-1]) is None
    document = json.loads(encoded)
    document["report"]["optimal_count"] += 1
    changed = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert replay_lattice_certificate(changed) is None
    document = json.loads(encoded)
    document["edges"][0][3] += 1
    changed = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert replay_lattice_certificate(changed) is None
    document = json.loads(encoded)
    document["proof"][0][3] += 1
    changed = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert replay_lattice_certificate(changed) is None
