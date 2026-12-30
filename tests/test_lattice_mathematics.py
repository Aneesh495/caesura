"""Independent enumeration of small finite labelled mathematical DAGs."""
from caesura.mathematics.lattice import analyze_lattice, prove_lattice, verify_lattice, encode_lattice_certificate, replay_lattice_certificate, edge_deletion_profile, LatticeLexIndex, joint_edge_profile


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


def test_single_edge_deletion_profile_against_direct_enumeration():
    possible = [(u, v, i, (i % 5)-2)
                for i, (u, v) in enumerate((u, v) for u in range(5) for v in range(u+1, 5))]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        report = edge_deletion_profile(5, edges)
        direct = []
        recomputed = []
        for _, _, label, _ in edges:
            paths = enumerate_paths(5, [edge for edge in edges if edge[2] != label])
            best = paths[0][0] if paths else None
            direct.append((label, len(paths), best, sum(p[0] == best for p in paths)))
            if paths and best != report["baseline"]["minimum_cost"]:
                recomputed.append(label)
        assert report["deletions"] == tuple(direct)
        assert report["recomputed_labels"] == tuple(recomputed)
        assert len(recomputed) <= 4


def test_many_parallel_edges_require_no_deletion_recomputation():
    edges = [(u, u+1, 64*u+j, j % 2) for u in range(50) for j in range(64)]
    report = edge_deletion_profile(51, edges)
    assert report["baseline"]["path_count"] == 64**50
    assert report["baseline"]["optimal_count"] == 32**50
    assert report["recomputed_labels"] == ()
    assert len(report["deletions"]) == 3200
    assert all(row[1] == 63*64**49 and row[2] == 0 for row in report["deletions"])
    assert report["deletions"][0][3] == 31*32**49
    assert report["deletions"][1][3] == 32**50


def test_command_roundtrip_and_deletion_counts():
    import json
    import subprocess
    import sys
    def run(operation, data):
        return subprocess.run([sys.executable, "-m", "caesura.mathematics", operation],
                              input=data, capture_output=True, check=False)
    edges = [(0, 1, 1, -2), (1, 2, 2, 4), (0, 2, 3, 2)]
    graph = json.dumps({"vertices": 3, "edges": edges, "k": 3}).encode("ascii")
    cert = run("certificate", graph)
    assert cert.returncode == 0
    assert cert.stdout == encode_lattice_certificate(3, edges, 3)
    analysis = run("analyze", graph)
    replay = run("replay", cert.stdout)
    assert analysis.returncode == replay.returncode == 0
    assert analysis.stdout == replay.stdout
    deletions = run("deletions", json.dumps({"vertices": 3, "edges": edges}).encode("ascii"))
    assert deletions.returncode == 0
    assert json.loads(deletions.stdout)["deletions"] == [[1, 1, 2, 1], [2, 1, 2, 1], [3, 1, 2, 1]]
    for operation, bad in (("replay", cert.stdout + b" "), ("analyze", b'{"vertices":3}'),
                           ("deletions", graph), ("certificate", b'{"vertices":true,"edges":[],"k":1}')):
        result = run(operation, bad)
        assert result.returncode == 2 and not result.stdout and result.stderr

def test_lex_index_every_small_dag_in_all_and_optimal_modes():
    possible = [(u, v, i, (i % 5)-2)
                for i, (u, v) in enumerate((u, v) for u in range(5) for v in range(u+1, 5))]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        paths = enumerate_paths(5, edges)
        for optimal_only in (False, True):
            expected = sorted(labels for cost, labels in paths
                              if not optimal_only or cost == paths[0][0])
            index = LatticeLexIndex(5, list(reversed(edges)), optimal_only)
            assert index.count == len(expected)
            for rank, labels in enumerate(expected):
                assert index.unrank(rank) == labels
                assert index.rank(labels) == rank


def test_lex_index_exact_large_counts_boundary_and_invalid_paths():
    edges = [(u, u+1, 4*u+j, j % 2) for u in range(80) for j in range(4)]
    for optimal_only, radix in ((False, 4), (True, 2)):
        index = LatticeLexIndex(81, edges, optimal_only)
        assert index.count == radix**80
        assert index.unrank(0) == tuple(4*u for u in range(80))
        last = tuple(4*u+(2 if optimal_only else 3) for u in range(80))
        assert index.unrank(index.count-1) == last
        assert index.rank(last) == index.count-1
        for rank in (1, 3, 2**79-1, 2**79, index.count//3, index.count-2):
            digits = tuple((rank // radix**(79-u)) % radix for u in range(80))
            expected = tuple(4*u + digit*(2 if optimal_only else 1) for u, digit in enumerate(digits))
            assert index.unrank(rank) == expected
            assert index.rank(expected) == rank
        for invalid in (-1, index.count, True):
            try:
                index.unrank(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid rank accepted")
        for invalid in ((), (False,), (0, 0), (1,) if optimal_only else (9999,)):
            try:
                index.rank(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid path accepted")
    empty = LatticeLexIndex(1, [])
    assert empty.count == 1 and empty.rank(()) == 0 and empty.unrank(0) == ()
    disconnected = LatticeLexIndex(2, [])
    assert disconnected.count == 0
    for fn, arg in ((disconnected.rank, ()), (disconnected.unrank, 0)):
        try:
            fn(arg)
        except ValueError:
            pass
        else:
            raise AssertionError("disconnected graph accepted path")


def test_lex_index_command():
    import json
    import subprocess
    import sys
    graph = {"vertices": 3, "edges": [[0,1,1,-2],[1,2,2,4],[0,2,3,2]], "optimal_only": True}
    for operation, field, value, expected in [
        ("rank", "labels", [3], {"count": 2, "rank": 1}),
        ("unrank", "rank", 0, {"count": 2, "labels": [1,2]})
    ]:
        result = subprocess.run([sys.executable, "-m", "caesura.mathematics", operation],
                                input=json.dumps(dict(graph, **{field: value})).encode("ascii"),
                                capture_output=True, check=True)
        assert json.loads(result.stdout) == expected

def test_seeded_lex_index_parallel_edges_and_signed_costs():
    import random
    rng = random.Random(152026)
    for _ in range(500):
        n = rng.randrange(1, 8)
        edges = [(u,v,0,rng.randrange(-3,4))
                 for u in range(n) for v in range(u+1,n)
                 for _ in range(rng.randrange(3))]
        labels = list(range(len(edges)))
        rng.shuffle(labels)
        edges = [(u,v,labels[i],w) for i,(u,v,_,w) in enumerate(edges)]
        rng.shuffle(edges)
        paths = enumerate_paths(n, edges)
        for optimal in (False, True):
            expected = sorted(labels for cost,labels in paths if not optimal or cost == paths[0][0])
            index = LatticeLexIndex(n, edges, optimal)
            assert index.count == len(expected)
            for k, labels in enumerate(expected):
                assert index.rank(labels) == k and index.unrank(k) == labels


def test_joint_marginals_against_every_ordered_five_vertex_dag():
    possible = [(u,v,i,(i%5)-2) for i,(u,v) in enumerate((u,v) for u in range(5) for v in range(u+1,5))]
    for mask in range(1 << len(possible)):
        edges = [edge for i,edge in enumerate(possible) if mask & (1<<i)]
        labels = [row[2] for row in edges]
        pairs = [(a,b) for a in labels for b in labels]
        paths = enumerate_paths(5,edges)
        optimum = [path for path in paths if path[0] == paths[0][0]]
        result = joint_edge_profile(5,edges,pairs)
        assert result["path_count"] == len(paths)
        assert result["optimal_count"] == len(optimum)
        expected = []
        for a,b in pairs:
            def measures(cohort):
                joint = sum(a in labels and b in labels for _,labels in cohort)
                ac = sum(a in labels for _,labels in cohort)
                bc = sum(b in labels for _,labels in cohort)
                return joint, joint*len(cohort)-ac*bc if cohort else None
            count,cov = measures(paths)
            best,ocov = measures(optimum)
            expected.append((a,b,count,best,cov,ocov))
        assert result["pairs"] == tuple(expected)
        assert result["bridge_origins"] <= 4


def test_joint_parallel_choices_and_arbitrary_precision_independence():
    edges = [(u,u+1,2*u+j,0) for u in range(80) for j in (0,1)]
    result = joint_edge_profile(81,edges,[(0,1),(0,2),(2,0),(0,0),(0,158)])
    total = 2**80
    assert result["path_count"] == result["optimal_count"] == total
    assert result["pairs"] == (
        (0,1,0,0,-2**158,-2**158),
        (0,2,2**78,2**78,0,0),
        (2,0,2**78,2**78,0,0),
        (0,0,2**79,2**79,2**158,2**158),
        (0,158,2**78,2**78,0,0),
    )
    assert result["bridge_origins"] == 1
    try:
        joint_edge_profile(81,edges,[(0,999)])
    except ValueError:
        pass
    else:
        raise AssertionError("unknown label accepted")


def test_joint_command_and_high_cardinality_lattice():
    import json
    import subprocess
    import sys
    # 127 stages, 32 parallel labelled edges per stage, 4,064 edges.
    edges = [(u,u+1,32*u+j,0) for u in range(127) for j in range(32)]
    pairs = [(0,32*u) for u in range(1,127)] + [(0,1),(0,0),(32,0)]
    result = joint_edge_profile(128,edges,pairs)
    total = 32**127
    assert result["path_count"] == result["optimal_count"] == total
    assert result["bridge_origins"] == 1
    assert all(row[2:] == (32**125,32**125,0,0) for row in result["pairs"][:126])
    assert result["pairs"][-3] == (0,1,0,0,-32**252,-32**252)
    assert result["pairs"][-2] == (0,0,32**126,32**126,32**126*(total-32**126),32**126*(total-32**126))
    assert result["pairs"][-1] == (32,0,32**125,32**125,0,0)
    command = subprocess.run([sys.executable,"-m","caesura.mathematics","joint"],
                             input=json.dumps({"vertices":2,"edges":[[0,1,0,0],[0,1,1,0]],
                                               "pairs":[[0,1]]}).encode("ascii"),
                             capture_output=True,check=True)
    assert json.loads(command.stdout) == {"path_count":2,"optimal_count":2,"pairs":[[0,1,0,0,-1,-1]],"bridge_origins":0}


def test_seeded_joint_marginals_with_parallel_signed_edges():
    import random
    rng = random.Random(162026)
    for _ in range(500):
        n = rng.randrange(1, 8)
        edges = []
        for u in range(n):
            for v in range(u+1, n):
                for _ in range(rng.randrange(3)):
                    edges.append((u,v,len(edges),rng.randrange(-4,5)))
        shuffled = list(range(len(edges)))
        rng.shuffle(shuffled)
        edges = [(u,v,shuffled[i],w) for i,(u,v,_,w) in enumerate(edges)]
        rng.shuffle(edges)
        labels = [r[2] for r in edges]
        pairs = [(rng.choice(labels),rng.choice(labels)) for _ in range(20)] if labels else []
        paths = enumerate_paths(n,edges)
        best = [p for p in paths if p[0] == paths[0][0]]
        r = joint_edge_profile(n,edges,pairs)
        assert (r["path_count"],r["optimal_count"]) == (len(paths),len(best))
        for row,(a,b) in zip(r["pairs"],pairs):
            count = sum(a in path and b in path for _,path in paths)
            optimum = sum(a in path and b in path for _,path in best)
            assert row[:4] == (a,b,count,optimum)
            assert row[4] == (count*len(paths)-sum(a in p for _,p in paths)*sum(b in p for _,p in paths) if paths else None)
            assert row[5] == (optimum*len(best)-sum(a in p for _,p in best)*sum(b in p for _,p in best) if best else None)


def test_empty_lattice_receipt_fields_are_arrays_not_objects():
    import json
    for vertices, edges, fields in [(2, [], ("ranked", "edge_counts")),
                                    (1, [], ("edge_counts",))]:
        encoded = encode_lattice_certificate(vertices, edges, 1)
        assert replay_lattice_certificate(encoded) is not None
        for field in fields:
            for replacement in ({}, "", None):
                document = json.loads(encoded)
                document["report"][field] = replacement
                modified = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii")
                assert replay_lattice_certificate(modified) is None, (vertices, field, replacement)
