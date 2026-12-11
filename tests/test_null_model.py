import networkx as nx
import numpy as np
import pytest

from EndotypY.null_model import (_degree_bins, _degree_matched_sets, _genes_added, _internal_edges,
                                 _neighbour_lists, _rwr_rankings, disease_module_null_model)
from EndotypY.prepare_rwr import prep_rwr
from EndotypY.rwr import extract_connected_module, rwr


@pytest.fixture(scope="module")
def network():
    """Small scale-free network with gene-like names, and its RWR matrices."""
    G = nx.powerlaw_cluster_graph(300, 2, 0.1, seed=1)
    G = nx.relabel_nodes(G, {i: f"G{i:03d}" for i in G})
    rwr_matrix, scaling_matrix, d_idx = prep_rwr(G, r=0.8)
    return G, rwr_matrix, scaling_matrix, d_idx


@pytest.mark.parametrize("scaling", [True, False])
@pytest.mark.parametrize("k", [0, 5, 20])
def test_genes_added_matches_extract_connected_module(network, tmp_path, monkeypatch, scaling, k):
    # extract_connected_module writes rwr_results_sorted.txt to the working directory
    monkeypatch.chdir(tmp_path)
    G, rwr_matrix, scaling_matrix, d_idx = network
    nodes = sorted(G.nodes())
    adj = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr")
    degree = np.asarray(adj.sum(axis=1)).ravel()
    neighbours = _neighbour_lists(adj)
    rng = np.random.default_rng(0)

    for n_seeds in (1, 3, 8, 15):
        seed_idx = np.sort(rng.choice(len(nodes), size=n_seeds, replace=False))
        seeds = [nodes[i] for i in seed_idx]

        module, _ = extract_connected_module(
            G, seeds, rwr(G, seeds, scaling, rwr_matrix, scaling_matrix, d_idx), k=k)
        (ranking,) = _rwr_rankings(rwr_matrix, degree, [seed_idx], scaling)
        n_added, n_to_connect = _genes_added(neighbours, seed_idx, ranking, k)

        assert n_added == len(module) - n_seeds
        assert n_to_connect <= n_added


def test_random_sets_are_degree_matched_and_exclude_seeds(network):
    G, *_ = network
    nodes = sorted(G.nodes())
    degree = np.array([G.degree(g) for g in nodes])
    node_bin = _degree_bins(degree, n_bins=10)
    seed_idx = np.array([0, 5, 17, 42, 99])

    random_sets = _degree_matched_sets(node_bin, seed_idx, 50, np.random.default_rng(3))

    assert len(random_sets) == 50
    for s in random_sets:
        assert len(set(s)) == len(seed_idx)
        assert not set(s) & set(seed_idx)
        assert sorted(node_bin[s]) == sorted(node_bin[seed_idx])


def test_random_sets_can_match_internal_edges(network):
    G, *_ = network
    nodes = sorted(G.nodes())
    adj = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr")
    degree = np.asarray(adj.sum(axis=1)).ravel()
    node_bin = _degree_bins(degree, n_bins=10)
    # two linked low-degree nodes and three other nodes: the seeds share one edge
    u, v = next((a, b) for a, b in G.edges() if G.degree(a) <= 3 and G.degree(b) <= 3)
    seed_idx = np.array(sorted({nodes.index(u), nodes.index(v), 100, 200, 280}))
    target = _internal_edges(adj, seed_idx)
    assert target >= 1

    random_sets = _degree_matched_sets(node_bin, seed_idx, 30, np.random.default_rng(5), adj=adj)

    assert len(random_sets) == 30
    assert all(_internal_edges(adj, s) == target for s in random_sets)
    assert all(sorted(node_bin[s]) == sorted(node_bin[seed_idx]) for s in random_sets)

    # a pattern random sets almost never reach: stop with an error instead of looping
    hub = nodes.index(max(G.nodes(), key=G.degree))
    dense_seeds = np.array(sorted({hub, *adj[[hub]].indices[:4]}))
    with pytest.raises(RuntimeError):
        _degree_matched_sets(node_bin, dense_seeds, 30, np.random.default_rng(5), adj=adj,
                             max_tries_per_set=10)


def test_null_model_is_reproducible(network):
    G, rwr_matrix, *_ = network
    seeds = sorted(G.nodes())[:6]

    summary_a, null_a = disease_module_null_model(G, seeds, rwr_matrix, k=5, n_sims=30,
                                                  n_bins=10, random_state=7)
    summary_b, null_b = disease_module_null_model(G, seeds, rwr_matrix, k=5, n_sims=30,
                                                  n_bins=10, random_state=7)

    assert null_a.equals(null_b)
    assert summary_a == summary_b
    assert len(null_a) == 30
    assert 0 < summary_a["n_added_p_fewer"] <= 1 and 0 < summary_a["n_added_p_more"] <= 1
