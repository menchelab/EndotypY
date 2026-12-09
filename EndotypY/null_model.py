"""Null model for the number of genes added to a disease module.

`extract_connected_module` adds the top `k` RWR-ranked genes to the seeds, then keeps adding
the next-ranked genes until the whole module is connected. This module tests whether the seeds
need fewer (or more) added genes than random gene sets of the same degree would: every seed is
replaced by a random gene from the same degree bin, each random set gets its own RWR ranking,
and the same procedure is applied.
"""
from collections import defaultdict as dd

import networkx as nx
import numpy as np
import pandas as pd

# number of random sets propagated through the RWR matrix at once
CHUNK_SIZE = 200


def _degree_bins(degree, n_bins=50):
    """
    Assign each node to a quantile degree bin.

    Parameters
    ----------
    degree : np.ndarray
        Degree of each node, in the node order of the RWR matrix.
    n_bins : int, optional
        Number of quantile bins (fewer if quantiles coincide), by default 50.

    Returns
    -------
    np.ndarray
        Bin label of each node.
    """
    edges = np.unique(np.quantile(degree, np.linspace(0, 1, n_bins + 1)).astype(int))
    if len(edges) < 2:
        return np.zeros(len(degree), dtype=int)
    idx = np.searchsorted(edges, degree, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def _internal_edges(adj, gene_idx):
    """Number of edges between the genes of a set."""
    return adj[gene_idx][:, gene_idx].nnz // 2


def _degree_matched_sets(node_bin, seed_idx, n_sims, rng, adj=None, max_tries_per_set=1000):
    """
    Random gene sets with the same number of genes per degree bin as the seeds.

    Genes are drawn without replacement within a set, from the non-seed genes. If `adj` is
    given, a set is only kept if it has as many edges between its genes as the seeds
    (rejection sampling), so random sets start as connected, or as scattered, as the seeds.

    Parameters
    ----------
    node_bin : np.ndarray
        Degree bin of each node (`_degree_bins`).
    seed_idx : np.ndarray
        Node indices of the seeds.
    n_sims : int
        Number of random sets.
    rng : np.random.Generator
        Random number generator.
    adj : scipy.sparse.csr_array, optional
        Adjacency matrix of the network; give it to match the number of internal edges.
    max_tries_per_set : int, optional
        Draws allowed per kept set on average before giving up, by default 1000.

    Returns
    -------
    list of np.ndarray
        Node indices of each random set.
    """
    is_seed = np.zeros(len(node_bin), dtype=bool)
    is_seed[seed_idx] = True
    pool = dd(list)
    for i in np.flatnonzero(~is_seed):
        pool[node_bin[i]].append(i)
    per_bin = dd(int)
    for s in seed_idx:
        per_bin[node_bin[s]] += 1
    for b, n_needed in per_bin.items():
        if len(pool[b]) < n_needed:
            raise ValueError(f"degree bin {b}: {n_needed} genes to draw but only {len(pool[b])} available")

    def draw():
        return np.concatenate([rng.choice(pool[b], size=n_needed, replace=False)
                               for b, n_needed in per_bin.items()])

    if adj is None:
        return [draw() for _ in range(n_sims)]

    target = _internal_edges(adj, seed_idx)
    random_sets, tries = [], 0
    while len(random_sets) < n_sims:
        if tries >= max_tries_per_set * n_sims:
            raise RuntimeError(f"only {len(random_sets)} of {n_sims} random sets with {target} internal "
                               f"edges found in {tries} draws")
        tries += 1
        s = draw()
        if _internal_edges(adj, s) == target:
            random_sets.append(s)
    return random_sets


def _rwr_rankings(W, degree, gene_sets, scaling):
    """
    RWR ranking of the non-set genes for each gene set, as `rwr` + `extract_connected_module`.

    Parameters
    ----------
    W : np.ndarray
        RWR matrix (nodes in sorted order, as returned by `prep_rwr`).
    degree : np.ndarray
        Degree of each node.
    gene_sets : list of np.ndarray
        Node indices of each gene set.
    scaling : bool
        Degree scaling of the initial and final probabilities, as in `rwr`.

    Returns
    -------
    list of np.ndarray
        Node indices of the non-set genes, by decreasing visiting probability
        (ties: lower index first, like the stable `sorted(..., reverse=True)`).
    """
    n = W.shape[0]
    rankings = []
    for start in range(0, len(gene_sets), CHUNK_SIZE):
        chunk = gene_sets[start:start + CHUNK_SIZE]
        P0 = np.zeros((n, len(chunk)))
        for j, s in enumerate(chunk):
            P0[s, j] = np.sqrt(degree[s]) if scaling else 1.0
        Pinf = W @ P0
        if scaling:
            Pinf /= np.sqrt(degree)[:, None]
        for j, s in enumerate(chunk):
            order = np.argsort(-Pinf[:, j], kind="stable")
            in_set = np.zeros(n, dtype=bool)
            in_set[s] = True
            rankings.append(order[~in_set[order]])
    return rankings


def _neighbour_lists(adj):
    """Neighbours of each node as lists of ints (faster to scan than slices of the sparse matrix)."""
    indptr, indices = adj.indptr.tolist(), adj.indices.tolist()
    return [indices[indptr[i]:indptr[i + 1]] for i in range(len(indptr) - 1)]


def _genes_added(neighbours, seed_idx, ranking, k):
    """
    Number of ranked genes added to the seeds by `extract_connected_module`.

    The module is built gene by gene with a union-find structure that tracks its number of
    connected components. Adding a gene can disconnect the module again, so the first
    connected size has to be found by scanning, not by bisection.

    Parameters
    ----------
    neighbours : list of list of int
        Neighbours of each node (`_neighbour_lists`).
    seed_idx : np.ndarray
        Node indices of the seeds.
    ranking : np.ndarray
        Node indices of the non-seed genes, in RWR rank order.
    k : int
        Number of top-ranked genes always added.

    Returns
    -------
    tuple[int, float]
        - n_added: genes added with `extract_connected_module`'s rule (first size >= k at
          which the module is connected; all ranked genes if it never is).
        - n_to_connect: first size >= 0 at which the module is connected (np.nan if never).
    """
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_components = 0

    def add(node):
        nonlocal n_components
        parent[node] = node
        n_components += 1
        for nb in neighbours[node]:
            if nb in parent:
                root_a, root_b = find(node), find(nb)
                if root_a != root_b:
                    parent[root_a] = root_b
                    n_components -= 1

    for s in np.asarray(seed_idx).tolist():
        add(s)

    n_added, n_to_connect = None, None
    if n_components == 1:
        n_to_connect = 0
        if k == 0:
            n_added = 0
    if n_added is None:
        for n, gene in enumerate(np.asarray(ranking).tolist(), start=1):
            add(gene)
            if n_components == 1:
                if n_to_connect is None:
                    n_to_connect = n
                if n >= k:
                    n_added = n
                    break
    if n_added is None:
        n_added = len(ranking)
    return n_added, (np.nan if n_to_connect is None else n_to_connect)


def _null_stats(observed, null):
    """Null mean and sd, z-score and one-sided empirical p-values (fewer / more than random)."""
    null = np.asarray(null, dtype=float)
    null = null[~np.isnan(null)]
    mean, sd = null.mean(), null.std()
    return {
        "expected": mean,
        "sd": sd,
        "z": (observed - mean) / sd if sd > 0 else np.nan,
        "p_fewer": (np.sum(null <= observed) + 1) / (len(null) + 1),
        "p_more": (np.sum(null >= observed) + 1) / (len(null) + 1),
    }


def disease_module_null_model(G, seeds, rwr_matrix, k=200, scaling=True,
                              n_sims=1000, n_bins=50, match_internal_edges=False, random_state=42):
    """
    Test whether the seeds need fewer genes to form a connected disease module than random genes.

    The observed numbers come from the same procedure as `extract_connected_module`. In the
    null model every seed is replaced by a random non-seed gene from the same degree bin
    (same number of genes per bin, without replacement), and each random set gets its own
    RWR ranking.

    Parameters
    ----------
    G : nx.Graph
        The network.
    seeds : list
        Seed genes (genes absent from the network are ignored, as in `extract_connected_module`).
    rwr_matrix : np.ndarray
        RWR matrix of G (`Endotyper.rwr_matrix`).
    k : int, optional
        Number of top-ranked genes always added, as in `extract_disease_module`, by default 200.
    scaling : bool, optional
        Degree scaling of the RWR, as in `extract_disease_module`, by default True.
    n_sims : int, optional
        Number of random gene sets, by default 1000.
    n_bins : int, optional
        Number of quantile degree bins, by default 50.
    match_internal_edges : bool, optional
        Keep only random sets with as many edges between their genes as the seeds, so they
        start as connected, or as scattered, as the seeds. By default False.
    random_state : int, optional
        Seed of the random number generator, by default 42.

    Returns
    -------
    tuple[dict, pd.DataFrame]
        - summary: number of seeds, number of edges between the seeds, observed n_added,
          n_extra (n_added - k) and n_to_connect,
          and for n_added and n_to_connect the null mean, sd, z-score and one-sided empirical
          p-values (p_fewer: as few or fewer genes than random; p_more: as many or more).
        - null: n_added and n_to_connect of every random set.
    """
    nodes = sorted(G.nodes())
    node_to_idx = {g: i for i, g in enumerate(nodes)}
    adj = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr")
    degree = np.asarray(adj.sum(axis=1)).ravel()

    seed_idx = np.array(sorted({node_to_idx[g] for g in seeds if g in node_to_idx}), dtype=int)
    if len(seed_idx) == 0:
        raise ValueError("none of the seeds are in the network")

    random_sets = _degree_matched_sets(_degree_bins(degree, n_bins), seed_idx, n_sims,
                                       np.random.default_rng(random_state),
                                       adj=adj if match_internal_edges else None)
    rankings = _rwr_rankings(rwr_matrix, degree, [seed_idx] + random_sets, scaling)
    neighbours = _neighbour_lists(adj)
    obs_added, obs_connect = _genes_added(neighbours, seed_idx, rankings[0], k)
    null = pd.DataFrame([_genes_added(neighbours, s, r, k) for s, r in zip(random_sets, rankings[1:])],
                        columns=["n_added", "n_to_connect"])
    null.insert(0, "sim", range(n_sims))

    summary = {"n_seeds": len(seed_idx), "seed_internal_edges": _internal_edges(adj, seed_idx),
               "match_internal_edges": match_internal_edges, "k": k,
               "observed_n_added": obs_added, "observed_n_extra": obs_added - k,
               "observed_n_to_connect": obs_connect}
    for stat, observed in (("n_added", obs_added), ("n_to_connect", obs_connect)):
        for name, value in _null_stats(observed, null[stat]).items():
            summary[f"{stat}_{name}"] = value
    return summary, null
