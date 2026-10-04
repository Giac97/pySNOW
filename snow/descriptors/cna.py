import os
from os import write

from itertools import chain

import numpy as np
from scipy.sparse import csr_matrix

try:
    from tqdm import tqdm
except ImportError:
    # If tqdm is not installed, define a dummy tqdm that does nothing.
    def tqdm(iterable, **kwargs):
        return iterable


from snow.descriptors.utils import (
    nearest_neighbours,
    pair_list,
)

def longest_path_or_cycle(neigh_common, neigh_list):
    """
    Find the longest path or cycle in the subgraph induced by a subset of nodes.

    Builds a subgraph from neigh_common using adjacency information from neigh_list,
    then runs a depth-first search (DFS) from each node to find the longest path
    or cycle in the subgraph.

    Parameters
    ----------
    neigh_common : iterable
        Subset of nodes to consider (e.g. common neighbors of two atoms).
    neigh_list : dict
        Full adjacency list of the graph, mapping each node to its neighbors.
        Only edges between nodes in neigh_common are considered.

    Returns
    -------
    longest_chain : int
        Length of the longest path or cycle found in the subgraph.
    """

    graph = {node: set() for node in neigh_common}
    for node in neigh_common:
        for neighbor in neigh_list[node]:
            if neighbor in neigh_common:
                graph[node].add(neighbor)

    def dfs(node, start, visited, path_length):
        visited.add(node)
        max_length = path_length
        is_cycle = False

        for neighbor in graph[node]:
            if neighbor == start and path_length > 1:
                max_length = max(max_length, path_length + 1)
                is_cycle = True
            elif neighbor not in visited:
                current_length, current_is_cycle = dfs(
                    neighbor, start, visited, path_length + 1
                )
                if current_is_cycle:
                    is_cycle = True
                max_length = max(max_length, current_length)

        visited.remove(node)
        return max_length, is_cycle

    longest_length = 0
    for node in neigh_common:
        visited = set()
        length, is_cycle = dfs(node, node, visited, 0)
        longest_length = max(longest_length, length)

    return longest_length


def calculate_cna(
    coords, cut_off, return_pairs=False, pbc=False, box=None
) -> tuple[int, np.ndarray]:
    """perform the common neighbour analysis for the provided coords.

    Automatically finds pairs and assigns a cna signature to each pair. The pairs can
    be returned as tuples of indexes of the coordinates if `return_pair`=True.

    Parameters
    ----------
    coords : np.ndarray
        array containing the coordainates of each atom
    cut_off : float
        cutoff radius for the determination of nearest neighbours. If None, an adaptive cutoff is computed
    return_pairs : bool, default False
        Wether to return an ordered list of the indices of the atoms forming each pair, by default False
    pbc : bool, default False
        whether to use periodic boundary conditions or not.
    box : ndarray, default None
        if pbc are enabled, the simulation box is needed to compute periodic neighbours.

    Returns
    -------
    npairs : int
        number of pairs found
    signatures : np.ndarray
        cna signatures (r,s,t) for each found pair in a (n_pairs, 3) array
    pairs : list
        the indexes of atoms in pairs corresponding to the computed cna signatures. Only returned if `return_pairs`=True
    """

    neigh_list = nearest_neighbours(
        coords=coords, cut_off=cut_off, pbc=pbc, box=box
    )
    pairs = pair_list(
        coords=coords, cut_off=cut_off, pbc=pbc, box=box
    )

    r = np.zeros(len(pairs))
    s = np.zeros(len(pairs))
    t = np.zeros(len(pairs))

    if return_pairs:
        ret_pair = []

    for i, p in enumerate(pairs):
        neigh_1 = neigh_list[p[0]]
        neigh_2 = neigh_list[p[1]]
        neigh_common = np.intersect1d(neigh_1, neigh_2)
        if return_pairs:
            ret_pair.append(p)

        # Calculate r and s
        r[i] = len(neigh_common)
        s_i = 0
        for j in neigh_common:
            for n in neigh_list[j]:
                if n in neigh_common:
                    s_i += 1
        s[i] = s_i / 2

        # Calculate the longest chain length
        t[i] = longest_path_or_cycle(neigh_common, neigh_list)

    cna = np.column_stack((r, s, t))

    if return_pairs:
        return len(pairs), cna, ret_pair
    else:
        return len(pairs), cna


def calculate_cna_fast(
    coords, cut_off, return_pairs=False, pbc=False, box=None, display_progress=False
):
    """
    Faster version of calculate_cna that precomputes neighbor sets.

    performs common neighbour analysis with a faster algorithm, useful for N>1e5 atoms.
    This method avoids scanning the entire pair list for every atom. 

    Parameters
    ----------
    coords : ndarray
        array containing the coordinates of atoms in the system
    cut_off : float
        cutoff radius for the determination of nearest neighbors. If None, an adaptive cutoff is computed
    return_pair : bool, default False
        Whether to return an ordered list of the indices of the atoms forming a given pair, by default False
    pbc : bool, default False
        whether to use periodic boundary conditions or not.
    box : ndarray, default None
        if pbc are enabled, the simulation box is needed to compute periodic neighbours.
    display_progress: bool, default False
        Wheter to display a progress bar - needs the tqdm library

    Returns
    -------
    tuple
    npairs : int
        number of pairs found
    signatures : np.ndarray
        cna signatures (r,s,t) for each found pair in a (n_pairs, 3) array
    pairs : list
        the indexes of atoms in pairs corresponding to the computed cna signatures. Only returned if `return_pairs`=True
    """

    # Get neighbor list and pair list
    neigh_list = nearest_neighbours(
        coords=coords, cut_off=cut_off, pbc=pbc, box=box
    )
    pairs = pair_list(
        coords=coords, cut_off=cut_off, pbc=pbc, box=box
    )

    r, s, t = _pair_signatures(neigh_list, pairs, display_progress)

    cna = np.column_stack((r, s, t))
    if return_pairs:
        return len(pairs), cna, list(pairs)
    return len(pairs), cna


def _adjacency(neigh_list):
    """Sparse (CSR) adjacency matrix A with A[i, k] = 1 if k is in neigh_list[i]."""
    n = len(neigh_list)
    lengths = np.fromiter((len(nb) for nb in neigh_list), dtype=np.int64, count=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    indices = np.fromiter(chain.from_iterable(neigh_list), dtype=np.int64, count=indptr[-1])
    adj = csr_matrix((np.ones(len(indices), dtype=np.int32), indices, indptr), shape=(n, n))
    adj.sum_duplicates()
    adj.data[:] = 1
    return adj


def _t_is_determined(r, s, degree_hist, symmetric):
    """Whether the (r, s, local degree sequence) of a common-neighbour graph fixes its isomorphism class.

    The longest chain t only depends on the isomorphism class of the (undirected) common-neighbour graph.
    The degree sequence determines the graph up to isomorphism for graphs with up to 4 nodes, for graphs
    with at most one bond, and for 2-regular graphs on 5 nodes (the 5-ring of icosahedral environments).
    """
    if not symmetric:
        return False
    return r <= 4 or s <= 1 or (r == 5 and degree_hist[2] == 5)


def _pair_signatures(neigh_list, pairs, display_progress=False, chunk_size=50000):
    """CNA (r, s, t) of every pair, vectorized with sparse matrix products.

    r (number of common neighbours) and s (bonds among them) are computed for all pairs at once.
    The longest chain t is computed with `longest_path_or_cycle` once for every group of pairs whose
    common-neighbour graphs are guaranteed to be isomorphic, and pair by pair (memoized on the
    graph) otherwise, so the result is identical to a pair-by-pair evaluation.
    """
    n_pairs = len(pairs)
    r = np.zeros(n_pairs, dtype=int)
    s = np.zeros(n_pairs, dtype=float)
    t = np.zeros(n_pairs, dtype=float)
    if n_pairs == 0:
        return r, s, t

    adj = _adjacency(neigh_list)
    adj_t = adj.T.tocsr()
    symmetric = (adj != adj_t).nnz == 0
    pair_arr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

    t_by_class = {}   # (r, 2s, degree histogram) -> t, for classes fixed by the degree sequence
    t_by_graph = {}   # exact local graph -> t, for the other pairs

    starts = range(0, n_pairs, chunk_size)
    if display_progress:
        starts = tqdm(starts, desc="Processing pairs")
    for start in starts:
        stop = min(start + chunk_size, n_pairs)
        p0, p1 = pair_arr[start:stop, 0], pair_arr[start:stop, 1]

        # common neighbours of each pair: one row per pair, one column per common neighbour
        common = adj[p0].multiply(adj[p1]).tocsr()
        common.eliminate_zeros()
        common.sort_indices()
        r_chunk = np.diff(common.indptr)

        # local degree of each common neighbour k inside the common-neighbour set: |N(k) & C|
        degrees = (common @ adj_t).multiply(common).tocsr()
        degrees.eliminate_zeros()
        degrees.sort_indices()
        s_chunk = np.asarray(degrees.sum(axis=1)).ravel() / 2.

        r[start:stop] = r_chunk
        s[start:stop] = s_chunk

        # histogram of the local degrees of each pair (degree-0 nodes are implicit from r)
        n_rows = stop - start
        max_deg = int(degrees.data.max()) if degrees.nnz else 0
        hist = np.zeros((n_rows, max(max_deg + 1, 3)), dtype=np.int64)
        rows = np.repeat(np.arange(n_rows), np.diff(degrees.indptr))
        np.add.at(hist, (rows, degrees.data.astype(np.int64)), 1)
        hist[:, 0] = r_chunk - np.diff(degrees.indptr)

        keys = np.column_stack((r_chunk, np.rint(2 * s_chunk).astype(np.int64), hist))
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        for u, key in enumerate(uniq):
            members = np.flatnonzero(inverse == u)
            r_u, two_s_u, hist_u = int(key[0]), int(key[1]), key[2:]
            if _t_is_determined(r_u, two_s_u / 2, hist_u, symmetric):
                class_key = tuple(key)
                if class_key not in t_by_class:
                    row = members[0]
                    nodes = common.indices[common.indptr[row]:common.indptr[row + 1]]
                    t_by_class[class_key] = longest_path_or_cycle(nodes, neigh_list)
                t[start + members] = t_by_class[class_key]
            else:
                for row in members:
                    nodes = common.indices[common.indptr[row]:common.indptr[row + 1]]
                    graph_key = _local_graph_key(nodes, neigh_list)
                    if graph_key not in t_by_graph:
                        t_by_graph[graph_key] = longest_path_or_cycle(nodes, neigh_list)
                    t[start + row] = t_by_graph[graph_key]
    return r, s, t


def _local_graph_key(nodes, neigh_list):
    """Hashable description of the directed graph induced by `nodes`, with nodes relabelled 0..k-1."""
    local = {node: k for k, node in enumerate(nodes.tolist())}
    edges = sorted((local[a], local[b]) for a in local for b in neigh_list[a] if b in local)
    return len(local), tuple(edges)


def cna_peratom(
    coords: np.ndarray,
    cut_off: float,
    pbc: bool = False,
    box: np.ndarray = None
):
    """
    Optimized per-atom CNA calculation. 
    
    Computes the cna signatures for all pairs in the system, and assign to each atom the list of 
    signatures it participates to.
    

    Parameters
    ----------
    coords : np.ndarray
        Array containing the coordinates of the atoms in your system.
    cut_off : float
        Cutoff radius for nearest-neighbor determination. If None, an adaptive cutoff is computed
    pbc : bool, default False
        Whether to use or not periodic boundary conditions
    box : np.ndarray, default None
        Simulation box. Only needed if you enable PBC

    Returns
    -------
    list of tuple[np.ndarray, np.ndarray]
        For each atom, a tuple (unique_signatures, counts) representing the unique
        CNA signatures from all pairs involving that atom and their respective counts.
    """
    # Compute CNA signatures and the corresponding pair list
    _, cna, pair_list = calculate_cna_fast(
        coords=coords,
        cut_off=cut_off,
        return_pairs=True,
        pbc=pbc,
        box = box
    )
    return _signatures_by_atom(cna, pair_list, len(coords))


def _signatures_by_atom(cna, pairs, num_atoms):
    """For each atom, the unique signatures of the pairs it belongs to (sorted as np.unique) and their counts."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    atom = np.concatenate((pairs[:, 0], pairs[:, 1]))
    sig = np.concatenate((cna, cna)) if len(cna) else np.zeros((0, 3))

    # sort by atom, then lexicographically by signature, and run-length encode
    order = np.lexsort((sig[:, 2], sig[:, 1], sig[:, 0], atom))
    atom, sig = atom[order], sig[order]
    new_run = np.ones(len(atom), dtype=bool)
    new_run[1:] = (atom[1:] != atom[:-1]) | np.any(sig[1:] != sig[:-1], axis=1)
    run_start = np.flatnonzero(new_run)
    run_atom = atom[run_start]
    run_sig = sig[run_start]
    run_count = np.diff(np.append(run_start, len(atom)))

    # split the runs per atom
    bounds = np.searchsorted(run_atom, np.arange(num_atoms + 1))
    cna_atom = []
    for i in range(num_atoms):
        a, b = bounds[i], bounds[i + 1]
        if a < b:
            cna_atom.append((run_sig[a:b], run_count[a:b]))
        else:
            # If no pairs include atom i, return empty arrays.
            cna_atom.append((np.array([]), np.array([])))
    return cna_atom


# Known per-atom CNA patterns (CNAP): (signatures (r, s, t), number of pairs with each signature) -> structure ID
# (see README.md for the ID-structure mapping; the names are in snow.gui.core.modifiers.CNA_PATTERNS)
CNAP_PATTERNS = [
    # n_sigs == 1
    ((([5, 5, 5],), (12,)), 5),
    (([[4, 2, 1]], (12,)), 4),
    # n_sigs == 2
    (([[4, 2, 2], [5, 5, 5]], (10, 2)), 3),
    (([[4, 2, 1], [3, 1, 1]], (3, 6)), 15),
    (([[2, 1, 1], [4, 2, 1]], (4, 1)), 11),
    (([[2, 1, 1], [4, 2, 1]], (4, 4)), 12),
    (([[3, 2, 2], [5, 5, 5]], (5, 1)), 14),
    (([[4, 2, 1], [4, 2, 2]], (6, 6)), 16),
    # n_sigs == 3
    (([[1, 0, 0], [2, 1, 1], [4, 2, 2]], (2, 2, 2)), 6),
    (([[2, 0, 0], [3, 1, 1], [4, 2, 1]], (2, 4, 1)), 8),
    (([[2, 1, 1], [3, 1, 1], [4, 2, 1]], (3, 2, 2)), 10),
    (([[3, 1, 1], [3, 2, 2], [4, 2, 2]], (4, 2, 2)), 13),
    (([[2, 1, 1], [3, 1, 1], [4, 2, 1]], (1, 4, 5)), 17),
    # n_sigs == 4
    (([[1, 0, 0], [2, 1, 1], [3, 2, 2], [4, 2, 2]], (1, 2, 1, 1)), 1),
    (([[2, 0, 0], [2, 1, 1], [3, 1, 1], [4, 2, 1]], (1, 2, 2, 1)), 2),
    (([[3, 0, 0], [3, 1, 1], [4, 2, 1], [4, 2, 2]], (2, 4, 2, 2)), 9),
    (([[4, 2, 1], [4, 2, 2], [4, 3, 3], [5, 4, 4]], (4, 4, 2, 2)), 18),
    # n_sigs == 5
    (
        (
            [[2, 0, 0], [3, 0, 0], [3, 1, 1], [3, 2, 2], [4, 2, 2]],
            (2, 1, 2, 1, 1),
        ),
        7,
    ),
]


def pattern_key(sigs, counts):
    """Canonical, hashable description of an atomic environment: ((r, s, t, count), ...) sorted by signature."""
    return tuple(sorted((int(a), int(b), int(c), int(n)) for (a, b, c), n in zip(np.asarray(sigs).reshape(-1, 3),
                                                                                 np.asarray(counts).ravel())))


def pattern_string(key) -> str:
    """Readable environment, e.g. '12[4,2,1]' or '10[4,2,2] 2[5,5,5]' (number of pairs and their signature)."""
    return " ".join(f"{n}[{r},{s},{t}]" for r, s, t, n in key) if key else "none"


def parse_pattern(text: str):
    """Inverse of pattern_string: '10[4,2,2] 2[5,5,5]' -> key."""
    import re
    items = re.findall(r"(\d+)\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", text)
    if not items:
        raise ValueError(f"Cannot read the CNA pattern '{text}': use e.g. 12[4,2,1] or 10[4,2,2] 2[5,5,5]")
    return tuple(sorted((int(r), int(s), int(t), int(n)) for n, r, s, t in items))


_KNOWN = {pattern_key(sigs, counts): sid for (sigs, counts), sid in CNAP_PATTERNS}


def match_cnap(sigs, counts, extra=None) -> int:
    """Structure ID of an environment: built-in patterns, then `extra` ({key: id}, e.g. user patterns), else 0."""
    key = pattern_key(sigs, counts)
    if key in _KNOWN:
        return _KNOWN[key]
    if extra:
        return int(extra.get(key, 0))
    return 0


def cnap_peratom(
    coords: np.ndarray,
    cut_off: float,
    pbc: bool = False,
    box: np.ndarray = None,
    display_progress: bool = False,
    extra: dict = None,
    return_keys: bool = False):
    """
    Computes the per-atom CNA patterns and assigns an integer structure ID.

    Tries to match the cna per atom patterns to known patterns in a database for atomic 
    environment characterization (see README.md for ID-structure mapping).

    Parameters
    ----------
    coords : np.ndarray
        (N, 3) array with atomic coordinates
    cut_off : float
        Cutoff radius for neighbor determination. If None, an adaptive cutoff is used
    pbc : bool, default False
        Whether to use or not periodic boundary conditions
    box : np.ndarray, default None
        Simulation box. Only needed if you enable PBC
    display_progress: bool, default False
        Wheter to display a progress bar - needs the tqdm optional dependency library.
    extra : dict, optional
        additional patterns {pattern_key: ID} (e.g. named by the user), used for environments that are not built in
    return_keys : bool, default False
        also return the environment of every atom (see `pattern_key` / `pattern_string`)

    Returns
    -------
    pattenrs_ids : np.ndarray
        Array of (integers) structure IDs per atom
    keys : list
        environment of every atom, only with return_keys=True
    """

    # Compute CNA info
    cna = cna_peratom(coords, cut_off, pbc=pbc, box=box)
    n_atoms = len(coords)
    cna_atom = np.zeros(n_atoms, dtype=int)

    # --- Process atoms ---
    iterator = tqdm(range(n_atoms), desc="Processing CNA patterns") if display_progress \
            else range(n_atoms)
    matched = {}  # identical environments are matched only once
    keys = [()] * n_atoms
    for i in iterator:
        sigs = np.array(cna[i][0])
        counts = np.array(cna[i][1]).flatten()

        if len(sigs) == 0:
            continue

        raw = (sigs.tobytes(), counts.tobytes())
        if raw not in matched:
            matched[raw] = (match_cnap(sigs, counts, extra), pattern_key(sigs, counts))
        cna_atom[i], keys[i] = matched[raw]

    if return_keys:
        return cna_atom, keys
    return cna_atom

def write_cna(
    frame,
    len_pair,
    cna,
    pair_list,
    file_path='./',
    signature=True,
    cna_unique=True
):
    """
    export cna analysis to files in .csv format

    save to file the indexes of atoms making up a pair and their signature (if `signature`=True).
    save to file the unique cna signatures, and their occurrence wrt to the total number as a percentage
    Note that if `frame`==0, previous files named 'signatures.csv' and 'cna_unique.csv' will be flushed.

    Parameters
    ----------
    frame : int
        config frame id, mostly for reference (and written to file)
    len_pair : int
        number of pairs in the system
    cna : np.ndarray
        array of the (previously computed) cna signatures
    pair_list: list
        list of lists of atomic indexes, to label atoms making up pairs
    file_path : str, default './'
        folder to write output files in
    signature: bool, default True
        write cna signatures together with corresponding pair indexes in a signatures.csv file
    cna_unique : bool, default True
        write unique cna signatures and their occurrence (as a percentage) in a cna_unique.csv file
    """
    #remove old files
    if frame == 0 and os.path.exists(file_path + "signatures.csv") and signature:
        os.remove(file_path + "signatures.csv")

    if frame == 0 and os.path.exists(file_path + "cna_unique.csv") and cna_unique:
        os.remove(file_path + "cna_unique.csv")

    #len_pair = len(cna)
    perc = 100 * np.unique(cna, axis=0, return_counts=True)[1] / len_pair

    if signature == True:

        with open(file_path + "signatures.csv", "a") as f:
            f.write(f"\n{frame}\n")

            for i, p in enumerate(pair_list):
                f.write(f"{p[0]}, {p[1]}, {cna[i]}\n")

    if cna_unique == True:
        with open(file_path + "cna_unique.csv", "a") as f:
            f.write(f"\n{frame}\n")

            for i, p in enumerate(perc):
                f.write(
                    #f"{np.unique(cna, axis=0, return_counts=True)[0][i]}, {np.unique(cna, axis=0, return_counts=True)[1][i]},{p}\n"
                    f"{p}, {np.unique(cna, axis=0, return_counts=True)[0][i]},\n" #percentage and signature
                )