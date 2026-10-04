"""Decomposition of metal-organic frameworks into building blocks (metal nodes / SBUs and organic linkers), the
underlying net (topology), removal of free solvent and structural sanity checks.

Nodes are the metal atoms with their first coordination shell and the carboxylate-like carbons bonded to two shell
atoms (so that a Cu paddlewheel or a Zn4O(CO2)6 cluster is one node); linkers are the remaining connected
fragments. In the net, nodes are vertices; linkers joining two nodes are edges, linkers joining three or more nodes
are vertices too (branch points). Coordination sequences identify common nets (RCSR symbols).
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from snow.porous.periodic import METALS, bonds, components

# coordination sequences (shells 1-5) of common uninodal nets (RCSR)
KNOWN_NETS = {
    (6, 18, 38, 66, 102): "pcu",
    (4, 12, 24, 42, 64): "dia",
    (4, 8, 12, 16, 20): "sql",
    (3, 6, 9, 12, 15): "hcb",
    (12, 42, 92, 162, 252): "fcu",
    (8, 26, 56, 98, 152): "bcu",
    (3, 6, 12, 24, 35): "srs",
    (4, 12, 28, 50, 76): "nbo",
    (4, 10, 20, 34, 52): "sod",
    (4, 12, 30, 52, 80): "qtz",
    (6, 12, 18, 24, 30): "hxl",
    (2, 2, 2, 2, 2): "chain",
}


@dataclass
class Decomposition:
    block: np.ndarray                 # per atom: building block index (-1 solvent)
    kind: np.ndarray                  # per atom: 'node', 'linker', 'solvent'
    blocks: list = field(default_factory=list)      # [{'kind', 'atoms', 'formula', 'dimensionality', ...}]
    net_vertices: list = field(default_factory=list)  # [(block index, degree)]
    net_edges: list = field(default_factory=list)     # [(vertex a, vertex b, shift)]
    coordination_sequences: dict = field(default_factory=dict)
    topology: str = ""

    def table(self):
        """Rows (index, kind, formula, atoms, connections) of the building blocks."""
        return [(k, b["kind"], b["formula"], len(b["atoms"]), b.get("connections", 0))
                for k, b in enumerate(self.blocks)]


def formula(elements):
    c = Counter(elements)
    order = ["C", "H"] + sorted(e for e in c if e not in ("C", "H"))
    return "".join(f"{e}{c[e] if c[e] > 1 else ''}" for e in order if e in c)


def solvent_atoms(elements, positions, cell, bond_list=None, max_atoms=60):
    """Free (non-bonded to the framework) molecules and isolated atoms: components of dimensionality 0 without
    metals and with at most `max_atoms` atoms (or single atoms). Returns a boolean mask."""
    el = np.asarray(elements).astype(str)
    i, j, s, _ = bond_list if bond_list is not None else bonds(el, positions, cell)
    labels, dims = components(len(el), i, j, s)
    mask = np.zeros(len(el), bool)
    for k, d in dims.items():
        members = labels == k
        if d == 0 and (members.sum() == 1 or (members.sum() <= max_atoms and not any(e in METALS for e in el[members]))):
            mask |= members
    return mask


def decompose(elements, positions, cell, remove_solvent=True):
    el = np.asarray(elements).astype(str)
    n = len(el)
    i, j, s, pos = bonds(el, positions, cell)
    adjacency = [[] for _ in range(n)]
    for a, b, sh in zip(i, j, s):
        adjacency[a].append((b, sh))
        adjacency[b].append((a, -sh))
    solvent = solvent_atoms(el, pos, cell, (i, j, s, pos)) if remove_solvent else np.zeros(n, bool)
    metal = np.array([e in METALS for e in el]) & ~solvent
    node = metal.copy()
    for a in np.flatnonzero(metal):                       # first coordination shell
        for b, _ in adjacency[a]:
            if not metal[b] and not solvent[b]:
                node[b] = True
    shell = node & ~metal
    for a in range(n):                                    # carboxylate-like carbons (two shell neighbours)
        if el[a] == "C" and not node[a] and sum(shell[b] for b, _ in adjacency[a]) >= 2:
            node[a] = True
    kind = np.where(solvent, "solvent", np.where(node, "node", "linker")).astype(object)

    def sub_components(mask):
        keep = mask[i] & mask[j]
        lab, dims, image = components(n, i[keep], j[keep], s[keep], return_images=True)
        return lab, dims, image

    node_lab, node_dims, node_img = sub_components(node)
    link_lab, link_dims, link_img = sub_components(~node & ~solvent)
    block = np.full(n, -1)
    blocks = []
    remap = {}
    for a in range(n):
        if solvent[a]:
            continue
        key = ("node", node_lab[a]) if node[a] else ("linker", link_lab[a])
        if key not in remap:
            remap[key] = len(blocks)
            dims = node_dims if node[a] else link_dims
            blocks.append({"kind": key[0], "atoms": [], "dimensionality": dims[key[1]]})
        block[a] = remap[key]
        blocks[remap[key]]["atoms"].append(a)
    image = np.where(node[:, None], node_img, link_img)
    # connections linker -> node with the image shift of the node relative to the linker frame
    links = {}
    for a, b, sh in zip(i, j, s):
        for x, y, t in ((a, b, sh), (b, a, -sh)):
            if not node[x] and node[y] and not solvent[x]:
                shift = tuple(int(v) for v in image[x] + t - image[y])
                links.setdefault(block[x], set()).add((block[y], shift))
    # fragments bound to a single node: small ones (μ-OH hydrogens, halides) belong to the node, larger ones are
    # terminal ligands (coordinated solvent, capping groups); neither is an edge of the net
    for lk, targets in list(links.items()):
        if len(targets) == 1:
            (nb, _), = targets
            if len(blocks[lk]["atoms"]) <= 3:
                blocks[nb]["atoms"] += blocks[lk]["atoms"]
                blocks[lk]["kind"] = "merged"
                for a in blocks[lk]["atoms"]:
                    block[a] = nb
                    kind[a] = "node"
            else:
                blocks[lk]["kind"] = "terminal"
            del links[lk]
    vertices, edges = [], []
    vid = {}
    for k, b in enumerate(blocks):
        if b["kind"] == "node":
            vid[k] = len(vertices)
            vertices.append(k)
    for lk, targets in links.items():
        targets = sorted(targets)
        blocks[lk]["connections"] = len(targets)
        if len(targets) == 2:
            (na, sa), (nb, sb) = targets
            edges.append((vid[na], vid[nb], tuple(np.subtract(sb, sa))))
        elif len(targets) > 2:
            vid[lk] = len(vertices)
            vertices.append(lk)
            for nb, sb in targets:
                edges.append((vid[lk], vid[nb], tuple(sb)))
    for k in vid:
        if blocks[k]["kind"] == "node":     # an edge to another image of the same node counts twice
            blocks[k]["connections"] = sum((e[0] == vid[k]) + (e[1] == vid[k]) for e in edges)
    # drop the merged fragments and renumber the blocks
    keep = [k for k, b in enumerate(blocks) if b["kind"] != "merged"]
    new_index = {k: m for m, k in enumerate(keep)}
    block = np.array([new_index.get(b, -1) if b >= 0 else -1 for b in block])
    vertices = [new_index[v] for v in vertices]
    blocks = [blocks[k] for k in keep]
    for b in blocks:
        b["formula"] = formula(el[b["atoms"]].tolist())
        if b["kind"] == "node":
            b["metals"] = formula([e for e in el[b["atoms"]] if e in METALS])
    dec = Decomposition(block, kind, blocks, [(v, 0) for v in vertices], edges)
    degree = Counter()
    for a, b, _ in edges:
        degree[a] += 1
        degree[b] += 1
    dec.net_vertices = [(v, degree[k]) for k, v in enumerate(vertices)]
    if edges:
        dec.coordination_sequences = {k: coordination_sequence(len(vertices), edges, k)
                                      for k in range(len(vertices))}
        dec.topology = identify(dec)
    return dec


def coordination_sequence(n_vertices, edges, start, shells=5):
    """Number of vertices at topological distance 1..shells from `start` in the periodic net."""
    adjacency = [[] for _ in range(n_vertices)]
    for a, b, sh in edges:
        sh = np.asarray(sh, int)
        adjacency[a].append((b, tuple(sh)))
        adjacency[b].append((a, tuple(-sh)))
    origin = (start, (0, 0, 0))
    seen = {origin}
    frontier = [origin]
    out = []
    for _ in range(shells):
        new = []
        for v, img in frontier:
            for w, sh in adjacency[v]:
                state = (w, tuple(np.add(img, sh)))
                if state not in seen:
                    seen.add(state)
                    new.append(state)
        out.append(len(new))
        frontier = new
    return tuple(out)


def identify(dec):
    """RCSR symbol for nets whose vertices all have a known coordination sequence; else a description such as
    '(3,4)-c net'."""
    seqs = set(dec.coordination_sequences.values())
    if len(seqs) == 1:
        seq = seqs.pop()
        if seq in KNOWN_NETS:
            return KNOWN_NETS[seq]
        return f"{seq[0]}-c net (CS {', '.join(map(str, seq))})"
    degrees = tuple(sorted({d for _, d in dec.net_vertices}))
    hints = {(3, 4): "tbo, pto", (3, 6): "spn, pyr, rtl", (4, 8): "flu, scu, csq", (3, 12): "ttt",
             (4, 6): "stp, she", (6, 8): "soc", (4, 12): "ftw"}
    text = f"({','.join(map(str, degrees))})-c net"
    return text + (f" (e.g. {hints[degrees]})" if degrees in hints else "")


def checks(elements, positions, cell):
    """Simple sanity checks of a framework: list of (severity, message, atom indices)."""
    el = np.asarray(elements).astype(str)
    i, j, s, pos = bonds(el, positions, cell, tolerance=0.45)
    cn = np.bincount(np.concatenate([i, j]), minlength=len(el))
    is_metal = np.array([e in METALS for e in el])
    nonmetal = ~is_metal[j] & ~is_metal[i]
    cn_org = np.bincount(np.concatenate([i[nonmetal], j[nonmetal]]), minlength=len(el))   # bonds to non-metals
    out = []
    from snow.porous.periodic import neighbor_pairs
    ci, cj, cs, _ = neighbor_pairs(pos, cell, 0.8)
    if len(ci):
        out.append(("error", f"{len(ci)} pair(s) of atoms closer than 0.8 Å (overlapping, disorder not resolved)",
                    sorted(set(ci.tolist()) | set(cj.tolist()))))
    for element, maximum, minimum in (("C", 4, 2), ("H", 1, 1), ("N", 4, 1), ("O", 2, 1)):
        over = np.flatnonzero((el == element) & (cn_org > maximum))
        if len(over):
            out.append(("warning", f"{len(over)} over-coordinated {element} (more than {maximum} bonds to "
                                   "non-metals)", over.tolist()))
        under = np.flatnonzero((el == element) & (cn < minimum))
        if len(under):
            out.append(("warning", f"{len(under)} {element} with fewer than {minimum} bond(s) (missing atoms or "
                                   "hydrogens?)", under.tolist()))
    isolated = np.flatnonzero(cn == 0)
    if len(isolated):
        out.append(("warning", f"{len(isolated)} isolated atom(s) (solvent, counter-ions or disorder)", isolated.tolist()))
    solvent = solvent_atoms(el, pos, cell, (i, j, s, pos))
    if solvent.any():
        out.append(("info", f"{int(solvent.sum())} atom(s) in free solvent molecules", np.flatnonzero(solvent).tolist()))
    metals = np.flatnonzero([e in METALS for e in el])
    low = [m for m in metals if cn[m] <= 4]
    if len(low):
        out.append(("info", f"{len(low)} metal atom(s) with coordination ≤ 4 (open metal sites?)", low))
    labels, dims = components(len(el), i, j, s)
    framework = [k for k, d in dims.items() if d == 3]
    if not framework:
        out.append(("warning", "No 3D-connected framework (layers, chains or molecules only)", []))
    elif len(framework) > 1:
        out.append(("info", f"{len(framework)} interpenetrated 3D nets", []))
    return out
