"""Sequence-string parsing (port of configurations/parse_topology.jl).

The parser runs with Julia's 1-based counters internally (so the odd
bookkeeping of ``children`` is reproduced exactly) and converts every index to
0-based at the end.
"""

from __future__ import annotations

from .structures import TopologyStruct


def _isletter(c: str) -> bool:
    return c.isalpha()


def parse_topology(sequence: str) -> TopologyStruct:
    """Parse ``"ABC"``, ``"A(BC)"``, ``"A(BC)2"`` ... into a :class:`TopologyStruct`."""
    indices: list[int] = []
    levels: list[list[int]] = []
    children: list[list[int]] = []
    parents: list[list[int]] = []
    monomer_list: list[str] = []
    sequ_bonds: list[tuple[int, int]] = []

    current_index = [0]
    last_linear_index = [0]

    def find_matching_parenthesis(seq: str) -> int:
        # returns the 1-based position of the matching ')' (seq[0] is '(')
        balance = 1
        for j in range(1, len(seq)):
            if seq[j] == "(":
                balance += 1
            elif seq[j] == ")":
                balance -= 1
            if balance == 0:
                return j + 1
        raise ValueError(f"Unmatched parenthesis in: {seq}")

    def recurse(subseq: str, current_level: int, parent_index: int) -> None:
        char = subseq[0]
        if _isletter(char):
            current_index[0] += 1
            ci = current_index[0]
            monomer_list.append(char)
            if current_level > len(levels):
                levels.append([])
            indices.append(ci)
            levels[current_level - 1].append(ci)

            if parent_index == 0:
                children.append([])
                parents.append([])
            else:
                if parent_index > len(children):
                    children.append([ci])
                else:
                    children[parent_index - 1].append(ci)
                if ci > len(parents):
                    parents.append([parent_index])
                else:
                    parents[ci - 1].append(parent_index)

            if last_linear_index[0] != 0:
                sequ_bonds.append((last_linear_index[0], ci))
            last_linear_index[0] = ci

            if len(subseq) > 1:
                recurse(subseq[1:], current_level + 1, ci)
            else:
                children.append([])
        elif char == "(":
            end_index = find_matching_parenthesis(subseq)  # 1-based
            group = subseq[1:end_index - 1]
            remaining = subseq[end_index:]
            multiplier = 1
            if remaining and remaining[0].isdigit():
                i = 0
                while i < len(remaining) and remaining[i].isdigit():
                    i += 1
                multiplier = int(remaining[:i])
                remaining = remaining[i:]
            for _ in range(multiplier):
                recurse(group, current_level, parent_index)
            if remaining:
                recurse(remaining, current_level, parent_index)
        else:
            raise ValueError(f"Not a recognized character: {char}")

    recurse(sequence, 1, 0)

    # --- convert to 0-based -------------------------------------------------
    n = len(parents)
    indices0 = [i - 1 for i in indices]
    children0 = [[c - 1 for c in ch] for ch in children]
    parents0 = [[p - 1 for p in pa] for pa in parents]
    levels0 = [[i - 1 for i in lv] for lv in levels]
    bonds0 = [(a - 1, b - 1) for (a, b) in sequ_bonds]
    paths = compute_all_paths(parents0)
    del n
    return TopologyStruct("".join(monomer_list), indices0, children0, parents0,
                          levels0, bonds0, paths)


def get_parent(parents, node: int):
    p = parents[node]
    if not p:
        return None
    if len(p) != 1:
        raise ValueError(f"Node {node} has {len(p)} parents; expected at most 1.")
    return p[0]


def ancestor_chain(parents, node: int):
    chain = []
    current = node
    while current is not None:
        chain.append(current)
        current = get_parent(parents, current)
    return chain


def compute_path(parents, i: int, j: int):
    if i == j:
        return [i]
    chain_i = ancestor_chain(parents, i)
    chain_j = ancestor_chain(parents, j)
    pos_i = {node: k for k, node in enumerate(chain_i)}
    pos_i_lca = pos_j_lca = None
    for k, node in enumerate(chain_j):
        if node in pos_i:
            pos_j_lca = k
            pos_i_lca = pos_i[node]
            break
    if pos_i_lca is None:
        raise ValueError(f"No common ancestor found between nodes {i} and {j}.")
    up_path = chain_i[: pos_i_lca + 1]
    down_path = list(reversed(chain_j[:pos_j_lca]))
    return up_path + down_path


def compute_all_paths(parents):
    n = len(parents)
    paths = [[None] * n for _ in range(n)]
    for i in range(n):
        paths[i][i] = [i]
        for j in range(i + 1, n):
            p = compute_path(parents, i, j)
            paths[i][j] = p
            paths[j][i] = list(reversed(p))
    return paths
