"""
Detect fraud rings from transaction-network structure.

Key insight: a laundering ring cycles money among its members, so every
member can reach every other member by following transactions -- they form
a STRONGLY CONNECTED COMPONENT (SCC). Normal accounts transact one-way
(pay a merchant, pay a hub) and almost never sit in a cycle, so their SCCs
are trivial (size 1).

So the detector is structural and principled:
  1. find strongly connected components of the directed transaction graph
  2. any SCC of size >= 3 is a candidate ring
  3. confirm with internal density (rings are far denser than chance)
  4. score the flagged accounts against ground-truth ring labels
"""
import json
import os

import networkx as nx
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MIN_RING = 3


def build_graph(tx):
    G = nx.DiGraph()
    for r in tx.itertuples(index=False):
        if G.has_edge(r.src, r.dst):
            G[r.src][r.dst]["weight"] += r.amount
        else:
            G.add_edge(r.src, r.dst, weight=r.amount)
    return G


def internal_density(G, nodes):
    sub = G.subgraph(nodes)
    n = len(nodes)
    possible = n * (n - 1)
    return sub.number_of_edges() / possible if possible else 0


def main():
    tx = pd.read_csv(f"{ROOT}/src/transactions.csv")
    labels = pd.read_csv(f"{ROOT}/src/ring_labels.csv")
    ring_set = set(labels["account"])

    G = build_graph(tx)

    # 1-2. strongly connected components of size >= MIN_RING
    sccs = [c for c in nx.strongly_connected_components(G) if len(c) >= MIN_RING]

    # 3. confirm density (rings cycle internally => high density)
    rings = [sorted(c) for c in sccs if internal_density(G, c) >= 0.15]
    flagged = set().union(*rings) if rings else set()

    # 4. evaluation
    tp = len(flagged & ring_set)
    fp = len(flagged - ring_set)
    fn = len(ring_set - flagged)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    report = {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "rings_detected": len(rings),
        "accounts_flagged": len(flagged),
        "true_ring_accounts": len(ring_set),
        "total_accounts": G.number_of_nodes(),
        "total_transactions": len(tx),
        "ring_sizes_detected": sorted(len(r) for r in rings),
        "avg_ring_internal_density": round(
            float(np.mean([internal_density(G, r) for r in rings])), 3) if rings else 0,
    }
    os.makedirs(f"{ROOT}/artifacts", exist_ok=True)
    pd.DataFrame({"account": sorted(flagged)}).to_csv(
        f"{ROOT}/artifacts/flagged_accounts.csv", index=False)
    with open(f"{ROOT}/artifacts/report.json", "w") as f:
        json.dump(report, f, indent=2)
    if rings:
        biggest = max(rings, key=len)
        nx.write_graphml(nx.DiGraph(G.subgraph(biggest)),
                         f"{ROOT}/artifacts/example_ring.graphml")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
