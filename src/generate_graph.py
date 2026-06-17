"""
Generate a money-transfer transaction network.

Most accounts behave normally: sparse, tree-like transfers to a few
counterparties. Hidden among them are a handful of FRAUD RINGS -- small
groups of accounts that cycle money densely among themselves (layering),
the structural signature of money laundering.

Ground truth: which accounts belong to a ring. The detector in
src/detect_rings.py must recover them from structure alone.
"""
import os

import networkx as nx
import numpy as np
import pandas as pd

RNG = np.random.default_rng(13)
HERE = os.path.dirname(os.path.abspath(__file__))

N_ACCOUNTS = 2000
N_NORMAL_TX = 6000
N_RINGS = 8
RING_SIZE_RANGE = (5, 9)


def generate():
    edges = []           # (src, dst, amount)
    ring_members = set()

    # ---- normal activity: sparse, mostly to a few hubs ----
    hubs = RNG.choice(N_ACCOUNTS, 40, replace=False)
    for _ in range(N_NORMAL_TX):
        src = int(RNG.integers(0, N_ACCOUNTS))
        dst = int(RNG.choice(hubs)) if RNG.random() < 0.5 else int(RNG.integers(0, N_ACCOUNTS))
        if src != dst:
            edges.append((src, dst, round(float(RNG.uniform(10, 2000)), 2)))

    # ---- fraud rings: dense internal cycling ----
    next_id = N_ACCOUNTS
    for _ in range(N_RINGS):
        size = int(RNG.integers(*RING_SIZE_RANGE))
        members = list(range(next_id, next_id + size))
        next_id += size
        ring_members.update(members)
        # cycle money around the ring multiple times + cross-links
        for _round in range(RNG.integers(4, 8)):
            for i in range(size):
                a, b = members[i], members[(i + 1) % size]
                edges.append((a, b, round(float(RNG.uniform(900, 1100)), 2)))
        for _ in range(size):                      # extra internal chords
            a, b = RNG.choice(members, 2, replace=False)
            edges.append((int(a), int(b), round(float(RNG.uniform(900, 1100)), 2)))
        # a couple of links to the outside world (mules cashing out)
        for _ in range(2):
            edges.append((int(RNG.choice(members)),
                          int(RNG.integers(0, N_ACCOUNTS)),
                          round(float(RNG.uniform(500, 1500)), 2)))

    df = pd.DataFrame(edges, columns=["src", "dst", "amount"])
    labels = pd.DataFrame({"account": sorted(ring_members), "is_ring": 1})
    return df, labels


if __name__ == "__main__":
    tx, labels = generate()
    tx.to_csv(f"{HERE}/transactions.csv", index=False)
    labels.to_csv(f"{HERE}/ring_labels.csv", index=False)
    print(f"{len(tx):,} transactions · "
          f"{len(set(tx.src) | set(tx.dst)):,} accounts · "
          f"{len(labels)} accounts across {N_RINGS} fraud rings")
