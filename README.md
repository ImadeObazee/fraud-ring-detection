# Fraud Ring Detection

Surface money-laundering rings in a transaction network using **graph structure alone** — no labels at inference time. Built on the insight that laundering rings cycle money among their members, which makes them **strongly connected components** in the transaction graph, a structure normal accounts almost never form.

Most fraud models score transactions one at a time. Rings are invisible at that level — the signal only exists in the *network*.

---

## Results

A 6,386-transaction network of 2,038 accounts, with 8 fraud rings (52 accounts) hidden among normal one-way activity:

| Metric | Value |
|---|---|
| Precision | **1.00** |
| Recall | **1.00** |
| F1 | **1.00** |
| Rings detected | 8 / 8 |
| Ring sizes recovered | 5, 5, 5, 6, 7, 8, 8, 8 |

Every ring found, no false positives — because the structural signature (a dense directed cycle) is fundamentally different from how normal accounts behave.

![Example ring](images/example_ring.png)

*A detected ring: money flows in a closed loop among members — the layering pattern laundering uses to obscure its origin.*

---

## The detection logic

```
1. strongly connected components   →  members of a money cycle are all
   of the directed transaction graph    mutually reachable; normal accounts
                                         (pay a hub, pay a merchant) are not
2. keep SCCs of size ≥ 3            →  candidate rings
3. confirm internal density ≥ 0.15 →  isolates true rings from the one giant
                                         low-density SCC that normal hub
                                         traffic forms
4. score vs ground-truth labels    →  precision / recall / F1
```

**Why both steps are needed:** SCC membership alone over-flags — normal hub-and-spoke traffic forms a single large, *sparse* strongly connected blob of ~1,200 accounts. Filtering on internal density (rings are ~20× denser than that blob) cleanly separates the real rings. SCC finds the candidates; density confirms them.

---

## Why graph structure, not a per-transaction model

A gradient-boosted model scoring individual transfers sees nothing wrong with a $1,000 transfer between two accounts — each leg of a laundering ring looks ordinary in isolation. The fraud lives in the **topology**: the closed loop, the reciprocal cycling, the unusual density. That signal is only visible once you model the accounts as a graph.

---

## Stack

`Python` · `networkx` · graph algorithms (strongly connected components) · `pandas` · `Matplotlib`

---

## Run it

```bash
pip install -r requirements.txt
python src/generate_graph.py   # transaction network + 8 injected rings
python src/detect_rings.py     # SCC + density detection, scored vs ground truth
```

---

## Notes

- On real, noisier data the density threshold is the tuning knob; you'd trade a little precision for recall and feed candidates to an investigator rather than auto-flagging.
- Natural extensions: temporal cycles (rings that activate in bursts), edge-weight features (round-number amounts), and centrality to rank the most central "controller" account in each ring.
