# Brief: the graph builder (`datasetdna/graph/builder.py`)

Phase 7, module loop 14. Owner writes the file. Contract: `docs/contracts/builder.md`. Types: `datasetdna/graph/schema.py` (graph schema v1, D-063).

## What it does, in plain words
The model judges pairs of tables, one pair at a time. A family tree needs more than that. This module turns the pair verdicts into one directed graph, with an arrow from each parent to its child. It has five steps:
1. **Keep** the pairs the model calls related (p_related ≥ 0.5).
2. **Point** each parent-child pair the way the model says. If the model abstains and both tables have upload dates, the older table becomes the parent (D-062). With no dates, the pair stays "related, direction unknown".
3. **Break cycles.** The model can say A→B, B→C and C→A, which is impossible. Drop the weakest arrow in the loop until no loop is left.
4. **Transitive reduction.** If A→B→C and A→C all exist, A→C adds nothing: C is already below A through B. Drop it, but keep it as evidence.
5. **Propagate confidence.** How sure are we that A is C's grandparent? Multiply the confidences along the path A→B→C, and take the best path.

The result is a DAG: a directed graph with no loops. A table may have two parents, as a MERGE child does.

## Everyday analogy
Ask each pair of cousins at a reunion "who is older, and are you related?" You get a pile of pairwise answers. Some contradict each other. The builder is the person who draws the family tree from that pile: they skip contradictions, the weakest answer first. They don't draw a line from grandma to grandchild when the line already runs through the parent.

## Terms, one line each
- **DAG:** directed acyclic graph. Arrows with no loop back to where you started.
- **Edge confidence:** p_related times the model's probability for the chosen direction. One number per arrow, from 0 to 1.
- **Cycle:** a path of arrows that returns to its start.
- **Strongly connected component:** a set of nodes where each can reach every other by arrows. Every arrow on a cycle lies inside one.
- **Transitive reduction:** the smallest set of arrows that keeps every "is reachable from" fact. For a DAG it is unique.
- **Ancestor link:** "A lies above C" through a path of two or more arrows, with the best path's product as its confidence.

## Design choices (owner decides; the contract drafts the recommended ones)
**A. Which arrow goes first when breaking a cycle?**
- (Recommended) The weakest arrow lying on any cycle, across the whole graph. Repeat until no cycle is left. Ties go to the alphabetically smallest (parent, child). It's deterministic and doesn't depend on input order.
- Alternative: find one cycle at a time, and drop its weakest arrow. Simpler, but "which cycle first" depends on the search order, so it needs its own tie rule.

**B. Use `networkx`?**
- (Recommended) Yes, for strongly connected components, the transitive reduction and the path search (`networkx.strongly_connected_components`, `networkx.transitive_reduction`, `networkx.all_simple_paths`, or your own best-path search). It's in the spec stack.
- Alternative: write them by hand with depth-first search. More to test, more to explain.

## What can go wrong (and what the tests check)
- An edge that names a table not in `nodes` is a caller bug: raise `ValueError`, don't guess.
- The same pair given twice: also a `ValueError`. One verdict per pair.
- **Order:** shuffling the inputs, or giving a pair as (b, a) with the direction flipped, must give the same graph.
- Floats: `1 - (1 - p)` is not always exactly `p`, so the tests compare confidences to within 1e-12.
- Golden example C: the model links it to A and D (D-048). The builder is not tuned to fix that (D-062). The golden gate runs without C.

## Explain-check topics (after the review)
1. Why does dropping A→C after A→B→C lose no information? What do we keep instead?
2. Why the weakest arrow in a cycle, and why must the tie rule not depend on input order?
3. An edge's confidence is p_related × p(direction). Why multiply along a path, and what does it assume?
