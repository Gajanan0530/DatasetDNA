# Brief: families, roots and siblings (`datasetdna/graph/families.py`)

Phase 7, module loop 15. Owner writes the file. Contract: `docs/contracts/families.md`. Input: the `Dag` from `graph/builder.py` (loop 14). Types: `datasetdna/graph/schema.py`.

## What it does, in plain words
The builder gives arrows (parent → child) and links whose direction is unknown. This module answers three questions about that graph:
1. **Which tables belong together?** A family is a group of tables joined by links of any kind, arrows or not. Every table is in exactly one family. A table with no links is a family of one.
2. **Where does each family start?** Its roots are the members with no parent. A family has a *clear root* when it has exactly one root. Otherwise it says so, and no root is invented.
3. **Which tables are siblings?** Two tables are siblings when they share a parent. A SIBLING verdict from the model also counts, when the two tables have no parent in common: they likely share an ancestor we haven't seen.

## Everyday analogy
A family photo album. The families are the albums: everyone who appears in a photo with someone else ends up in the same album. The root is the great-grandparent at the top of the album's tree, if the album has one person who is everyone's ancestor. Siblings are two people with the same parent on record. Or two people who look like siblings, even when their parent's photo is missing.

## Terms, one line each
- **Connected component:** the tables you can reach from one table by following links in either direction.
- **Root:** a member with no incoming arrow.
- **Clear root:** exactly one root. Every other member is then below it through arrows (explain-check question 1).
- **Common parent:** a table with an arrow to each of the two.
- **Sibling confidence:** with a common parent `p`, the product of the two arrow confidences `p→a` and `p→b`. The best common parent counts. For a model SIBLING link, its p_related.

## Design choices (owner decides; the contract drafts the recommended ones)
**A. Lone tables:**
- (Recommended) A family of one: the table is its own root, and the root is clear. Every table then has a family, which keeps the API and UI simple.
- Alternative: no family at all. Then "which family is this table in?" has no answer for most tables.

**B. Family id:**
- (Recommended) `"fam:" + the smallest member id`. It's deterministic and readable. It changes when a smaller table joins the family. That's acceptable until Phase 8 adds incremental updates.
- Alternative: a hash of the sorted member list. Also deterministic, but unreadable, and it changes whenever any member joins.

## What can go wrong (and what the tests check)
- Arrows the builder dropped (cycle or transitive) don't connect anything new: their two ends are already joined. So families come from kept arrows and undirected links only.
- In a transitively reduced DAG, two children of one parent can never be ancestor and descendant. The tests check that no sibling pair is.
- Input order: the same `Dag` with its tuples shuffled must give the same `Families`.
- Golden example: A is the clear root of {A, B, D}; B and D are siblings through A; E is a family of one.

## Explain-check topics (after the review)
1. Why does exactly one root already mean every member is below it? And why does a family with two roots have no clear root, even when the two roots are linked?
2. Why are SIBLING verdicts counted only when the two tables have no common parent?
3. Why can't the builder's dropped arrows change which family a table is in?
