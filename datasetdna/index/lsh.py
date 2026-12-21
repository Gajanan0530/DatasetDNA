"""A posting-list candidate index over bottom-k exact-value hashes.

Contract: docs/contracts/lsh.md (v1.0).

Design choices (D-033):
1. The index is an inverted index on each indexed column's exact-value
   bottom-k hashes, not a MinHash/LSH-banding scheme: D3 (the project's
   chosen fingerprint) stores bottom-k, often with only 16 values per
   column at 32 KiB, and banding needs a MinHash signature the fingerprint
   doesn't keep. A shared hash between a query column and an indexed
   column is still meaningful evidence of containment, so a posting list
   keyed by hash value, with IDF weighting to discount common values, is
   the cheapest design that works with the fingerprint already chosen.
2. Only exact-value hashes are indexed (never row-sketch hashes), since
   the row sketch is usually empty at 32 KiB (Phase 2 result) and would
   add little while complicating removal and memory.
3. Posting lists are keyed by hash value, each holding the ``(table_id,
   column_name)`` pairs whose bottom-k includes it. A query only ever
   touches tables reached through these lists for its own hashes, never
   every indexed table, so cost scales with the number of shared hashes,
   not with the index's size (contract section 4's speed requirement).
4. Every sum the contract defines is over hashes in ascending order, so
   that scores are bit-for-bit reproducible regardless of set iteration
   order or insertion history.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from datasetdna.fingerprint.column_sketch import SketchMethod

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from datasetdna.fingerprint.column_sketch import ColumnSketch
    from datasetdna.fingerprint.table_sketch import TableSketch


@dataclass(frozen=True)
class Suspect:
    table_id: str
    score: float
    n_columns_hit: int


def _is_indexable(column: ColumnSketch) -> bool:
    return not column.sensitive and len(column.exact.values) > 0


def _check_bottomk(columns: Iterable[ColumnSketch]) -> None:
    for column in columns:
        if column.exact.method != SketchMethod.BOTTOMK:
            raise ValueError(
                f"column {column.name!r} uses {column.exact.method!r}, "
                "but the candidate index only supports bottom-k columns"
            )


class CandidateIndex:
    """An incremental, order-free inverted index over bottom-k hashes."""

    def __init__(self) -> None:
        self._tables: dict[str, tuple[str, ...]] = {}
        self._column_hashes: dict[tuple[str, str], frozenset[int]] = {}
        self._postings: dict[int, set[tuple[str, str]]] = {}
        self._n_columns = 0

    def __len__(self) -> int:
        return len(self._tables)

    def __contains__(self, table_id: object) -> bool:
        return table_id in self._tables

    @property
    def n_columns(self) -> int:
        return self._n_columns

    def document_frequency(self, h: int) -> int:
        postings = self._postings.get(h)
        return 0 if postings is None else len(postings)

    def add(self, table_id: str, sketch: TableSketch) -> None:
        if table_id in self._tables:
            raise ValueError(f"table_id {table_id!r} is already indexed")
        _check_bottomk(sketch.columns)

        indexed_names: list[str] = []
        for column in sketch.columns:
            if not _is_indexable(column):
                continue
            key = (table_id, column.name)
            hashes = frozenset(column.exact.values)
            self._column_hashes[key] = hashes
            for h in hashes:
                self._postings.setdefault(h, set()).add(key)
            indexed_names.append(column.name)
            self._n_columns += 1

        self._tables[table_id] = tuple(indexed_names)

    def remove(self, table_id: str) -> None:
        if table_id not in self._tables:
            raise KeyError(table_id)

        for name in self._tables[table_id]:
            key = (table_id, name)
            hashes = self._column_hashes.pop(key)
            for h in hashes:
                postings = self._postings[h]
                postings.discard(key)
                if not postings:
                    del self._postings[h]
            self._n_columns -= 1

        del self._tables[table_id]

    def query(
        self,
        sketch: TableSketch,
        limit: int = 25,
        *,
        exclude: Collection[str] = (),
    ) -> list[Suspect]:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")

        query_columns = [c for c in sketch.columns if _is_indexable(c)]
        _check_bottomk(query_columns)

        if not query_columns or not self._postings:
            return []

        n = self._n_columns
        idf_cache: dict[int, float] = {}

        def idf(h: int) -> float:
            if h not in idf_cache:
                df = self.document_frequency(h)
                idf_cache[h] = math.log(1 + (n + 1) / (df + 1))
            return idf_cache[h]

        table_scores: dict[str, float] = {}
        table_hits: dict[str, int] = {}

        for column in query_columns:
            q_hashes = sorted(set(column.exact.values))
            denom = sum(idf(h) for h in q_hashes)

            # Walk the query hashes once, ascending. Add idf(h) to every
            # candidate's running total as we go, instead of collecting
            # candidates first and re-scanning q_hashes per candidate. The
            # outer loop stays in ascending hash order, so each candidate's
            # total is still built up in that order and the summation is
            # bit-for-bit identical to the per-candidate rescan.
            running: dict[tuple[str, str], float] = {}
            for h in q_hashes:
                posting = self._postings.get(h)
                if posting is None:
                    continue
                weight = idf(h)
                for key in posting:
                    running[key] = running.get(key, 0.0) + weight

            # Every key in `running` shares at least one hash with this query
            # column, and idf is always > 0, so every total here is > 0.
            best_per_table: dict[str, float] = {}
            for (table_id, _col_name), total in running.items():
                score = total / denom
                if score > best_per_table.get(table_id, 0.0):
                    best_per_table[table_id] = score

            for table_id, best in best_per_table.items():
                table_scores[table_id] = table_scores.get(table_id, 0.0) + best
                table_hits[table_id] = table_hits.get(table_id, 0) + 1

        # table_scores only ever gains entries with score > 0 (see above), so
        # no further positivity filter is needed here, only `exclude`.
        suspects = [
            Suspect(table_id=t, score=s, n_columns_hit=table_hits[t])
            for t, s in table_scores.items()
            if t not in exclude
        ]
        suspects.sort(key=lambda s: (-s.score, s.table_id))
        return suspects[:limit]
