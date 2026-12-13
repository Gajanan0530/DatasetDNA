# DatasetDNA

Reconstructs the lineage ("family tree") of public tabular datasets from their contents. For each link it reports the relationship type, the direction (parent to child), a calibrated confidence and the supporting evidence.

**Status:** Phase 0 (foundations). No results yet. Every number in this README will come from a committed file under `results/`. Until then: not yet measured.

- Spec: `docs/SPEC.md` (full version: `docs/MASTER_PROMPT.md`)
- Who wrote what: `docs/OWNERSHIP.md`
- Progress: `docs/PROGRESS.md`

## Quick start

```bash
uv sync
make test
make lint
```
