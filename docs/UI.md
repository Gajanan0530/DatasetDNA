# The web UI (Phase 10)

A Vite, React and TypeScript app in `web/`, drawn with Cytoscape.js. Flask serves the build
(`web/dist/`) at `/`, next to the API, so there is one origin and no CORS. Assistant-written
(`docs/OWNERSHIP.md`, later phases).

## Pages
- **Home `/`:** search by name or id; the coverage line (tables per hub, pairs checked,
  parent links, families); "check your own table": a CSV, TSV or Parquet file, or a sketch
  made locally with `datasetdna fingerprint` (the data never leaves the machine).
- **Result `/dataset/<id>`:** summary (hub, size, date, licence, family, source); the family
  tree (parents above children); the relatives as a list, which is also the keyboard and
  screen-reader way to pick a link; "also checked and not linked: N tables"; the evidence
  panel for the chosen link. `?with=<id>` opens a given link.
- **Lookup `/lookup`:** the same layout for an uploaded table. The answer is kept in this
  tab's session storage (names, ids and scores, never the file) so a reload keeps it.
- **Map `/map`:** every family, laid out one tree per family and packed in rows; filters
  for hub, link type, lowest confidence and smallest family; a table view of the same links.

## The evidence panel
Verdict in words; calibrated confidence as a number with a bar; where the link sits in the
graph; "why this direction"; the model's evidence sentences (with "A is …, B is …");
changes found; the column mapping (parent column, child column, change, match); feedback.
Everything is column names and aggregate figures from the API. No cell value is ever shown.

A sibling link made by a shared parent can join two tables the model judged unrelated on
their own. The panel then leads with the sibling link and states the model's own verdict
beside it.

## States
Empty index, no search result, no relatives (with the count checked), not found, low
confidence, model not loaded (upload off, with the reason), API errors (the API's own
message), loading.

**Low confidence:** a link below 0.6 (`LOW_CONFIDENCE` in `web/src/logic.ts`, D-074) gets
a "Low confidence" badge with a warning icon, a hatched bar, a note ("treat this as a lead
to check, not a finding"), and a thin, faint line in the tree. It changes only how the link
looks; the model and the graph are untouched. An "unrelated" verdict is never marked low:
its number is the chance the tables are related, not confidence in a link.

## Feedback
"Looks right / Looks wrong / Not sure" on each link calls `POST /api/feedback`. The server
stores the pair, what was shown (link type and parent), the click and a UTC time in
`data/cache/feedback.sqlite` (gitignored), with no IP address, user agent, cookie or free
text. One click per pair per 10 seconds. `GET /api/stats` counts the clicks. Feedback is
never used for training without a new decision (D-074).

## Colour and accessibility
Link kinds use slots 1 to 3 of the validated reference palette (blue, orange, aqua), which
pass the all-pairs colour-blindness check in both modes, and each kind also has its own line
style (solid arrow, dotted, dashed), so colour is never the only cue. Dark mode uses its own
selected steps; the theme menu wins over the system setting both ways. Landmarks, labelled
controls, a skip link, visible focus, `prefers-reduced-motion` and `forced-colors` are
handled. The graph canvas is not readable by screen readers, so the same data is always also
a list or a table.

## Running it
```bash
cd web && npm ci && npm run build      # once, or after a change
uv run datasetdna serve                # API and UI on http://127.0.0.1:8000
make demo                              # the golden example instead (needs the frozen bundle)
```
Development: `npm run dev` (Vite on 5173, proxies `/api` to port 8000).

## Tests
- `npm run lint` (ESLint and `tsc`), `npm test` (Vitest: the API client, the low-confidence
  rule, graph building, labels).
- `npx playwright test`: 16 UI tests and 22 accessibility tests against three fixture servers
  (`tests/e2e/fixture_server.py`: a scripted index, an empty one, one without a model). No
  network, no bundle, so they run on CI. axe checks every page in light and dark mode
  against WCAG 2.2 A and AA, and fails on any serious or critical violation.
- `npm run screenshots`: the review screenshots in `docs/screenshots/`, from the Phase 8
  crawl index, the fixtures (low confidence, empty index) and the golden lookup.
