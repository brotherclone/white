# Tasks

## 1. Transition models and storage

- [x] 1.1 Add `TransitionStatus(str, Enum)` (`planned`, `in_progress`, `done`) in `white_core/enums/transition_status.py` and export it; verify with a test in `packages/core/tests/enums/` that each value round-trips through YAML
- [x] 1.2 Add Pydantic models `TransitionEntry`, `Transition` and `TransitionsDocument` in `white_core`; verify with a test that an invalid status and empty entry text are rejected
- [x] 1.3 Add `white_composition/transitions.py` with `load_transitions` (a missing file reads as empty and isn't created), `save_transitions` (`width=float("inf")`), and upserting `set_status` / `add_entry` (new records start `planned`, entries get a timestamp and are appended in order, from == to rejected); verify with `packages/composition/tests/test_transitions.py` covering each `side-transitions` storage and log scenario, including that A → B and B → A are separate records

## 2. Transition API

- [x] 2.1 Add `GET /transitions`, `PUT /transitions/status` and `POST /transitions/entries` to `candidate_server.py`, returning the updated record; reject an invalid status, empty text and from == to with 400; verify with `packages/api/tests/test_transitions_api.py` covering each Transition API scenario
- [x] 2.2 Verify that assigning, moving and removing songs through the sides API leaves `transitions.yml` untouched, by adding a case to `packages/api/tests/test_sides_api.py`

## 3. Sides page: pool and timeline strips

- [x] 3.1 Add transition types and API calls (`fetchTransitions`, `setTransitionStatus`, `addTransitionEntry`) to `lib/types.ts` and `lib/api.ts`; verify that `npx tsc --noEmit` passes in `packages/client`
- [x] 3.2 Limit the Available pool to `lp_consideration === "candidate"` and remove the "show unmixed" toggle; verify in the browser that only the current candidates show, and that a song removed from a side reappears in the pool
- [x] 3.3 Replace `SideColumn` with a horizontal strip per side: proportional block widths against `max(side_limit_seconds, total)`, a limit line, an empty-time area, a minimum block width with a hover tooltip, a running total, and over-limit warning colouring; verify in the browser against the current `sides.yml` that a 5:00 song is a quarter of the strip and a short song stays readable on hover
- [x] 3.4 Keep drag and drop on the existing drop ids (`side:<side>:<songId>` on blocks to insert before; `sidearea:<side>` on empty time and overrun to append), and keep the notes and × buttons working with `stopPropagation`; verify in the browser that you can assign from the pool, reorder within a side, move between sides, remove a song and open notes, each without a page reload

## 4. Transition markers and modal

- [x] 4.1 Load transitions with the sides and render a marker between consecutive blocks on the same side (none across side flips), with distinct no-plan / planned / in-progress / done shapes; verify in the browser that the markers match `transitions.yml` and update when a song is reordered
- [x] 4.2 Add `components/TransitionModal.tsx` (titles, status control, newest-first log, add-entry form) opened from a marker; nothing is written until a status is chosen or an entry is added; verify in the browser that adding an entry on a no-plan pair creates a `planned` record, that changing status updates the marker, and that both persist across a reload
- [x] 4.3 Run `npx tsc --noEmit` and `npm run build` in `packages/client` (the client has no ESLint config or `lint` script), and verify both pass

## 5. Integration and release

- [x] 5.1 Run `pytest packages/core packages/composition packages/api` and verify that all tests pass
- [x] 5.2 Bump versions: `white-core` 0.8.0 → 0.9.0, `white-composition` 0.13.0 → 0.14.0, `white-api` 0.8.0 → 0.9.0; verify with `grep '^version' packages/{core,composition,api}/pyproject.toml`
- [x] 5.3 Run `graphify update .` and verify that it completes

## Workflow follow-up

- Open a PR from `feature/sideless` to `develop`.
- Archive the change after the PR merges.
