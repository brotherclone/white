# Proposal

## Why

The sides page has become the main place to sequence the album, but it works against that job. The Available pool lists every eligible song (about 50), most of which will never be placed. The four text columns give no sense of how each 20-minute side actually fills. And there is nowhere to plan or track the transitions between songs, which matter as much as the songs once the running order is settled.

## What Changes

- The sides page's Available pool shows only songs marked `lp_consideration: candidate`. Songs are promoted to candidate elsewhere (the home page, or the status control in the song notes modal). The "show unmixed" toggle goes away; unmixed candidates still show, disabled.
- **BREAKING (UI only):** the four side columns are replaced by four horizontal time-block strips. Each strip spans the 20-minute side limit, and each song is a block whose width is proportional to its duration. Remaining time shows as empty space; an overrun shows past the limit. Songs are dragged onto and within the strips to assign and reorder them.
- New transitions between adjacent songs on a side:
  - A transition is keyed by the ordered song pair (from → to), not by position, so reordering never misattributes notes.
  - Each has a status (planned / in progress / done) and a dated log of entries.
  - A marker at each song boundary in a strip shows the status; an adjacent pair with no record shows as "no plan". The last song of one side and the first of the next are not a transition (the record flip).
  - Clicking a marker opens a modal to change the status, read the log and add an entry.
  - Records for pairs that are no longer adjacent are kept and reappear if the pair becomes adjacent again.
- New API endpoints to list transitions, set a transition's status and add a log entry, persisted to a new `transitions.yml` at the album root.

Out of scope: changing how `sides.yml` is stored, playlist sync, the sequence advisor, the Logic archive, and any UI for browsing transitions on pairs that are no longer adjacent.

## Capabilities

### New Capabilities
- `side-transitions`: planning and tracking the transition between two consecutive songs in the album sequence: pair-keyed records with a status and a dated log, their storage, API and sides-page presentation.

### Modified Capabilities
- `lp-side-sequencing`: the Drag-and-Drop Sides UI requirement changes from columns to proportional time-block strips and limits the pool to candidate songs; the Song Notes Panel requirement is updated to refer to side blocks instead of side rows.

## Impact

- `packages/client`: `app/sides/page.tsx` reworked (pool filter, timeline strips, transition markers); new transition modal component; `lib/api.ts` and `lib/types.ts` gain transition calls and types.
- `packages/api`: `candidate_server.py` gains transition endpoints.
- `packages/composition`: new `transitions` module to load, save and update `transitions.yml`.
- `packages/core`: new `TransitionStatus` enum in `white_core/enums/` and Pydantic models for transition records.
- Data: new `transitions.yml` at the album root (`$SHRINKWRAP_OUTPUT_DIR`), created on first write. No migration of existing data.
