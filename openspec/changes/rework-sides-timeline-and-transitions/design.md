# Design

## Context

- `app/sides/page.tsx` (about 580 lines) renders an Available column plus four `SideColumn`s using `@dnd-kit/core`. Drop targets are identified by id: `sidearea:<side>` (append) and `side:<side>:<songId>` (insert before). The page applies placement optimistically, then reconciles with the server's response.
- `sides.yml` holds side order and cached durations (`SidesDocument` in `white_composition/lp_sides.py`). Assigning a song sets `lp_consideration: placed`, and removing it sets `candidate` (when it has a mix) or `not_considered` (when it doesn't).
- Song notes open in `SongNotesModal` (`components/SongNotes.tsx`), a fixed full-screen overlay. That modal already has the control that changes `lp_consideration`, which is how a song becomes a candidate.
- Album-root YAML files (`sides.yml`, `playlist_config.yml`) are loaded and saved through Pydantic models with `yaml.dump(..., width=float("inf"))`.

See proposal.md for motivation and the specs for the required behavior.

## Goals / Non-Goals

**Goals:**
- Replace the side columns with proportional strips, without changing the sides API or the `sides.yml` format.
- Add transitions as a separate, self-contained store and API that the sides page reads alongside `sides.yml`.

**Non-Goals:**
- No UI for transitions on pairs that are no longer adjacent ("shelved"). They stay in `transitions.yml` and reappear when the pair is adjacent again.
- No editing or deleting of log entries, and no author or phase fields on entries.
- No transition notes across side flips.
- No changes to playlist sync, the sequence advisor, the Logic archive or WiP tagging.

## Decisions

### Storage: `transitions.yml` beside `sides.yml`
The album root gets a `TransitionsDocument` with `transitions: list[Transition]`. Each `Transition` has `from_song_id`, `to_song_id`, `status: TransitionStatus` and `entries: list[TransitionEntry]`, and each `TransitionEntry` has `created_at` (ISO 8601 datetime) and `text`. It's a list rather than a dict keyed by `"A->B"`, because song ids already contain `__` and an invented separator would be fragile in YAML. Lookup scans the list, which is fine for a few dozen records.
- *Alternative: a `transitions` block inside `sides.yml`.* Rejected because every drag rewrites `sides.yml`, and transitions live independently of any one ordering.
- *Alternative: diary entries (MDX), like song notes.* Rejected because diary entries belong to a single production, and a transition belongs to two.

### Where the models and logic go
- `TransitionStatus(str, Enum)` (values `planned`, `in_progress`, `done`) goes in `white_core/enums/transition_status.py`.
- The Pydantic models go in `white_core`, following the CLAUDE.md convention for structured data that crosses a YAML/API boundary.
- `white_composition/transitions.py` holds `load_transitions`, `save_transitions`, `set_status` and `add_entry`, mirroring `lp_sides.py`. Both write operations upsert: they create a `planned` record if the pair doesn't have one.

### API shape
- `GET /transitions` returns the whole document.
- `PUT /transitions/status` and `POST /transitions/entries` take the pair in the body and return the updated record.
- Pairs go in the body rather than the path, because composite song ids make two-segment paths awkward.
- The server doesn't compute adjacency. The client already has `sides` and works out the boundaries itself, which keeps the API ignorant of sequencing.

### Timeline strips
- Each side is a horizontal strip whose width maps to `max(side_limit_seconds, side total)`, with a vertical limit line at `side_limit_seconds`. An overrun extends past the line and the total turns the warning color.
- Blocks are flex items with `width = duration / scale` and a minimum width (about 48px). A title that doesn't fit is truncated, and a tooltip shows the full title and duration. Strips are stacked vertically, one per side, as tall as needed for two lines of text.
- **Drag and drop stays on `@dnd-kit/core` with the existing drop ids.** Each block is both draggable and droppable (`side:<side>:<songId>`, insert before). The strip's trailing empty area is the `sidearea:<side>` droppable (append). That leaves `handleDragEnd` and the optimistic-update helpers unchanged. Only the rendering changes.
  - *Alternative: `@dnd-kit/sortable` with a horizontal strategy.* Rejected for now. It adds a dependency and its animations fight proportional widths, while the existing drop-id scheme already gives insert-before and append.

### Transition markers
A marker is a small button between consecutive blocks inside a strip, rendered as its own element so it never shifts block widths by much. It is not draggable, and its click handler calls `stopPropagation`, like the notes and remove buttons. It has four visual states: no plan (hollow), planned, in progress and done. These need distinct shapes or fills, not colour alone.

### Transition modal
`components/TransitionModal.tsx` follows `SongNotesModal`'s overlay structure: a header with both titles, a status control with three buttons, the log (newest first) and an add-entry textarea. The page keeps the transitions document in state. After each write, it replaces that pair's record with the server's response, so the marker and the modal update together.

### Candidate-only pool
`available` filters on `lp_consideration === "candidate"` in addition to the existing `isPoolEligible` and not-assigned checks. The "show unmixed" toggle and its count go away: unmixed candidates are rare and show disabled, which the spec keeps. Search stays.

## Risks / Trade-offs

- [A song is renamed or its id changes, leaving transitions pointing at stale ids] → They become shelved records that never show. That's acceptable for now: ids are stable in practice, and the file is hand-editable.
- [Narrow blocks make drop targets small for short songs] → The minimum block width, plus the strip's empty-time area as a generous append target.
- [Dropping onto a block always means "insert before", so you can't drop *after* the last song except on empty time] → An over-limit strip has no empty time, so the overrun area past the last block is also part of the `sidearea` target.
- [A candidate-only pool hides a song you want to try] → It's deliberate (decision (c) in exploration). Marking a song as a candidate takes one click in its notes modal from the home page.
- [Transitions are written while a drag is in flight] → They use separate files and endpoints, so there's no shared write path.

## Migration Plan

No data migration. `transitions.yml` is created on first write, and `sides.yml` is unchanged. The UI cuts over in one release; nothing else reads the old column layout. To roll back, revert the client. A leftover `transitions.yml` is harmless.
