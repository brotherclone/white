# Spec Delta

## MODIFIED Requirements

### Requirement: Drag-and-Drop Sides UI
The client SHALL provide a page with 4 horizontal time-block strips (one per side), each spanning `side_limit_seconds`. Each assigned song SHALL be a block whose width is proportional to its duration, in side order. The page SHALL show each side's running total against the soft limit, and an Available pool limited to songs with `lp_consideration: candidate` that are not on a side.

#### Scenario: Running total display
- **WHEN** the sides page loads
- **THEN** each side strip shows its songs as blocks (title + duration) and a running total
  formatted as `MM:SS` (or `H:MM:SS` if over an hour)

#### Scenario: Blocks are proportional to duration
- **WHEN** a side holds a 5:00 song and a 2:30 song against a 20:00 limit
- **THEN** the first block spans a quarter of the strip and the second an eighth, and the
  remaining half of the strip is shown as empty time

#### Scenario: Short songs stay usable
- **WHEN** a song's proportional width is too narrow to show its title
- **THEN** its block is drawn at a minimum width, and its full title and duration are
  available on hover

#### Scenario: Over-limit warning
- **WHEN** a side's total exceeds `side_limit_seconds`
- **THEN** the strip shows the overrun beyond the limit line and displays the total in a
  warning color, without blocking further assignment

#### Scenario: Pool shows only candidates
- **WHEN** the sides page loads
- **THEN** the Available pool lists only songs with `lp_consideration: candidate` that are
  not assigned to a side, and songs that are `not_considered` do not appear

#### Scenario: Removed song returns to the pool
- **WHEN** a song with a mix is removed from a side
- **THEN** it becomes a candidate and appears in the Available pool

#### Scenario: Non-mixed songs are not draggable
- **WHEN** the available-songs list includes a song with `has_mix: false`
- **THEN** that song is rendered in a disabled state and cannot be dragged onto a side

#### Scenario: Drag updates assignment
- **WHEN** a song is dragged from the available list (or from a strip) onto a strip, either
  onto another song's block or onto the strip's empty time
- **THEN** the song is inserted before the block it was dropped on, or appended when dropped
  on empty time; the corresponding assign/move API call is made and the UI reflects the new
  side totals without a full page reload

### Requirement: Song Notes Panel
The sides screen SHALL provide a way to open a per-song panel showing that song's mix
player (when it has one) and its diary entries, without disturbing the existing
drag-and-drop reassignment interaction on the same row or block.

Both available-pool rows and side-strip song blocks SHALL render a small button that opens the
panel for that song, using `stopPropagation` on its click handler so it does not
trigger the drag-handle listeners — the same escape-hatch pattern already used by
the side song's existing "×" remove button.

The panel SHALL:
- Render an `<audio controls>` element sourced from `GET /songs/{song_id}/mix` when the
  song's `has_mix` is true, and an explanatory message ("no mix file yet") when false
- List the song's existing diary entries (via the existing `fetchDiaryEntries`,
  keyed by the song's `production_slug` — matching how the composition board already
  calls it) ordered most-recent-first
- Reuse the existing diary create-entry form fields and submit behavior (author, phase,
  title, body → `createDiaryEntry`) so a new note can be added without leaving the panel

Opening the panel SHALL NOT require the song to have a mix file — diary notes remain
addable for any song.

#### Scenario: Notes button does not start a drag
- **WHEN** the notes button on a song row or block is clicked
- **THEN** the panel opens for that song
- **AND** the drag-and-drop reordering is not triggered

#### Scenario: Panel shows player for a mixed song
- **WHEN** the panel opens for a song with `has_mix: true`
- **THEN** an audio player sourced from `GET /songs/{song_id}/mix` is rendered

#### Scenario: Panel omits player for an unmixed song
- **WHEN** the panel opens for a song with `has_mix: false`
- **THEN** no audio player is rendered, and an explanatory message is shown instead

#### Scenario: Panel lists existing diary entries, most recent first
- **WHEN** the panel opens for a song with existing diary entries
- **THEN** `fetchDiaryEntries` is called with that song's `production_slug`
- **AND** the entries are displayed with the most recently created entry first

#### Scenario: New entry can be added from the panel
- **WHEN** the create-entry form is filled in and submitted from the panel
- **THEN** `createDiaryEntry` is called for that song's `production_slug`
- **AND** the newly created entry appears in the panel's entry list without a full
  page reload

#### Scenario: Available (unassigned) songs also get the panel
- **WHEN** a song is in the available-songs pool (not yet assigned to any side)
- **THEN** its row still renders the notes button, regardless of `has_mix`
