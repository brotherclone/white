# Spec Delta

## Purpose

Lets the album's transitions between consecutive songs be planned, discussed and tracked to completion, independently of how the running order changes.

## ADDED Requirements

### Requirement: Pair-Keyed Transition Records
The system SHALL store each transition as a record keyed by an ordered song pair (`from_song_id`, `to_song_id`). There SHALL be at most one record per ordered pair. A → B and B → A are different transitions.

#### Scenario: Record identity follows the pair
- **WHEN** a record exists for A → B and the songs are reordered so that A no longer precedes B
- **THEN** the A → B record is kept unchanged and is not attached to any other pair

#### Scenario: Record reappears when the pair is adjacent again
- **WHEN** A and B become adjacent again with A immediately before B on the same side
- **THEN** the existing A → B record, with its status and log, is shown for that boundary

#### Scenario: Reverse order is a separate transition
- **WHEN** a record exists for A → B and B is placed immediately before A
- **THEN** the B → A boundary shows as having no record

### Requirement: Transition Status
Each transition record SHALL have a status of exactly one of `planned`, `in_progress` or `done`. A record created without an explicit status SHALL start as `planned`.

#### Scenario: Status set on a pair with no record
- **WHEN** the status of a pair with no record is set to `in_progress`
- **THEN** a record is created for that pair with status `in_progress` and an empty log

#### Scenario: Invalid status rejected
- **WHEN** a status outside `planned`, `in_progress` and `done` is submitted
- **THEN** a 400 response is returned and no record is created or changed

### Requirement: Transition Log
Each transition record SHALL keep an ordered log of entries. Each entry SHALL have a creation timestamp and non-empty text. Entries SHALL be append-only through the API.

#### Scenario: Adding an entry to a pair with no record
- **WHEN** an entry is added for a pair with no record
- **THEN** a record is created with status `planned` and that entry as its only log entry

#### Scenario: Entries keep their order
- **WHEN** several entries are added to the same record
- **THEN** listing the record returns them in the order they were added, each with its timestamp

#### Scenario: Empty entry rejected
- **WHEN** an entry with empty or whitespace-only text is submitted
- **THEN** a 400 response is returned and the record is unchanged

### Requirement: Transitions Data File
The system SHALL persist transition records in `transitions.yml` at the album root (`$SHRINKWRAP_OUTPUT_DIR/transitions.yml`), separate from `sides.yml`. The file SHALL be created on first write. Changing side assignments SHALL NOT modify it.

#### Scenario: File created on first write
- **WHEN** no `transitions.yml` exists and a transition status is set or an entry is added
- **THEN** `transitions.yml` is created containing that one record

#### Scenario: Missing file reads as empty
- **WHEN** transitions are listed and no `transitions.yml` exists
- **THEN** an empty list is returned and no file is created

#### Scenario: Side edits leave transitions untouched
- **WHEN** a song is assigned, moved or removed on the sides page
- **THEN** `transitions.yml` is not rewritten

### Requirement: Transition API
`candidate_server.py` SHALL expose endpoints to list all transition records, set the status of a pair, and append a log entry to a pair. Pairs SHALL be identified in the request body by `from_song_id` and `to_song_id`. Setting a status or adding an entry SHALL return the full updated record.

#### Scenario: List transitions
- **WHEN** `GET /transitions` is called
- **THEN** every stored record is returned with its pair, status and log

#### Scenario: Set status
- **WHEN** `PUT /transitions/status` is called with `{from_song_id, to_song_id, status}`
- **THEN** the pair's record has that status and the updated record is returned

#### Scenario: Add entry
- **WHEN** `POST /transitions/entries` is called with `{from_song_id, to_song_id, text}`
- **THEN** the entry is appended with the current timestamp and the updated record is returned

#### Scenario: A song cannot transition to itself
- **WHEN** either write endpoint is called with `from_song_id` equal to `to_song_id`
- **THEN** a 400 response is returned

### Requirement: Transition Markers on Side Strips
The sides page SHALL show a marker at every boundary between two consecutive songs on the same side. The marker SHALL show that pair's status, or a distinct "no plan" state when the pair has no record. There SHALL be no marker between the last song of one side and the first song of the next.

#### Scenario: Markers reflect status
- **WHEN** a side holds A, B, C, where A → B is `done` and B → C has no record
- **THEN** the A|B boundary shows a `done` marker and the B|C boundary shows a "no plan" marker

#### Scenario: No marker across a side flip
- **WHEN** side A ends with song X and side B starts with song Y
- **THEN** no transition marker is shown for X → Y

#### Scenario: Markers follow reordering
- **WHEN** a song is dragged to a new position
- **THEN** the markers update to the new adjacent pairs without a full page reload

### Requirement: Transition Modal
Clicking a transition marker SHALL open a modal for that pair, titled with both song titles. The modal SHALL show the current status with a control to change it, the log with the most recent entry first, and a form to add an entry. Changes SHALL show in the modal and on the marker without a full page reload.

#### Scenario: Open a transition with no record
- **WHEN** a "no plan" marker is clicked
- **THEN** the modal opens with no status selected and an empty log, and nothing is written until a status is chosen or an entry is added

#### Scenario: Add an entry from the modal
- **WHEN** text is entered and submitted in the modal
- **THEN** the entry appears at the top of the modal's log, and the marker shows `planned` if the pair had no record before

#### Scenario: Change status from the modal
- **WHEN** a different status is chosen in the modal
- **THEN** the status is saved and the marker updates to match
