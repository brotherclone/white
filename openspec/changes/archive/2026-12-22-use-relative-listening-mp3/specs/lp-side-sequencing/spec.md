## MODIFIED Requirements

### Requirement: Mix Duration Extraction
The system SHALL compute mix audio duration on demand using `soundfile.info()` and
surface it through the existing mix-info endpoint. The mix file is the song's
`listening_mp3`, resolved against the listening root (see listening-playlist-sync,
Listening MP3 Path Resolution).

#### Scenario: Duration available
- **WHEN** `GET /production/mix/info` is called for a song whose `listening_mp3` resolves to a file
- **THEN** the response includes `duration_seconds` as a float

#### Scenario: No mix file
- **WHEN** `GET /production/mix/info` is called for a song with no `listening_mp3` set
- **THEN** `duration_seconds` is `null` and `has_mix` is `false`

#### Scenario: Unreadable mix file
- **WHEN** `listening_mp3` is set in `song_context.yml` but the file is missing or
  unreadable by `soundfile`
- **THEN** `duration_seconds` is `null` and no exception is raised to the caller

### Requirement: Per-Song Mix Streaming Endpoint
The system SHALL expose `GET /songs/{song_id}/mix/info` and `GET /songs/{song_id}/mix`
that resolve an arbitrary song by its composite id (`{thread_slug}__{production_slug}`,
the same id format used throughout the sides API) independent of any single "active"
production. `song_id` SHALL be resolved the same way the existing sides
assign/move/remove endpoints resolve it (matching against `scan_songs()` results),
returning 404 for an unknown id.

`GET /songs/{song_id}/mix/info` SHALL return
`{has_mix, listening_mp3, mix_file, duration_seconds}` with the same shape and semantics
as the existing `GET /production/mix/info`. `listening_mp3` is the stored relative path
(`null` if unset). `mix_file` is that path resolved to an absolute path under the
listening root (`null` when unset or missing on disk). Duration is computed via
`soundfile.info()` and is `null` when there is no mix file or it can't be read.

`GET /songs/{song_id}/mix` SHALL stream the file at that song's resolved
`listening_mp3` (from its own `song_context.yml`) with the same content-type resolution as the existing
`GET /production/mix` (`.mp3`→`audio/mpeg`, `.wav`→`audio/wav`, `.aiff`/`.aif`→
`audio/aiff`), returning 404 if no `listening_mp3` is set or the file doesn't exist on disk.

#### Scenario: Info for a song with a mix
- **WHEN** `GET /songs/{song_id}/mix/info` is called for a song whose
  `listening_mp3` resolves to a file
- **THEN** the response has `has_mix: true`, the relative `listening_mp3`, the resolved
  absolute `mix_file` path, and a numeric `duration_seconds`

#### Scenario: Info for a song without a mix
- **WHEN** `GET /songs/{song_id}/mix/info` is called for a song with no `listening_mp3` set
- **THEN** the response has `has_mix: false`, `listening_mp3: null`, `mix_file: null`,
  `duration_seconds: null`

#### Scenario: Unknown song id
- **WHEN** either endpoint is called with a `song_id` that doesn't match any song
  returned by `scan_songs()`
- **THEN** a 404 response is returned

#### Scenario: Stream returns the file with correct content type
- **WHEN** `GET /songs/{song_id}/mix` is called for a song with a `.wav` mix file
- **THEN** the response body is that file's bytes with `Content-Type: audio/wav`

#### Scenario: Stream 404s when no mix file exists
- **WHEN** `GET /songs/{song_id}/mix` is called for a song with no `listening_mp3` set,
  or one that no longer resolves to a file on disk
- **THEN** a 404 response is returned

## ADDED Requirements

### Requirement: Mix Path Assignment
`POST /production/mix/set` and `POST /songs/{song_id}/mix/set` SHALL accept `{path}`
as a bare filename, a path relative to the listening root, or an absolute path inside
the listening root. They SHALL store it in `song_context.yml` as `listening_mp3`,
relative to the root, and SHALL remove any legacy `mix_file` key. The response SHALL be
`{ok: true, listening_mp3, mix_file}`, where `mix_file` is the resolved absolute path.

#### Scenario: Absolute path inside the root is stored relative
- **WHEN** the path is `<listening root>/I Yield.mp3`
- **THEN** `song_context.yml` gets `listening_mp3: I Yield.mp3` and no `mix_file` key

#### Scenario: Path outside the root is rejected
- **WHEN** the path is absolute outside the listening root, or climbs out of it with `..`
- **THEN** a 400 response is returned and `song_context.yml` is unchanged

#### Scenario: Path inside a playlist bucket folder is rejected
- **WHEN** the path is inside `Rejects/`, `Review/` or `White Album WiP/` under the root
- **THEN** a 400 response is returned, because sync clears those folders' audio on every
  rebuild
