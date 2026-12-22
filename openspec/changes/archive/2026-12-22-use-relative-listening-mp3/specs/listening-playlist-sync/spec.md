## ADDED Requirements

### Requirement: Listening MP3 Path Resolution
Each song's mix SHALL be its `listening_mp3` from `song_context.yml`, resolved
relative to the listening root: the `output_dir` in `playlist_config.yml`. A song has a
mix exactly when that resolves to an existing file. The legacy `mix_file` key SHALL be
ignored. Every consumer of a song's mix SHALL use this one resolution.

#### Scenario: All consumers agree
- **WHEN** a song's `listening_mp3` resolves to a file
- **THEN** `scan_songs()` reports `has_mix: true`, the mix info and stream endpoints
  serve that file, side-duration refresh reads it, and playlist sync copies it

#### Scenario: Reading the root has no side effects
- **WHEN** the listening root is resolved and no `playlist_config.yml` exists
- **THEN** the default `output_dir` is used and no `playlist_config.yml` is written

#### Scenario: Relative path resolves under the listening root
- **WHEN** `output_dir` is `.../White/Listening` and a song's `listening_mp3` is
  `Thirty-Two Evans.mp3`, and that file exists
- **THEN** the song has `has_mix: true` and its mix is `.../White/Listening/Thirty-Two Evans.mp3`

#### Scenario: Missing file
- **WHEN** `listening_mp3` names a file that does not exist under the listening root
- **THEN** the song has `has_mix: false` and is excluded from all playlist buckets

#### Scenario: Legacy mix_file only
- **WHEN** a song's `song_context.yml` has an absolute `mix_file` but no `listening_mp3`
- **THEN** the song has `has_mix: false`

#### Scenario: Loose mixes survive a sync
- **WHEN** mixes live loose in the listening root and a sync runs
- **THEN** only audio inside `Rejects/`, `Review/` and `White Album WiP/` is cleared, and
  the loose source mixes are untouched
