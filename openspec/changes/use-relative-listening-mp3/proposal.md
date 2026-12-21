# Change: Store each song's mix as a relative `listening_mp3` path

## Why

Each song's mix is stored as an absolute `mix_file` path in `song_context.yml`. The
work-in-progress MP3s were re-bounced into `.../White/Listening` under shorter names
(`Thirty-Two Evans.mp3`, `I Yield.mp3`, ...). After that, 145 of 149 `mix_file` paths
pointed at files that no longer exist. Every placed song except four dropped out of
`has_mix`, side durations and playlist sync. Absolute paths break whenever the
Listening folder or a file in it moves or is renamed.

An earlier draft of this change also laid the album out as sides on a timeline, with a
separate layer for purpose-built transitions. Transitions will be baked into the
intro/outro of each song's Logic project instead, so they need no data model. The
existing `sides.yml` (four ordered sides, cached durations, soft 1200s
`side_limit_seconds` with `over_limit`) already covers the side layout.

## What Changes

- **New field**: `song_context.yml` stores `listening_mp3`, a path relative to the
  *listening root*. The listening root is the playlist `output_dir` from
  `playlist_config.yml`; it defaults to `.../White/Listening`.
- **`mix_file` is retired**: it is no longer read. Setting a mix writes `listening_mp3` and
  removes any `mix_file` key from that song's `song_context.yml`.
- **One resolver** (`white_composition.playlist_sync.read_mix_path`) is used by
  `scan_songs()` `has_mix`, the mix info/stream endpoints, side-duration refresh and
  playlist sync.
- **Setting a mix** (`POST /production/mix/set`, `POST /songs/{id}/mix/set`) accepts a
  bare filename, a relative path, or an absolute path inside the listening root, and
  stores it relative. It returns 400 for a path outside the root, or for one inside the
  `Rejects/`, `Review/` or `White Album WiP/` folders, which sync wipes on every rebuild.
- **Mix info responses** add `listening_mp3`, the stored relative value. `mix_file` is
  now the resolved absolute path, or `null`, so existing client code keeps working.
- **Data migration** (one-off, not code): set `listening_mp3` on the 21 placed songs and
  remove the stale `mix_file` from every `song_context.yml`. A backup of the old values
  is kept at the album root.

## Impact

- Affected specs: `lp-side-sequencing` (MODIFIED), `listening-playlist-sync` (ADDED)
- Affected code: `white_composition/playlist_sync.py`, `white_api/candidate_server.py`
- Client: no change required; the mix-path box still accepts an absolute path under
  Listening.
- **Breaking for data**: a song with only `mix_file` shows as having no mix until
  `listening_mp3` is set.
