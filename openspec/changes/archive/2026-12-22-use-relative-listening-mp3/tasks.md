## 1. Resolver
- [x] 1.1 `listening_root()`, non-writing `read_playlist_config()`, `read_listening_mp3()`, `read_mix_path(production_path, root)` in `playlist_sync`
- [x] 1.2 `to_listening_relative()`: normalise to root-relative; reject paths outside the root and in bucket folders
- [x] 1.3 Thread the listening root through playlist sync filename and copy helpers

## 2. API
- [x] 2.1 `scan_songs()` `has_mix` resolves `listening_mp3`
- [x] 2.2 Mix info, stream and set endpoints (active-production and per-song) share one resolver; set writes `listening_mp3` and drops `mix_file`
- [x] 2.3 Side-duration refresh reads through the resolver

## 3. Tests
- [x] 3.1 Update fixtures to store mixes relative to a test listening root
- [x] 3.2 New tests: relative resolution, legacy `mix_file` ignored, config read has no side effects, setter normalisation, 400 for outside or bucket paths, `mix_file` removed on set

## 4. Data migration
- [x] 4.1 Back up every `song_context.yml` `mix_file` value to `mix_file_backup.yml` at the album root
- [x] 4.2 Set `listening_mp3` on the 21 placed songs (mapping agreed 2026-12-21)
- [x] 4.3 Remove `mix_file` from every `song_context.yml`
- [x] 4.4 Verify all 21 placed songs report `has_mix: true` and refresh `sides.yml` durations

## 5. Release
- [x] 5.1 Bump `white-composition` 0.12.0 → 0.13.0 and `white-api` 0.7.0 → 0.8.0
