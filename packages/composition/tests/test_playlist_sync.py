"""Tests for playlist_sync."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml
from mutagen.id3 import ID3, TALB, TIT2, ID3NoHeaderError

from white_composition.lp_sides import SidesDocument, assign_song
from white_composition.playlist_sync import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WIP_ALBUM_TITLE,
    PlaylistConfig,
    classify_songs,
    listening_root,
    load_playlist_config,
    material_produced_seconds,
    read_mix_path,
    read_playlist_config,
    save_playlist_config,
    sync_playlists,
    to_listening_relative,
)


def _write_mp3(path, seconds: float = 2.0, samplerate: int = 8000):
    # MP3 encoding isn't reliably available across libsndfile builds, so this
    # writes real WAV bytes under a `.mp3` filename — sf.info() (used by
    # mix_duration_seconds) reads format from the file header, not the
    # extension, so duration extraction still works; only the `.mp3` suffix
    # filter in material_produced_seconds cares about the filename.
    samples = np.zeros(int(seconds * samplerate), dtype="float32")
    sf.write(str(path), samples, samplerate, format="WAV")


def _make_song(
    tmp_path,
    song_id: str,
    title: str,
    *,
    has_mix: bool = True,
    lifecycle_status: str | None = None,
    lp_consideration: str = "not_considered",
    mix_ext: str = ".mp3",
    production_slug: str | None = None,
) -> dict:
    prod_dir = tmp_path / "productions" / song_id
    prod_dir.mkdir(parents=True, exist_ok=True)
    ctx: dict = {}
    if has_mix:
        # Mixes live loose in the listening root (the sync output dir), named
        # by a `listening_mp3` path relative to it.
        listening = tmp_path / "Listening"
        listening.mkdir(exist_ok=True)
        mix_path = listening / f"{song_id}_mix{mix_ext}"
        mix_path.write_bytes(b"fake audio bytes")
        ctx["listening_mp3"] = mix_path.name
    with open(prod_dir / "song_context.yml", "w") as f:
        yaml.dump(ctx, f)
    return {
        "id": song_id,
        "production_slug": production_slug or song_id,
        "production_path": str(prod_dir),
        "title": title,
        "has_mix": has_mix,
        "lifecycle_status": lifecycle_status,
        "lp_consideration": lp_consideration,
    }


class TestPlaylistConfig:
    def test_default_materialized_on_first_read(self, tmp_path):
        config = load_playlist_config(tmp_path)
        assert config.output_dir == DEFAULT_OUTPUT_DIR
        assert (tmp_path / "playlist_config.yml").exists()

    def test_default_wip_album_title(self, tmp_path):
        assert load_playlist_config(tmp_path).wip_album_title == DEFAULT_WIP_ALBUM_TITLE

    def test_legacy_config_without_album_title_gets_default(self, tmp_path):
        (tmp_path / "playlist_config.yml").write_text("output_dir: /tmp/custom\n")
        loaded = load_playlist_config(tmp_path)
        assert loaded.output_dir == "/tmp/custom"
        assert loaded.wip_album_title == DEFAULT_WIP_ALBUM_TITLE

    def test_round_trip(self, tmp_path):
        save_playlist_config(tmp_path, PlaylistConfig(output_dir="/tmp/custom"))
        loaded = load_playlist_config(tmp_path)
        assert loaded.output_dir == "/tmp/custom"


class TestClassifySongs:
    def test_rejects_bucket(self, tmp_path):
        scrapped = _make_song(
            tmp_path, "s1", "Scrapped Song", lifecycle_status="scrapped"
        )
        abandoned = _make_song(
            tmp_path, "s2", "Abandoned Song", lifecycle_status="abandoned"
        )
        result = classify_songs([scrapped, abandoned], SidesDocument.empty())
        ids = {s["id"] for s in result["rejects"]}
        assert ids == {"s1", "s2"}
        assert result["review"] == []
        assert result["wip"] == []

    def test_review_bucket(self, tmp_path):
        active = _make_song(tmp_path, "s1", "Active Song")
        merged = _make_song(tmp_path, "s2", "Merged Song", lifecycle_status="merged")
        result = classify_songs([active, merged], SidesDocument.empty())
        ids = {s["id"] for s in result["review"]}
        assert ids == {"s1", "s2"}

    def test_placed_excluded_from_review_even_if_rejected_status(self, tmp_path):
        """lp_consideration == placed always wins, regardless of lifecycle_status."""
        song = _make_song(
            tmp_path,
            "s1",
            "Placed Song",
            lifecycle_status="scrapped",
            lp_consideration="placed",
        )
        result = classify_songs([song], SidesDocument.empty())
        assert result["rejects"] == []
        assert result["review"] == []
        assert [s["id"] for s in result["wip"]] == ["s1"]

    def test_no_mix_excluded_from_all_buckets(self, tmp_path):
        song = _make_song(tmp_path, "s1", "No Mix", has_mix=False)
        result = classify_songs([song], SidesDocument.empty())
        assert result["rejects"] == []
        assert result["review"] == []
        assert result["wip"] == []

    def test_wip_ordered_by_side_and_position(self, tmp_path):
        song_a = _make_song(tmp_path, "a", "Song A", lp_consideration="placed")
        song_b = _make_song(tmp_path, "b", "Song B", lp_consideration="placed")
        song_c = _make_song(tmp_path, "c", "Song C", lp_consideration="placed")
        doc = SidesDocument.empty()
        assign_song(doc, "b", "A", 0, 100.0)
        assign_song(doc, "c", "A", 1, 100.0)
        assign_song(doc, "a", "B", 0, 100.0)

        result = classify_songs([song_a, song_b, song_c], doc)
        ordered_ids = [s["id"] for s in result["wip"]]
        assert ordered_ids == ["b", "c", "a"]
        assert result["wip"][0]["_side"] == "A"
        assert result["wip"][2]["_side"] == "B"

    def test_unsequenced_placed_song_appended_at_end(self, tmp_path):
        sequenced = _make_song(tmp_path, "seq", "Sequenced", lp_consideration="placed")
        unsequenced = _make_song(
            tmp_path, "unseq", "Unsequenced", lp_consideration="placed"
        )
        doc = SidesDocument.empty()
        assign_song(doc, "seq", "A", 0, 100.0)

        result = classify_songs([sequenced, unsequenced], doc)
        ordered_ids = [s["id"] for s in result["wip"]]
        assert ordered_ids == ["seq", "unseq"]
        assert result["wip"][1]["_side"] is None


class TestSyncPlaylists:
    def test_full_rebuild_populates_each_bucket(self, tmp_path):
        rejected = _make_song(tmp_path, "r1", "Rejected", lifecycle_status="scrapped")
        reviewed = _make_song(tmp_path, "v1", "Reviewed")
        placed = _make_song(tmp_path, "p1", "Placed", lp_consideration="placed")
        output_dir = tmp_path / "Listening"

        counts = sync_playlists(
            [rejected, reviewed, placed], SidesDocument.empty(), str(output_dir)
        )

        assert counts == {"rejects": 1, "review": 1, "wip": 1}
        assert (output_dir / "Rejects" / "REJECT_Rejected.mp3").exists()
        assert (output_dir / "Review" / "Reviewed.mp3").exists()
        assert (output_dir / "White Album WiP" / "99_unsequenced_Placed.mp3").exists()

    def test_rejects_filenames_are_prefixed_review_is_not(self, tmp_path):
        """Apple Music flattens folder structure on import, so Rejects and Review
        tracks with similar titles are otherwise indistinguishable once synced."""
        rejected = _make_song(tmp_path, "r1", "Overlap", lifecycle_status="scrapped")
        reviewed = _make_song(tmp_path, "v1", "Overlap Too")
        output_dir = tmp_path / "Listening"

        sync_playlists([rejected, reviewed], SidesDocument.empty(), str(output_dir))

        assert (output_dir / "Rejects" / "REJECT_Overlap.mp3").exists()
        assert (output_dir / "Review" / "Overlap Too.mp3").exists()

    def test_stale_file_removed_on_rebuild(self, tmp_path):
        output_dir = tmp_path / "Listening"
        song = _make_song(tmp_path, "r1", "Rejected", lifecycle_status="scrapped")

        sync_playlists([song], SidesDocument.empty(), str(output_dir))
        assert (output_dir / "Rejects" / "REJECT_Rejected.mp3").exists()

        # Song no longer matches any bucket (mix removed) -> file should disappear.
        song["has_mix"] = False
        sync_playlists([song], SidesDocument.empty(), str(output_dir))
        assert not (output_dir / "Rejects" / "REJECT_Rejected.mp3").exists()


def _id3(path):
    try:
        return ID3(str(path))
    except ID3NoHeaderError:
        return None


class TestWipTagging:
    def _placed(self, tmp_path, song_id, title, **kw):
        return _make_song(tmp_path, song_id, title, lp_consideration="placed", **kw)

    def test_sequenced_wip_mp3_gets_album_and_track(self, tmp_path):
        a = self._placed(tmp_path, "a", "First")
        b = self._placed(tmp_path, "b", "Second")
        doc = SidesDocument.empty()
        assign_song(doc, "a", "A", 0, 100.0)
        assign_song(doc, "b", "B", 0, 100.0)
        out = tmp_path / "Listening"

        sync_playlists([a, b], doc, str(out), wip_album_title="White (Demo)")

        wip = out / "White Album WiP"
        first = _id3(wip / "01_A_First.mp3")
        second = _id3(wip / "02_B_Second.mp3")
        assert str(first["TALB"]) == "White (Demo)"
        assert str(first["TRCK"]) == "1/2"
        assert str(second["TALB"]) == "White (Demo)"
        assert str(second["TRCK"]) == "2/2"

    def test_unsequenced_wip_mp3_has_album_but_no_track(self, tmp_path):
        song = self._placed(tmp_path, "u", "Loose")
        out = tmp_path / "Listening"

        sync_playlists([song], SidesDocument.empty(), str(out))

        tags = _id3(out / "White Album WiP" / "99_unsequenced_Loose.mp3")
        assert str(tags["TALB"]) == DEFAULT_WIP_ALBUM_TITLE
        assert "TRCK" not in tags

    def _set_context(self, tmp_path, song_id, **fields):
        ctx_path = tmp_path / "productions" / song_id / "song_context.yml"
        ctx = yaml.safe_load(ctx_path.read_text()) or {}
        ctx.update(fields)
        ctx_path.write_text(yaml.dump(ctx))

    def test_title_tag_uses_context_song_slug_but_filename_uses_title(self, tmp_path):
        song = self._placed(tmp_path, "e", "The Evans Street Blank Reel")
        self._set_context(tmp_path, "e", title="Ignored", song_slug="Blank Reel")
        doc = SidesDocument.empty()
        assign_song(doc, "e", "D", 0, 100.0)
        out = tmp_path / "Listening"

        sync_playlists([song], doc, str(out))

        copy = out / "White Album WiP" / "01_D_The Evans Street Blank Reel.mp3"
        assert str(_id3(copy)["TIT2"]) == "Blank Reel"

    def test_blank_song_slug_uses_context_title(self, tmp_path):
        song = self._placed(tmp_path, "e", "The Evans Street Blank Reel")
        self._set_context(tmp_path, "e", title="Blank Reel", song_slug="")
        out = tmp_path / "Listening"

        sync_playlists([song], SidesDocument.empty(), str(out))

        copy = (
            out / "White Album WiP" / "99_unsequenced_The Evans Street Blank Reel.mp3"
        )
        assert str(_id3(copy)["TIT2"]) == "Blank Reel"

    def test_no_context_title_falls_back_to_song_title(self, tmp_path):
        song = self._placed(tmp_path, "t", "Real Fun")
        self._set_context(tmp_path, "t", song_slug="  ")
        src = tmp_path / "Listening" / "t_mix.mp3"
        stale = ID3()
        stale.add(TIT2(encoding=3, text="Old Session Name"))
        stale.save(str(src))
        out = tmp_path / "Listening"

        sync_playlists([song], SidesDocument.empty(), str(out))

        tags = _id3(out / "White Album WiP" / "99_unsequenced_Real Fun.mp3")
        assert str(tags["TIT2"]) == "Real Fun"

    def test_source_mix_is_unchanged(self, tmp_path):
        song = self._placed(tmp_path, "s", "Source")
        mix = tmp_path / "Listening" / "s_mix.mp3"
        before = mix.read_bytes()

        sync_playlists([song], SidesDocument.empty(), str(tmp_path / "Listening"))

        assert mix.read_bytes() == before

    def test_rejects_and_review_keep_original_tags(self, tmp_path):
        rejected = _make_song(tmp_path, "r", "Rej", lifecycle_status="scrapped")
        reviewed = _make_song(tmp_path, "v", "Rev")
        for sid in ("r", "v"):
            src = tmp_path / "Listening" / f"{sid}_mix.mp3"
            original = ID3()
            original.add(TALB(encoding=3, text="Session Bounce"))
            original.save(str(src))
        out = tmp_path / "Listening"

        sync_playlists([rejected, reviewed], SidesDocument.empty(), str(out))

        assert str(_id3(out / "Rejects" / "REJECT_Rej.mp3")["TALB"]) == "Session Bounce"
        assert str(_id3(out / "Review" / "Rev.mp3")["TALB"]) == "Session Bounce"

    def test_non_mp3_wip_mix_copied_untagged(self, tmp_path):
        song = self._placed(tmp_path, "w", "Wave", mix_ext=".wav")
        out = tmp_path / "Listening"

        counts = sync_playlists([song], SidesDocument.empty(), str(out))

        copy = out / "White Album WiP" / "99_unsequenced_Wave.wav"
        assert counts["wip"] == 1
        assert copy.read_bytes() == b"fake audio bytes"

    def test_tagging_failure_does_not_abort_sync(self, tmp_path, monkeypatch):
        a = self._placed(tmp_path, "a", "One")
        b = self._placed(tmp_path, "b", "Two")

        def boom(path, tag):
            raise RuntimeError("bad tag")

        monkeypatch.setattr("white_composition.playlist_sync._tag_wip_copy", boom)
        out = tmp_path / "Listening"

        counts = sync_playlists([a, b], SidesDocument.empty(), str(out))

        assert counts["wip"] == 2
        assert len(list((out / "White Album WiP").iterdir())) == 2

    def test_tagging_failure_logs_traceback(self, tmp_path, monkeypatch, caplog):
        a = self._placed(tmp_path, "a", "One")

        def boom(path, tag):
            raise RuntimeError("bad tag")

        monkeypatch.setattr("white_composition.playlist_sync._tag_wip_copy", boom)
        out = tmp_path / "Listening"

        with caplog.at_level("WARNING", logger="white_composition.playlist_sync"):
            sync_playlists([a], SidesDocument.empty(), str(out))

        failures = [r for r in caplog.records if "Could not tag" in r.getMessage()]
        assert len(failures) == 1
        assert failures[0].exc_info is not None
        assert failures[0].exc_info[0] is RuntimeError


class TestMaterialProducedSeconds:
    def test_sums_only_top_level_mp3s(self, tmp_path):
        output_dir = tmp_path / "Listening"
        output_dir.mkdir()
        _write_mp3(output_dir / "a.mp3", seconds=3.0)
        _write_mp3(output_dir / "b.mp3", seconds=2.0)
        (output_dir / "notes.txt").write_text("not audio")
        subdir = output_dir / "Rejects"
        subdir.mkdir()
        _write_mp3(subdir / "c.mp3", seconds=10.0)

        total, count = material_produced_seconds(str(output_dir))

        assert total == 5.0
        assert count == 2

    def test_missing_dir_returns_zero(self, tmp_path):
        total, count = material_produced_seconds(str(tmp_path / "nope"))
        assert (total, count) == (0.0, 0)

    def test_ignores_non_mp3_extensions(self, tmp_path):
        output_dir = tmp_path / "Listening"
        output_dir.mkdir()
        _write_mp3(output_dir / "a.wav", seconds=3.0)

        total, count = material_produced_seconds(str(output_dir))

        assert (total, count) == (0.0, 0)

    def test_unrelated_file_outside_subfolders_untouched(self, tmp_path):
        output_dir = tmp_path / "Listening"
        output_dir.mkdir(parents=True)
        sentinel = output_dir / "not_ours.txt"
        sentinel.write_text("leave me alone")

        song = _make_song(tmp_path, "r1", "Rejected", lifecycle_status="scrapped")
        sync_playlists([song], SidesDocument.empty(), str(output_dir))

        assert sentinel.exists()

    def test_non_audio_file_inside_subfolder_untouched(self, tmp_path):
        output_dir = tmp_path / "Listening"
        (output_dir / "Rejects").mkdir(parents=True)
        ds_store = output_dir / "Rejects" / ".DS_Store"
        ds_store.write_text("finder metadata")

        sync_playlists([], SidesDocument.empty(), str(output_dir))
        assert ds_store.exists()

    def test_title_collision_gets_suffixed(self, tmp_path):
        song_1 = _make_song(tmp_path, "dup1", "Same Title", lifecycle_status="scrapped")
        song_2 = _make_song(
            tmp_path, "dup2", "Same Title", lifecycle_status="abandoned"
        )
        output_dir = tmp_path / "Listening"
        sync_playlists([song_1, song_2], SidesDocument.empty(), str(output_dir))

        rejects_dir = output_dir / "Rejects"
        names = {p.name for p in rejects_dir.iterdir()}
        assert names == {"REJECT_Same Title_dup1.mp3", "REJECT_Same Title_dup2.mp3"}

    def test_wip_numeric_prefix_order(self, tmp_path):
        song_a = _make_song(tmp_path, "a", "Alpha", lp_consideration="placed")
        song_b = _make_song(tmp_path, "b", "Beta", lp_consideration="placed")
        doc = SidesDocument.empty()
        assign_song(doc, "b", "A", 0, 100.0)
        assign_song(doc, "a", "B", 0, 100.0)
        output_dir = tmp_path / "Listening"

        sync_playlists([song_a, song_b], doc, str(output_dir))

        wip_dir = output_dir / "White Album WiP"
        names = sorted(p.name for p in wip_dir.iterdir())
        assert names == ["01_A_Beta.mp3", "02_B_Alpha.mp3"]

    def test_unsequenced_wip_title_collision_gets_suffixed(self, tmp_path):
        """Two unsequenced placed songs sharing a title both get the fixed
        '99_unsequenced_' prefix — without collision suffixing they'd map to
        the same filename and one copy would silently overwrite the other."""
        song_1 = _make_song(tmp_path, "dup1", "Same Title", lp_consideration="placed")
        song_2 = _make_song(tmp_path, "dup2", "Same Title", lp_consideration="placed")
        output_dir = tmp_path / "Listening"

        counts = sync_playlists(
            [song_1, song_2], SidesDocument.empty(), str(output_dir)
        )

        assert counts["wip"] == 2
        wip_dir = output_dir / "White Album WiP"
        names = {p.name for p in wip_dir.iterdir()}
        assert names == {
            "99_unsequenced_Same Title_dup1.mp3",
            "99_unsequenced_Same Title_dup2.mp3",
        }

    def test_unchanged_file_not_recopied(self, tmp_path):
        song = _make_song(tmp_path, "r1", "Rejected", lifecycle_status="scrapped")
        output_dir = tmp_path / "Listening"
        sync_playlists([song], SidesDocument.empty(), str(output_dir))

        dest = output_dir / "Rejects" / "REJECT_Rejected.mp3"
        first_mtime = dest.stat().st_mtime_ns

        sync_playlists([song], SidesDocument.empty(), str(output_dir))
        assert dest.stat().st_mtime_ns == first_mtime

    def test_empty_output_dir_raises(self):
        try:
            sync_playlists([], SidesDocument.empty(), "")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass

    def test_home_directory_output_dir_raises(self):
        try:
            sync_playlists([], SidesDocument.empty(), "~")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


class TestListeningMp3:
    def _ctx(self, tmp_path, ctx: dict):
        prod = tmp_path / "prod"
        prod.mkdir(exist_ok=True)
        with open(prod / "song_context.yml", "w") as f:
            yaml.dump(ctx, f)
        return prod

    def test_resolves_relative_to_root(self, tmp_path):
        root = tmp_path / "Listening"
        root.mkdir()
        (root / "Thirty-Two Evans.mp3").write_bytes(b"x")
        prod = self._ctx(tmp_path, {"listening_mp3": "Thirty-Two Evans.mp3"})
        assert read_mix_path(prod, root) == root / "Thirty-Two Evans.mp3"

    def test_missing_file_is_none(self, tmp_path):
        prod = self._ctx(tmp_path, {"listening_mp3": "Gone.mp3"})
        assert read_mix_path(prod, tmp_path / "Listening") is None

    def test_legacy_absolute_mix_file_is_ignored(self, tmp_path):
        mix = tmp_path / "old.mp3"
        mix.write_bytes(b"x")
        prod = self._ctx(tmp_path, {"mix_file": str(mix)})
        assert read_mix_path(prod, tmp_path) is None

    def test_root_comes_from_config_without_writing_it(self, tmp_path):
        assert listening_root(tmp_path) == Path(DEFAULT_OUTPUT_DIR)
        assert not (tmp_path / "playlist_config.yml").exists()
        save_playlist_config(tmp_path, PlaylistConfig(output_dir=str(tmp_path / "L")))
        assert listening_root(tmp_path) == tmp_path / "L"
        assert read_playlist_config(None).output_dir == DEFAULT_OUTPUT_DIR

    def test_relative_name_kept(self, tmp_path):
        assert to_listening_relative("I Yield.mp3", tmp_path) == "I Yield.mp3"

    def test_absolute_inside_root_made_relative(self, tmp_path):
        path = str(tmp_path / "Side D" / "I Yield.mp3")
        assert to_listening_relative(path, tmp_path) == "Side D/I Yield.mp3"

    @pytest.mark.parametrize("bad", ["/elsewhere/x.mp3", "../x.mp3", "", "  "])
    def test_outside_root_or_empty_rejected(self, tmp_path, bad):
        with pytest.raises(ValueError):
            to_listening_relative(bad, tmp_path / "Listening")

    @pytest.mark.parametrize("bucket", ["Rejects", "Review", "White Album WiP"])
    def test_bucket_folders_rejected(self, tmp_path, bucket):
        with pytest.raises(ValueError):
            to_listening_relative(f"{bucket}/x.mp3", tmp_path)
