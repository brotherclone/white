"""Tests for transitions (side-transitions storage and log behavior)."""

from datetime import datetime, timedelta, timezone

import pytest
import yaml
from pydantic import ValidationError

from white_composition.transitions import (
    TRANSITIONS_FILENAME,
    add_entry,
    load_transitions,
    save_transitions,
    set_status,
)
from white_core.enums import TransitionStatus
from white_core.music.core.transitions import TransitionsDocument

T0 = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


class TestLoadSave:
    def test_missing_file_reads_empty_and_is_not_created(self, tmp_path):
        doc = load_transitions(tmp_path)
        assert doc.transitions == []
        assert not (tmp_path / TRANSITIONS_FILENAME).exists()

    def test_file_created_on_first_write_with_one_record(self, tmp_path):
        doc = load_transitions(tmp_path)
        set_status(doc, "a", "b", TransitionStatus.IN_PROGRESS)
        save_transitions(tmp_path, doc)

        reloaded = load_transitions(tmp_path)
        assert len(reloaded.transitions) == 1
        t = reloaded.transitions[0]
        assert (t.from_song_id, t.to_song_id, t.status) == (
            "a",
            "b",
            TransitionStatus.IN_PROGRESS,
        )
        assert t.entries == []

    def test_round_trip_preserves_entries_and_status_as_plain_yaml(self, tmp_path):
        doc = TransitionsDocument()
        add_entry(doc, "a", "b", "try tape-stop", now=T0)
        set_status(doc, "a", "b", "done")
        save_transitions(tmp_path, doc)

        raw = yaml.safe_load((tmp_path / TRANSITIONS_FILENAME).read_text())
        assert raw["transitions"][0]["status"] == "done"
        assert load_transitions(tmp_path) == doc

    def test_long_song_ids_are_not_wrapped(self, tmp_path):
        long_id = "white-" + "x" * 120 + "__thread_v1"
        doc = TransitionsDocument()
        add_entry(doc, long_id, "b", "note", now=T0)
        save_transitions(tmp_path, doc)
        assert long_id in (tmp_path / TRANSITIONS_FILENAME).read_text()


class TestSetStatus:
    def test_creates_record_with_given_status_and_empty_log(self):
        doc = TransitionsDocument()
        t = set_status(doc, "a", "b", "in_progress")
        assert t.status is TransitionStatus.IN_PROGRESS
        assert t.entries == []
        assert doc.transitions == [t]

    def test_updates_existing_record_without_duplicating(self):
        doc = TransitionsDocument()
        add_entry(doc, "a", "b", "first", now=T0)
        set_status(doc, "a", "b", "done")
        assert len(doc.transitions) == 1
        assert doc.transitions[0].status is TransitionStatus.DONE
        assert [e.text for e in doc.transitions[0].entries] == ["first"]

    def test_invalid_status_creates_nothing(self):
        doc = TransitionsDocument()
        with pytest.raises(ValueError):
            set_status(doc, "a", "b", "abandoned")
        assert doc.transitions == []

    def test_reverse_pair_is_a_separate_record(self):
        doc = TransitionsDocument()
        set_status(doc, "a", "b", "done")
        assert doc.find("b", "a") is None
        set_status(doc, "b", "a", "planned")
        assert len(doc.transitions) == 2
        assert doc.find("a", "b").status is TransitionStatus.DONE
        assert doc.find("b", "a").status is TransitionStatus.PLANNED

    def test_self_transition_rejected(self):
        doc = TransitionsDocument()
        with pytest.raises(ValidationError):
            set_status(doc, "a", "a", "planned")
        assert doc.transitions == []


class TestAddEntry:
    def test_creates_planned_record_with_single_entry(self):
        doc = TransitionsDocument()
        t = add_entry(doc, "a", "b", "sustain the drone", now=T0)
        assert t.status is TransitionStatus.PLANNED
        assert [(e.created_at, e.text) for e in t.entries] == [
            (T0, "sustain the drone")
        ]

    def test_entries_keep_insertion_order_with_timestamps(self):
        doc = TransitionsDocument()
        for i, text in enumerate(["one", "two", "three"]):
            add_entry(doc, "a", "b", text, now=T0 + timedelta(minutes=i))
        entries = doc.find("a", "b").entries
        assert [e.text for e in entries] == ["one", "two", "three"]
        assert [e.created_at for e in entries] == [
            T0,
            T0 + timedelta(minutes=1),
            T0 + timedelta(minutes=2),
        ]

    def test_default_timestamp_is_now(self):
        doc = TransitionsDocument()
        before = datetime.now(timezone.utc)
        t = add_entry(doc, "a", "b", "note")
        assert before <= t.entries[0].created_at <= datetime.now(timezone.utc)

    @pytest.mark.parametrize("text", ["", "   "])
    def test_empty_text_leaves_document_unchanged(self, text):
        doc = TransitionsDocument()
        add_entry(doc, "a", "b", "kept", now=T0)
        with pytest.raises(ValidationError):
            add_entry(doc, "a", "b", text)
        with pytest.raises(ValidationError):
            add_entry(doc, "c", "d", text)
        assert len(doc.transitions) == 1
        assert [e.text for e in doc.transitions[0].entries] == ["kept"]

    def test_record_survives_independent_of_order(self, tmp_path):
        # Records are keyed by pair, never by position: nothing about the sides
        # sequence is stored, so a later reorder cannot reattach this record.
        doc = TransitionsDocument()
        add_entry(doc, "a", "b", "crossfade", now=T0)
        save_transitions(tmp_path, doc)
        raw = yaml.safe_load((tmp_path / TRANSITIONS_FILENAME).read_text())
        assert set(raw["transitions"][0]) == {
            "from_song_id",
            "to_song_id",
            "status",
            "entries",
        }
