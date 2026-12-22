from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from white_core.enums import TransitionStatus
from white_core.music.core.transitions import (
    Transition,
    TransitionEntry,
    TransitionsDocument,
)

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def test_new_transition_defaults_to_planned_with_empty_log():
    t = Transition(from_song_id="a", to_song_id="b")
    assert t.status is TransitionStatus.PLANNED
    assert t.entries == []


def test_status_coerced_from_string():
    t = Transition(from_song_id="a", to_song_id="b", status="in_progress")
    assert t.status is TransitionStatus.IN_PROGRESS


def test_invalid_status_rejected():
    with pytest.raises(ValidationError):
        Transition(from_song_id="a", to_song_id="b", status="abandoned")


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_entry_text_rejected(text):
    with pytest.raises(ValidationError):
        TransitionEntry(created_at=NOW, text=text)


def test_self_transition_rejected():
    with pytest.raises(ValidationError):
        Transition(from_song_id="a", to_song_id="a")


def test_find_matches_ordered_pair_only():
    doc = TransitionsDocument(
        transitions=[Transition(from_song_id="a", to_song_id="b")]
    )
    assert doc.find("a", "b") is doc.transitions[0]
    assert doc.find("b", "a") is None


def test_document_round_trips_through_dump():
    doc = TransitionsDocument(
        transitions=[
            Transition(
                from_song_id="a",
                to_song_id="b",
                status="done",
                entries=[TransitionEntry(created_at=NOW, text="crossfade")],
            )
        ]
    )
    restored = TransitionsDocument.model_validate(doc.model_dump(mode="json"))
    assert restored == doc
