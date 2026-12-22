"""Load, save and update song transitions in `transitions.yml` at the album root.

A transition is the join from one song to the next on an LP side, keyed by the
ordered pair of song ids so reordering the sides never reattaches its notes to a
different pair. The file is kept apart from `sides.yml`, which is rewritten on
every drag.
"""

from datetime import datetime, timezone
from pathlib import Path

import yaml

from white_core.enums.transition_status import TransitionStatus
from white_core.music.core.transitions import (
    Transition,
    TransitionEntry,
    TransitionsDocument,
)

TRANSITIONS_FILENAME = "transitions.yml"


def load_transitions(album_dir: Path) -> TransitionsDocument:
    """Load transitions.yml, or an empty document if absent. Never creates the file."""
    path = Path(album_dir) / TRANSITIONS_FILENAME
    if not path.exists():
        return TransitionsDocument()
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return TransitionsDocument.model_validate(data)


def save_transitions(album_dir: Path, doc: TransitionsDocument) -> Path:
    """Write transitions.yml to the album root."""
    path = Path(album_dir) / TRANSITIONS_FILENAME
    with open(path, "w") as f:
        yaml.dump(
            doc.model_dump(mode="json"),
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=float("inf"),
        )
    return path


def _get_or_create(
    doc: TransitionsDocument, from_song_id: str, to_song_id: str
) -> Transition:
    existing = doc.find(from_song_id, to_song_id)
    if existing is not None:
        return existing
    # Validates from != to before anything is appended.
    created = Transition(from_song_id=from_song_id, to_song_id=to_song_id)
    doc.transitions.append(created)
    return created


def set_status(
    doc: TransitionsDocument,
    from_song_id: str,
    to_song_id: str,
    status: TransitionStatus | str,
) -> Transition:
    """Set a pair's status, creating its record if needed. Mutates `doc`."""
    status = TransitionStatus(status)
    transition = _get_or_create(doc, from_song_id, to_song_id)
    transition.status = status
    return transition


def add_entry(
    doc: TransitionsDocument,
    from_song_id: str,
    to_song_id: str,
    text: str,
    now: datetime | None = None,
) -> Transition:
    """Append a timestamped log entry, creating a `planned` record if needed. Mutates `doc`."""
    entry = TransitionEntry(created_at=now or datetime.now(timezone.utc), text=text)
    transition = _get_or_create(doc, from_song_id, to_song_id)
    transition.entries.append(entry)
    return transition
