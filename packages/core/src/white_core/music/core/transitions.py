"""Pydantic models for LP-side song transitions (`transitions.yml`)."""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator

from white_core.enums.transition_status import TransitionStatus


class TransitionEntry(BaseModel):
    """One dated note in a transition's log."""

    created_at: datetime
    text: str

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("entry text must not be empty")
        return value


class Transition(BaseModel):
    """The join from one song to the next, keyed by the ordered pair of song ids."""

    from_song_id: str
    to_song_id: str
    status: TransitionStatus = TransitionStatus.PLANNED
    entries: list[TransitionEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _distinct_songs(self) -> "Transition":
        if self.from_song_id == self.to_song_id:
            raise ValueError("a song cannot transition to itself")
        return self


class TransitionsDocument(BaseModel):
    """All transition records for the album; at most one per ordered pair."""

    transitions: list[Transition] = Field(default_factory=list)

    def find(self, from_song_id: str, to_song_id: str) -> Transition | None:
        return next(
            (
                t
                for t in self.transitions
                if t.from_song_id == from_song_id and t.to_song_id == to_song_id
            ),
            None,
        )
