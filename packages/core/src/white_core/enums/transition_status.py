from enum import Enum


class TransitionStatus(str, Enum):
    """Progress of the transition between two consecutive songs on an LP side."""

    PLANNED = "planned"
    IN_PROGRESS = "in_progress"
    DONE = "done"
