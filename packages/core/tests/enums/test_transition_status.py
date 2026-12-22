import enum

import pytest
import yaml

from white_core.enums import TransitionStatus

EXPECTED = {
    "PLANNED": "planned",
    "IN_PROGRESS": "in_progress",
    "DONE": "done",
}


def test_members_and_values():
    assert set(TransitionStatus.__members__.keys()) == set(EXPECTED.keys())
    for name, value in EXPECTED.items():
        assert getattr(TransitionStatus, name).value == value


def test_members_are_str_enums():
    for member in TransitionStatus:
        assert isinstance(member, str)
        assert isinstance(member, enum.Enum)
        assert member == member.value


@pytest.mark.parametrize("member", list(TransitionStatus))
def test_yaml_round_trip(member):
    dumped = yaml.safe_dump({"status": member.value})
    assert TransitionStatus(yaml.safe_load(dumped)["status"]) is member


def test_invalid_value_raises():
    with pytest.raises(ValueError):
        TransitionStatus("abandoned")
