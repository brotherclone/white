"""Tests for /transitions endpoints (side-transitions)."""

import pytest
import yaml
from fastapi.testclient import TestClient

from white_api.candidate_server import create_app

A = "thread-a__song_one"
B = "thread-a__song_two"


@pytest.fixture
def sw_dir(tmp_path):
    d = tmp_path / "sw"
    d.mkdir()
    return d


@pytest.fixture
def client(sw_dir):
    return TestClient(create_app(shrink_wrapped_dir=sw_dir))


def _pair(**extra):
    return {"from_song_id": A, "to_song_id": B, **extra}


class TestListTransitions:
    def test_empty_without_file_and_does_not_create_it(self, client, sw_dir):
        res = client.get("/transitions")
        assert res.status_code == 200
        assert res.json() == {"transitions": []}
        assert not (sw_dir / "transitions.yml").exists()

    def test_lists_every_record_with_pair_status_and_log(self, client):
        client.put("/transitions/status", json=_pair(status="done"))
        client.post(
            "/transitions/entries",
            json={"from_song_id": B, "to_song_id": A, "text": "reverse idea"},
        )
        records = client.get("/transitions").json()["transitions"]
        assert [(r["from_song_id"], r["to_song_id"], r["status"]) for r in records] == [
            (A, B, "done"),
            (B, A, "planned"),
        ]
        assert records[1]["entries"][0]["text"] == "reverse idea"
        assert records[1]["entries"][0]["created_at"]


class TestSetStatus:
    def test_creates_record_and_returns_it(self, client, sw_dir):
        res = client.put("/transitions/status", json=_pair(status="in_progress"))
        assert res.status_code == 200
        assert res.json() == {
            "from_song_id": A,
            "to_song_id": B,
            "status": "in_progress",
            "entries": [],
        }
        saved = yaml.safe_load((sw_dir / "transitions.yml").read_text())
        assert saved["transitions"][0]["status"] == "in_progress"

    def test_updates_existing_record(self, client):
        client.post("/transitions/entries", json=_pair(text="first"))
        res = client.put("/transitions/status", json=_pair(status="done"))
        body = res.json()
        assert body["status"] == "done"
        assert [e["text"] for e in body["entries"]] == ["first"]
        assert len(client.get("/transitions").json()["transitions"]) == 1

    def test_invalid_status_is_400_and_writes_nothing(self, client, sw_dir):
        res = client.put("/transitions/status", json=_pair(status="abandoned"))
        assert res.status_code == 400
        assert not (sw_dir / "transitions.yml").exists()


class TestAddEntry:
    def test_appends_timestamped_entry_and_returns_record(self, client):
        client.post("/transitions/entries", json=_pair(text="one"))
        res = client.post("/transitions/entries", json=_pair(text="two"))
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "planned"
        assert [e["text"] for e in body["entries"]] == ["one", "two"]
        assert all(e["created_at"] for e in body["entries"])

    @pytest.mark.parametrize("text", ["", "   "])
    def test_empty_text_is_400_and_record_unchanged(self, client, text):
        client.post("/transitions/entries", json=_pair(text="kept"))
        res = client.post("/transitions/entries", json=_pair(text=text))
        assert res.status_code == 400
        record = client.get("/transitions").json()["transitions"][0]
        assert [e["text"] for e in record["entries"]] == ["kept"]


class TestSelfTransition:
    def test_status_rejects_same_song(self, client, sw_dir):
        res = client.put(
            "/transitions/status",
            json={"from_song_id": A, "to_song_id": A, "status": "planned"},
        )
        assert res.status_code == 400
        assert not (sw_dir / "transitions.yml").exists()

    def test_entry_rejects_same_song(self, client, sw_dir):
        res = client.post(
            "/transitions/entries",
            json={"from_song_id": A, "to_song_id": A, "text": "x"},
        )
        assert res.status_code == 400
        assert not (sw_dir / "transitions.yml").exists()
