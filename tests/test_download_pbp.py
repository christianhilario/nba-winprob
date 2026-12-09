# AI attribution: these spec tests were written with AI assistance (Claude).
"""download_pbp caching: complete files only, empty responses not cached. No network."""
import json

import pytest

download = pytest.importorskip("nbawp.data.download")


class FakePBP:
    """Stands in for playbyplayv3.PlayByPlayV3; payload chosen per game_id."""
    payloads = {}

    def __init__(self, game_id, **kwargs):
        self.game_id = game_id

    def get_dict(self):
        return self.payloads[self.game_id]


@pytest.fixture
def fake_api(monkeypatch):
    monkeypatch.setattr(download.playbyplayv3, "PlayByPlayV3", FakePBP)
    FakePBP.payloads = {}
    return FakePBP


def _ok(gid):
    return {"meta": {}, "game": {"gameId": gid, "actions": [{"actionNumber": 1}]}}


def test_saves_complete_json_and_no_tmp_left(tmp_path, fake_api):
    fake_api.payloads["0022400001"] = _ok("0022400001")
    download.download_pbp(["0022400001"], "2024-25", tmp_path, sleep_sec=0)
    out = tmp_path / "2024-25" / "0022400001.json"
    assert json.loads(out.read_text())["game"]["actions"]
    assert not list((tmp_path / "2024-25").glob("*.tmp"))


def test_empty_response_is_not_cached(tmp_path, fake_api):
    fake_api.payloads["0022400002"] = {"meta": {}, "game": {"gameId": "0022400002", "actions": []}}
    download.download_pbp(["0022400002"], "2024-25", tmp_path, sleep_sec=0)
    assert not (tmp_path / "2024-25" / "0022400002.json").exists()


def test_crash_mid_write_leaves_no_json(tmp_path, fake_api, monkeypatch):
    fake_api.payloads["0022400003"] = _ok("0022400003")

    def boom(*args, **kwargs):
        raise KeyboardInterrupt  # simulate Ctrl+C during the write

    monkeypatch.setattr(download.json, "dump", boom)
    with pytest.raises(KeyboardInterrupt):
        download.download_pbp(["0022400003"], "2024-25", tmp_path, sleep_sec=0)
    assert not (tmp_path / "2024-25" / "0022400003.json").exists()


class FlakyPBP:
    """Fails with a dropped connection `fails` times, then succeeds."""
    fails = 0
    calls = 0

    def __init__(self, game_id, **kwargs):
        FlakyPBP.calls += 1
        if FlakyPBP.calls <= FlakyPBP.fails:
            raise download.requests.exceptions.ConnectionError("Remote end closed connection")
        self.game_id = game_id

    def get_dict(self):
        return _ok(self.game_id)


@pytest.fixture
def flaky_api(monkeypatch):
    monkeypatch.setattr(download.playbyplayv3, "PlayByPlayV3", FlakyPBP)
    monkeypatch.setattr(download.time, "sleep", lambda s: None)  # don't actually wait
    FlakyPBP.calls = 0
    return FlakyPBP


def test_retries_then_succeeds(tmp_path, flaky_api):
    flaky_api.fails = 2
    download.download_pbp(["0022400005"], "2024-25", tmp_path, sleep_sec=0)
    assert (tmp_path / "2024-25" / "0022400005.json").exists()
    assert flaky_api.calls == 3


def test_gives_up_after_all_retries(tmp_path, flaky_api):
    flaky_api.fails = 99
    with pytest.raises(download.requests.exceptions.ConnectionError):
        download.download_pbp(["0022400006"], "2024-25", tmp_path, sleep_sec=0)
    assert flaky_api.calls == 1 + len(download.RETRY_WAITS)
    assert not (tmp_path / "2024-25" / "0022400006.json").exists()


def test_cached_game_is_not_refetched(tmp_path, fake_api):
    season_dir = tmp_path / "2024-25"
    season_dir.mkdir()
    (season_dir / "0022400004.json").write_text("{}")
    # no payload registered -> FakePBP.get_dict would KeyError if called
    download.download_pbp(["0022400004"], "2024-25", tmp_path, sleep_sec=0)
