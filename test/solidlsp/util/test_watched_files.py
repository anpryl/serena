"""
A language server is told of each change to the files that it asked to watch by their paths.
"""

import os
from pathlib import Path

import pytest

from solidlsp.lsp_protocol_handler.lsp_types import FileChangeType
from solidlsp.util.watched_files import WatchedFiles


def _register(watched_files: WatchedFiles, *patterns: object, method: str = "workspace/didChangeWatchedFiles") -> None:
    registration = {"id": "1", "method": method, "registerOptions": {"watchers": [{"globPattern": pattern} for pattern in patterns]}}
    watched_files.register({"registrations": [registration]}, is_relevant=lambda path: not path.endswith(".hs"))


def test_each_change_is_reported_once(tmp_path: Path) -> None:
    path = tmp_path / "p.cabal"
    path.write_text("a")
    watched_files = WatchedFiles()
    _register(watched_files, str(path))
    watched_files.detect_events()
    assert watched_files.detect_events() == []

    path.write_text("ab")
    assert watched_files.detect_events() == [{"uri": path.as_uri(), "type": FileChangeType.Changed}]
    path.unlink()
    assert watched_files.detect_events() == [{"uri": path.as_uri(), "type": FileChangeType.Deleted}]
    path.write_text("a")
    assert watched_files.detect_events() == [{"uri": path.as_uri(), "type": FileChangeType.Created}]
    assert watched_files.detect_events() == []


def test_a_replacement_that_keeps_time_and_size_is_reported(tmp_path: Path) -> None:
    path, other = tmp_path / "p.cabal", tmp_path / "other"
    path.write_text("a")
    other.write_text("b")
    os.utime(path, (1, 1))
    os.utime(other, (1, 1))
    watched_files = WatchedFiles()
    _register(watched_files, str(path))
    watched_files.detect_events()

    other.replace(path)
    assert len(watched_files.detect_events()) == 1


def test_a_change_between_the_servers_reading_and_its_request_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "p.cabal"
    path.write_text("changed after the server read it")
    watched_files = WatchedFiles()
    _register(watched_files, str(path))
    assert watched_files.detect_events() == [{"uri": path.as_uri(), "type": FileChangeType.Changed}]


def test_a_change_is_not_lost_if_the_server_asks_again(tmp_path: Path) -> None:
    path = tmp_path / "p.cabal"
    path.write_text("a")
    watched_files = WatchedFiles()
    _register(watched_files, str(path))
    watched_files.detect_events()

    path.write_text("ab")
    _register(watched_files, str(path))
    assert len(watched_files.detect_events()) == 1


@pytest.mark.parametrize("pattern", ["**/*.cabal", "p.cabal", {"baseUri": "file:///x", "pattern": "p.cabal"}, None])
def test_other_patterns_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pattern: object) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "p.cabal").write_text("a")
    watched_files = WatchedFiles()
    _register(watched_files, pattern, str(tmp_path / "*.cabal"), str(tmp_path / "A.hs"))
    _register(watched_files, str(tmp_path / "p.cabal"), method="workspace/didChangeConfiguration")
    watched_files.register({"registrations": [{"id": "1", "method": "workspace/didChangeWatchedFiles"}]}, is_relevant=lambda _: True)
    assert watched_files.detect_events() == []
