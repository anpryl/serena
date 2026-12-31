"""
A language server is told of each change to the files that it asked to watch by their paths.
"""

import os
import threading
import time
from pathlib import Path

import pytest

from solidlsp.lsp_protocol_handler.lsp_types import FileChangeType, FileEvent
from solidlsp.util.watched_files import WatchedFiles


def _register(
    watched_files: WatchedFiles, *patterns: object, method: str = "workspace/didChangeWatchedFiles", start_offset_ns: int = 10**9
) -> None:
    """
    :param start_offset_ns: when the server was started, relative to now; by default such that the files count as older
    """
    registration = {"id": "1", "method": method, "registerOptions": {"watchers": [{"globPattern": pattern} for pattern in patterns]}}
    watched_files.register(
        {"registrations": [registration]},
        is_relevant=lambda path: not path.endswith(".hs"),
        server_start_time_ns=time.time_ns() + start_offset_ns,
    )


def _get_reported(watched_files: WatchedFiles) -> list[FileEvent]:
    reported: list[FileEvent] = []
    watched_files.report_changes(reported.extend)
    return reported


def _changed(path: Path) -> list[FileEvent]:
    return [{"uri": path.as_uri(), "type": FileChangeType.Changed}]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / "with [brackets]" / "p.cabal"
    path.parent.mkdir()
    path.write_text("a")
    return path


@pytest.fixture
def watched_files(path: Path) -> WatchedFiles:
    """
    Watches the path, whose present state the server knows.
    """
    watched_files = WatchedFiles()
    _register(watched_files, str(path))
    return watched_files


def test_each_change_is_reported_once(watched_files: WatchedFiles, path: Path) -> None:
    assert _get_reported(watched_files) == []
    path.write_text("ab")
    assert _get_reported(watched_files) == _changed(path)
    assert _get_reported(watched_files) == []


def test_a_missing_file_is_reported_once_it_exists_again(watched_files: WatchedFiles, path: Path) -> None:
    path.unlink()
    assert _get_reported(watched_files) == []
    path.write_text("a")
    assert _get_reported(watched_files) == _changed(path)


def test_contents_with_the_same_time_and_size_are_reported(watched_files: WatchedFiles, path: Path) -> None:
    status = path.stat()
    path.write_text("b")
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
    assert _get_reported(watched_files) == _changed(path)


def test_a_change_between_the_servers_reading_and_its_request_is_reported(path: Path) -> None:
    watched_files = WatchedFiles()
    _register(watched_files, str(path), start_offset_ns=-(10**9))
    assert _get_reported(watched_files) == _changed(path)
    assert _get_reported(watched_files) == []


def test_a_change_is_not_lost_if_the_server_asks_again(watched_files: WatchedFiles, path: Path) -> None:
    path.write_text("ab")
    _register(watched_files, str(path))
    assert _get_reported(watched_files) == _changed(path)


def test_a_change_that_could_not_be_sent_is_reported_again(watched_files: WatchedFiles, path: Path) -> None:
    def fail(events: list[FileEvent]) -> None:
        raise OSError("not sent")

    path.write_text("ab")
    with pytest.raises(OSError):
        watched_files.report_changes(fail)
    assert _get_reported(watched_files) == _changed(path)


def test_a_concurrent_call_returns_after_the_report_was_sent(watched_files: WatchedFiles, path: Path) -> None:
    path.write_text("ab")
    is_sending, may_finish = threading.Event(), threading.Event()
    order = []

    def send(events: list[FileEvent]) -> None:
        is_sending.set()
        may_finish.wait(10)
        order.append("sent")

    def call_concurrently() -> None:
        watched_files.report_changes(lambda events: order.append("sent twice"))
        order.append("returned")

    first = threading.Thread(target=watched_files.report_changes, args=(send,))
    first.start()
    assert is_sending.wait(10)
    second = threading.Thread(target=call_concurrently)
    second.start()
    second.join(0.2)

    # the server can ask to watch further files meanwhile
    _register(watched_files, str(path.parent / "q.cabal"))

    may_finish.set()
    first.join(10)
    second.join(10)
    assert order == ["sent", "returned"]


@pytest.mark.parametrize("pattern", ["**/*.cabal", "p.cabal", {"baseUri": "file:///x", "pattern": "p.cabal"}, None])
def test_other_patterns_are_ignored(path: Path, monkeypatch: pytest.MonkeyPatch, pattern: object) -> None:
    monkeypatch.chdir(path.parent)
    (path.parent / "A.hs").write_text("a")
    watched_files = WatchedFiles()
    _register(watched_files, pattern, str(path.parent / "*.cabal"), str(path.parent / "A.hs"), start_offset_ns=-(10**9))
    _register(watched_files, str(path), method="workspace/didChangeConfiguration", start_offset_ns=-(10**9))
    watched_files.register(
        {"registrations": [{"id": "1", "method": "workspace/didChangeWatchedFiles"}]}, is_relevant=lambda _: True, server_start_time_ns=0
    )
    assert _get_reported(watched_files) == []
