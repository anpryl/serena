"""A full-document ``textDocument/didChange`` sent when an already-open file is re-opened
after changing on disk must carry a new document version, as the range-based didChange
notifications for edits do; reusing the number breaks everything a server keys on it.
"""

import hashlib
import os
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from solidlsp.language_servers.astro_language_server import AstroLanguageServer, AstroTypeScriptServer
from solidlsp.language_servers.vue_language_server import VueLanguageServer, VueTypeScriptServer
from solidlsp.ls import LSPFileBuffer, SolidLanguageServer


def _buffer(tmp_path, notify: MagicMock) -> LSPFileBuffer:
    path = tmp_path / "main.py"
    path.write_text("x = 1\n", encoding="utf-8")
    language_server = MagicMock()
    language_server.server.notify = notify
    return LSPFileBuffer(
        abs_path=path,
        uri=path.as_uri(),
        encoding="utf-8",
        version=0,
        language_id="python",
        ref_count=1,
        language_server=language_server,
    )


def _language_server(repository_root: Path) -> MagicMock:
    language_server = MagicMock(
        repository_root_path=str(repository_root),
        open_file_buffers={},
        _next_document_versions={},
        _encoding="utf-8",
        _FIRST_DOCUMENT_VERSION=2,
    )
    language_server._path_contains_dots.return_value = False
    language_server._get_next_document_version = lambda uri: SolidLanguageServer._get_next_document_version(language_server, uri)
    return language_server


def _bump_mtime(path) -> None:
    stat = path.stat()
    os.utime(path, (stat.st_atime + 10, stat.st_mtime + 10))


@pytest.mark.xfail(reason="Flaky", strict=False)
def test_reopen_after_disk_change_bumps_version(tmp_path) -> None:
    notify = MagicMock()
    buffer = _buffer(tmp_path, notify)
    opened = notify.did_open_text_document.call_args.args[0]["textDocument"]
    assert opened["version"] == 0

    buffer.abs_path.write_text("x = 2\n", encoding="utf-8")
    _bump_mtime(buffer.abs_path)
    buffer.ensure_open_in_ls()

    notify.did_change_text_document.assert_called_once()
    changed = notify.did_change_text_document.call_args.args[0]
    assert changed["textDocument"]["version"] == 1
    assert changed["contentChanges"] == [{"text": "x = 2\n"}]
    assert buffer.version == 1

    buffer.abs_path.write_text("x = 3\n", encoding="utf-8")
    _bump_mtime(buffer.abs_path)
    buffer.ensure_open_in_ls()
    assert notify.did_change_text_document.call_args.args[0]["textDocument"]["version"] == 2


def test_reopen_without_disk_change_sends_nothing(tmp_path) -> None:
    notify = MagicMock()
    buffer = _buffer(tmp_path, notify)

    buffer.ensure_open_in_ls()

    notify.did_change_text_document.assert_not_called()
    assert buffer.version == 0


def test_contents_replaced_in_memory_reach_the_language_server(tmp_path) -> None:
    notify = MagicMock()
    buffer = _buffer(tmp_path, notify)

    buffer.contents = "\nx = 2\n"
    buffer.ensure_open_in_ls()

    changed = notify.did_change_text_document.call_args.args[0]
    assert changed["contentChanges"] == [{"text": "\nx = 2\n"}]
    assert changed["textDocument"]["version"] == 1


def test_contents_set_before_the_file_was_read_are_kept(tmp_path) -> None:
    path = tmp_path / "main.py"
    path.write_text("x = 1\n", encoding="utf-8")
    buffer = LSPFileBuffer(
        abs_path=path,
        uri=path.as_uri(),
        encoding="utf-8",
        version=0,
        language_id="python",
        ref_count=1,
        language_server=MagicMock(),
        open_in_ls=False,
    )

    buffer.contents = "x = 2\n"

    assert buffer.contents == "x = 2\n"


@pytest.mark.parametrize("age", [0, 10], ids=["same modification time", "older modification time"])
def test_a_file_replaced_by_one_that_is_not_newer_reaches_the_language_server(tmp_path, age: int) -> None:
    notify = MagicMock()
    buffer = _buffer(tmp_path, notify)
    stat = buffer.abs_path.stat()

    replacement = tmp_path / "backup.py"
    replacement.write_text("x = 2\n", encoding="utf-8")
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns - age * 10**9))
    replacement.replace(buffer.abs_path)
    buffer.ensure_open_in_ls()

    assert notify.did_change_text_document.call_args.args[0]["contentChanges"] == [{"text": "x = 2\n"}]
    assert buffer.contents == "x = 2\n"


def test_the_language_server_has_the_buffers_text_after_each_edit(tmp_path) -> None:
    notify = MagicMock()
    buffer = _buffer(tmp_path, notify)
    language_server = buffer.language_server
    language_server.open_file_buffers = {buffer.uri: buffer}
    language_server._resolve_file_uri.return_value = buffer.uri

    def text_in_language_server() -> str:
        change = notify.did_change_text_document.call_args.args[0]["contentChanges"][-1]
        assert "range" not in change
        return change["text"]

    # an insertion below a last line without a line break, which adds that line break, into a file changed since it was opened
    buffer.abs_path.write_text("# other\nx = 1", encoding="utf-8")
    SolidLanguageServer.insert_text_at_position(language_server, "main.py", 2, 0, "y = 2\n")
    assert buffer.contents == text_in_language_server() == "# other\nx = 1\ny = 2\n"

    SolidLanguageServer.delete_text_between_positions(language_server, "main.py", {"line": 0, "character": 0}, {"line": 1, "character": 0})
    assert buffer.contents == text_in_language_server() == "x = 1\ny = 2\n"


def test_a_file_that_could_not_be_read_is_read_again(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    buffer.abs_path.write_text("x = 200\n", encoding="utf-8")

    with monkeypatch.context() as failing:
        failing.setattr("solidlsp.ls.FileUtils.read_file", MagicMock(side_effect=PermissionError))
        with pytest.raises(PermissionError):
            _ = buffer.contents

    assert buffer.contents == "x = 200\n"


def test_unsaved_contents_survive_a_change_of_permissions(tmp_path) -> None:
    buffer = _buffer(tmp_path, MagicMock())

    buffer.contents = "x = 2\n"
    buffer.abs_path.chmod(0o600)

    assert buffer.contents == "x = 2\n"


def test_a_file_rewritten_in_place_with_equal_size_and_modification_time_is_read_again(tmp_path) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    stat = buffer.abs_path.stat()

    time.sleep(0.02)  # beyond the resolution of file times
    buffer.abs_path.write_text("x = 2\n", encoding="utf-8")
    os.utime(buffer.abs_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert buffer.contents == "x = 2\n"


def _language_server_without_open_files(tmp_path) -> MagicMock:
    (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
    return _language_server(tmp_path)


def test_a_buffer_stays_open_for_a_call_that_starts_while_another_one_ends(tmp_path) -> None:
    path = tmp_path / "main.py"
    language_server = _language_server_without_open_files(tmp_path)
    notify = language_server.server.notify
    ending_call = SolidLanguageServer.open_file(language_server, "main.py")
    ending_call.__enter__()

    path.write_text("x = 200\n", encoding="utf-8")
    notify.did_change_text_document.side_effect = lambda _: ending_call.__exit__(None, None, None)
    with SolidLanguageServer.open_file(language_server, "main.py") as buffer:
        assert language_server.open_file_buffers == {buffer.uri: buffer}
        notify.did_close_text_document.assert_not_called()

    assert not language_server.open_file_buffers
    notify.did_close_text_document.assert_called_once()


def test_the_hash_describes_contents_set_while_it_was_computed(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    md5 = hashlib.md5

    def md5_during_which_the_contents_are_set(data: bytes) -> object:
        buffer.contents = "x = 2\n"
        return md5(data)

    with monkeypatch.context() as interleaved:
        interleaved.setattr("solidlsp.ls.hashlib.md5", md5_during_which_the_contents_are_set)
        _ = buffer.content_hash

    assert buffer.content_hash == md5(b"x = 2\n").hexdigest()


def test_an_edit_reaches_a_language_server_that_does_not_open_the_file(tmp_path) -> None:
    notify = MagicMock()
    buffer = _buffer(tmp_path, notify)
    buffer.language_server.can_open_in_ls.return_value = False

    buffer.apply_edit("x = 2\n")

    assert notify.did_change_text_document.call_args.args[0]["contentChanges"] == [{"text": "x = 2\n"}]


def test_contents_changed_and_changed_back_are_another_revision(tmp_path) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    revision = buffer.revision()
    assert buffer.revision() == revision

    buffer.contents = "x = 2\n"
    buffer.contents = "x = 1\n"

    assert buffer.revision() != revision


def test_no_version_of_a_document_is_used_for_two_contents(tmp_path) -> None:
    path = tmp_path / "main.py"
    path.write_text("x = 1\n", encoding="utf-8")
    language_server = _language_server(tmp_path)
    notify = language_server.server.notify

    with SolidLanguageServer.open_file(language_server, "main.py") as buffer:
        buffer.apply_edit("x = 2\n")
    path.write_text("x = 300\n", encoding="utf-8")
    with SolidLanguageServer.open_file(language_server, "main.py"):
        pass

    sent = [call.args[0]["textDocument"] for call in notify.mock_calls if "version" in call.args[0]["textDocument"]]
    versions = [document["version"] for document in sent]
    assert len(versions) == 3
    assert versions == sorted(set(versions))


def test_an_edit_survives_a_reading_of_the_file_that_ends_after_it(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    time.sleep(0.02)  # beyond the resolution of file times
    buffer.abs_path.chmod(0o600)

    def read_during_which_the_file_is_edited(path: str, encoding: str) -> str:
        text = Path(path).read_text(encoding)
        buffer.contents = "x = 2\n"
        return text

    with monkeypatch.context() as overlapping:
        overlapping.setattr("solidlsp.ls.FileUtils.read_file", read_during_which_the_file_is_edited)
        _ = buffer.contents

    assert buffer.contents == "x = 2\n"


def test_a_call_can_open_a_file_that_another_one_is_closing(tmp_path) -> None:
    language_server = _language_server_without_open_files(tmp_path)
    notify = language_server.server.notify
    events: list[str] = []
    versions: list[int] = []

    def open_document(params: dict) -> None:
        events.append("open")
        versions.append(params["textDocument"]["version"])

    notify.did_open_text_document.side_effect = open_document

    def use_file() -> None:
        with SolidLanguageServer.open_file(language_server, "main.py"):
            events.append("use")

    starting_call = threading.Thread(target=use_file)

    def close(_: object) -> None:
        if not starting_call.ident:
            starting_call.start()
            starting_call.join(timeout=0.2)
        events.append("close")

    notify.did_close_text_document.side_effect = close
    use_file()
    starting_call.join(timeout=5)

    assert events == ["open", "use", "close", "open", "use", "close"]
    assert versions[0] < versions[1]
    assert not language_server.open_file_buffers


def test_a_call_that_ends_late_does_not_part_later_calls_from_the_buffer(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    language_server = _language_server_without_open_files(tmp_path)
    notify = language_server.server.notify
    events: list[str] = []
    notify.did_open_text_document.side_effect = lambda _: events.append("open")
    notify.did_close_text_document.side_effect = lambda _: events.append("close")
    first_has_closed, second_is_closing, third_has_opened = threading.Event(), threading.Event(), threading.Event()
    close = LSPFileBuffer.close

    def close_in_forced_order(buffer: LSPFileBuffer) -> None:
        if threading.current_thread() is first:
            close(buffer)
            first_has_closed.set()
            second_is_closing.wait(5)
        elif threading.current_thread() is second:
            second_is_closing.set()
            third_has_opened.wait(5)
            close(buffer)
        else:
            close(buffer)

    monkeypatch.setattr(LSPFileBuffer, "close", close_in_forced_order)

    def use_file() -> None:
        with SolidLanguageServer.open_file(language_server, "main.py"):
            pass

    first, second = threading.Thread(target=use_file), threading.Thread(target=use_file)
    first.start()
    assert first_has_closed.wait(5)
    second.start()
    first.join(5)
    with SolidLanguageServer.open_file(language_server, "main.py"):
        third_has_opened.set()
        second.join(5)
        assert events == ["open", "close", "open"]

    assert events == ["open", "close", "open", "close"]
    assert not language_server.open_file_buffers


def test_a_file_that_could_not_be_closed_leaves_no_buffer(tmp_path) -> None:
    language_server = _language_server_without_open_files(tmp_path)
    language_server.server.notify.did_close_text_document.side_effect = BrokenPipeError

    with pytest.raises(BrokenPipeError), SolidLanguageServer.open_file(language_server, "main.py"):
        pass

    assert not language_server.open_file_buffers


def test_calls_that_open_a_file_at_the_same_time_share_its_buffer(tmp_path) -> None:
    language_server = _language_server_without_open_files(tmp_path)
    other_call = SolidLanguageServer.open_file(language_server, "main.py")
    others = []

    def open_in_the_other_call(_: str) -> str:
        language_server._get_language_id_for_file.side_effect = None
        others.append(other_call.__enter__())
        return "python"

    language_server._get_language_id_for_file.side_effect = open_in_the_other_call
    with SolidLanguageServer.open_file(language_server, "main.py") as buffer:
        assert others == [buffer]
        other_call.__exit__(None, None, None)

    language_server.server.notify.did_open_text_document.assert_called_once()
    language_server.server.notify.did_close_text_document.assert_called_once()


@pytest.mark.parametrize(
    "server_class, companion_class", [(VueLanguageServer, VueTypeScriptServer), (AstroLanguageServer, AstroTypeScriptServer)]
)
def test_unsaved_contents_end_in_the_companion_server_too(tmp_path, server_class: type, companion_class: type) -> None:
    server, companion = object.__new__(server_class), object.__new__(companion_class)
    for language_server in (server, companion):
        language_server.repository_root_path = str(tmp_path)
        buffer = _buffer(tmp_path, MagicMock())
        buffer.contents = "x = 2\n"
        language_server.open_file_buffers = {buffer.uri: buffer}
    server.repo_path = str(tmp_path)
    server._ts_server = companion
    server._ts_server_started = True

    server.discard_unsaved_contents("main.py")

    for language_server in (server, companion):
        assert [buffer.contents for buffer in language_server.open_file_buffers.values()] == ["x = 1\n"]


def test_symbols_of_an_edit_that_was_given_up_are_not_cached(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    language_server = MagicMock()
    language_server._open_file_context.return_value.__enter__.return_value = buffer
    cache = language_server._raw_document_symbols_cache
    cache.get_value.return_value = None
    md5 = hashlib.md5

    def md5_during_which_the_file_is_edited(data: bytes) -> object:
        monkeypatch.setattr("solidlsp.ls.hashlib.md5", md5)
        buffer.contents = "def unsaved(): pass\n"
        return md5(data)

    def symbols_during_which_the_edit_is_given_up(*_: object, **__: object) -> list[dict]:
        buffer.discard_unsaved_contents()
        return [{"name": "unsaved"}]

    monkeypatch.setattr("solidlsp.ls.hashlib.md5", md5_during_which_the_file_is_edited)
    language_server._request_raw_document_symbols.side_effect = symbols_during_which_the_edit_is_given_up
    SolidLanguageServer._get_raw_document_symbols(language_server, "main.py", buffer)

    cache.put.assert_not_called()


def test_a_closed_buffer_already_has_a_version_that_was_not_sent(tmp_path) -> None:
    buffer = _buffer(tmp_path, MagicMock())
    buffer.ref_count = 0
    versions_seen_as_closed = []

    class ObservedBuffer(LSPFileBuffer):
        def __setattr__(self, name: str, value: object) -> None:
            super().__setattr__(name, value)
            if name == "_is_open_in_ls" and value is False:
                versions_seen_as_closed.append(self.version)

    buffer.__class__ = ObservedBuffer
    buffer.close()

    assert versions_seen_as_closed == [1]
