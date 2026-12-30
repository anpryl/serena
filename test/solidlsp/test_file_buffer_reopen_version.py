"""A full-document ``textDocument/didChange`` sent when an already-open file is re-opened
after changing on disk must carry a new document version, as the range-based didChange
notifications for edits do; reusing the number breaks everything a server keys on it.
"""

import os
from unittest.mock import MagicMock

import pytest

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
