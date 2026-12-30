"""
Language servers count columns in UTF-16 code units, in which most emoji are two units but one character of a Python string.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from serena.code_editor import CodeEditor
from solidlsp.ls import LSPFileBuffer, SolidLanguageServer, SymbolBody
from solidlsp.ls_types import Position, Range, SymbolKind
from solidlsp.ls_utils import TextUtils

LINE = 'a = "😀"; b = 1'
B_START, B_END = Position(line=0, character=10), Position(line=0, character=15)
"""the range of `b = 1` as a language server reports it"""


@pytest.fixture
def language_server(tmp_path: Path) -> MagicMock:
    path = tmp_path / "main.py"
    path.write_text(LINE + "\nc = 2\n", encoding="utf-8")
    language_server = MagicMock()
    buffer = LSPFileBuffer(path, path.as_uri(), "utf-8", 0, "python", 1, language_server)
    language_server.open_file_buffers = {buffer.uri: buffer}
    language_server._resolve_file_uri.return_value = buffer.uri
    return language_server


def _contents(language_server: MagicMock) -> str:
    (buffer,) = language_server.open_file_buffers.values()
    return buffer.contents


def test_an_edit_replaces_the_text_at_the_columns_of_the_language_server(language_server: MagicMock) -> None:
    deleted = SolidLanguageServer.delete_text_between_positions(language_server, "main.py", B_START, B_END)
    position = SolidLanguageServer.insert_text_at_position(language_server, "main.py", 0, B_START["character"], "b = '😀'")

    assert deleted == "b = 1"
    assert _contents(language_server) == "a = \"😀\"; b = '😀'\nc = 2\n"
    assert position == Position(line=0, character=18)


def test_an_edit_up_to_the_end_of_a_line_keeps_its_line_break(language_server: MagicMock) -> None:
    SolidLanguageServer.delete_text_between_positions(language_server, "main.py", Position(line=0, character=0), B_END)

    assert _contents(language_server) == "\nc = 2\n"


def test_a_symbol_body_is_the_text_at_the_columns_of_the_language_server() -> None:
    symbol = {"name": "b", "kind": SymbolKind.Variable, "location": {"range": Range(start=B_START, end=B_END)}}

    assert SymbolBody([LINE + "  # 😀", "c = 2"], symbol).get_text() == "b = 1"


def test_text_edits_of_a_language_server_apply_to_a_file_that_none_serves() -> None:
    edited_file = CodeEditor.PlainEditedFile.__new__(CodeEditor.PlainEditedFile)
    edited_file.set_contents("😀 Foo and Foo\n😀 Foo\n")

    def rename(line: int, column: int) -> dict:
        return {"range": {"start": {"line": line, "character": column}, "end": {"line": line, "character": column + 3}}, "newText": "Quux"}

    edited_file.apply_text_edits([rename(0, 3), rename(0, 11), rename(1, 3)])

    assert edited_file.get_contents() == "😀 Quux and Quux\n😀 Quux\n"


@pytest.mark.parametrize(
    ("line", "utf16_offset", "codepoint_offset"),
    [("абв", 2, 2), ("😀b", 0, 0), ("😀b", 2, 1), ("😀b", 3, 2), ("a😀", 3, 2), ("a😀", 5, 4), ("ab", 5, 5)],
)
def test_columns_are_converted_in_both_directions(line: str, utf16_offset: int, codepoint_offset: int) -> None:
    assert TextUtils.utf16_offset_to_codepoint_offset(line, utf16_offset) == codepoint_offset
    assert TextUtils.codepoint_offset_to_utf16_offset(line, codepoint_offset) == utf16_offset
