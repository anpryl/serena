# SPDX-License-Identifier: GPL-3.0-or-later
import logging
import os
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from serena.outcome_reports import UsesLeft
from serena.symbol import NAME_PATH_SEP, LanguageServerSymbol
from solidlsp import ls_types
from solidlsp.ls import SolidLanguageServer
from solidlsp.ls_utils import TextUtils

if TYPE_CHECKING:
    from serena.project import Project

log = logging.getLogger(__name__)


class UsesLeftByRename:
    """
    Determines which uses of a symbol a rename leaves as they are, from the edits that the language server answered with, before these
    are applied.
    """

    _JS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs")

    def __init__(
        self,
        project: "Project",
        symbol: LanguageServerSymbol,
        relative_path: str,
        text_edits: Mapping[str, Sequence[ls_types.TextEdit]],
        renamed_files: Mapping[str, str],
    ) -> None:
        """
        :param relative_path: the file that declares the symbol
        :param text_edits: the rename's text edits by the relative path of their file
        :param renamed_files: maps the relative path of each file that the rename moves to its new one
        """
        self._project = project
        self._symbol = symbol
        self._relative_path = relative_path
        self._text_edits = text_edits
        self._renamed_files = renamed_files
        self._whole_name_pattern = re.compile(rf"(?<![\w$]){re.escape(symbol.name)}(?![\w$])")
        self._lines: dict[str, list[str]] = {}

    def find(self, language_server: SolidLanguageServer) -> UsesLeft:
        """
        :return: the references to the symbol outside its declaration that the rename does not change, except for those under another
            name, as behind an import alias. They can be right as they are, as the rename can keep the old name for some files. If the
            rename changes the declaration's file only and the language server may not know the uses in the project's other files, the
            files of the same kind that hold the symbol's name.
        """
        line, column = self._symbol.location.line, self._symbol.location.column
        assert line is not None and column is not None
        declaration: ls_types.Position = {"line": line, "character": column}
        references = {
            (location["relativePath"], location["range"]["start"]["line"], location["range"]["start"]["character"]): location["range"]
            for location in language_server.request_references(self._relative_path, line, column) or []
            if location["relativePath"] is not None
        }
        references.pop((self._relative_path, line, column), None)

        # collect the references that stay as they are under the symbol's name
        names = self._get_names(declaration)
        references_left = tuple(
            UsesLeft.Reference(self._renamed_files.get(path, path), line + self._get_line_shift(path, line))
            for (path, line, _), text_range in sorted(references.items())
            if not self._get_edits_touching(path, text_range) and self._read_range(path, text_range) in names
        )
        changes_other_files = bool(self._renamed_files) or set(self._text_edits) != {self._relative_path}
        if references_left or changes_other_files or self._knows_uses([path for path, *_ in references]):
            return UsesLeft(references=references_left)

        # search for the name, as the language server may not know the other files
        suffix = os.path.splitext(self._relative_path)[1]
        suffixes = self._JS_SUFFIXES if suffix in self._JS_SUFFIXES else (suffix,)
        other_files = (source_file.rel_path for source_file in self._project.gather_source_files())
        files_with_name = tuple(
            path
            for path in other_files
            if path != self._relative_path
            and path.endswith(suffixes)
            and self._whole_name_pattern.search(self._project.read_file(path)) is not None
        )
        return UsesLeft(files_with_name=files_with_name)

    def _get_names(self, declaration: ls_types.Position) -> set[str]:
        """
        :return: the spellings under which a reference counts as one by the symbol's name: that name, and the text that the rename
            replaces at the declaration, e.g. with the quotes of a key. The symbol's own range is of no use here, as some language
            servers' ranges hold the whole declaration.
        """
        edits = self._get_edits_touching(self._relative_path, {"start": declaration, "end": declaration})
        replaced_texts = {self._read_range(self._relative_path, edit["range"]) for edit in edits}
        return {self._symbol.name, *(text for text in replaced_texts if text)}

    def _knows_uses(self, reference_paths: Sequence[str]) -> bool:
        """
        :return: whether the references prove that the language server knows the uses in the project's other files
        """
        # the server for JavaScript often knows the file alone (without a jsconfig.json, or with a tsconfig.json that leaves
        # JavaScript out), so that references within the file prove nothing, except for a name inside another symbol, as such
        # names often belong to several symbols
        if self._relative_path.endswith(self._JS_SUFFIXES) and NAME_PATH_SEP not in self._symbol.get_name_path():
            return any(path != self._relative_path for path in reference_paths)
        return len(reference_paths) > 0

    def _get_edits_touching(self, relative_path: str, text_range: ls_types.Range) -> list[ls_types.TextEdit]:
        """
        :return: the edits that replace a part of the range, or insert text in it or at its ends
        """
        range_start, range_end = self._get_bounds(text_range)

        def touches(edit: ls_types.TextEdit) -> bool:
            start, end = self._get_bounds(edit["range"])
            if start == end or range_start == range_end:
                return start <= range_end and range_start <= end
            return start < range_end and range_start < end

        return [edit for edit in self._get_edits(relative_path) if touches(edit)]

    def _get_edits(self, relative_path: str) -> list[ls_types.TextEdit]:
        """
        :return: the text edits of the file, which the rename can name by its new path if it moves the file
        """
        paths = {relative_path, self._renamed_files.get(relative_path, relative_path)}
        return [edit for path in paths for edit in self._text_edits.get(path, ())]

    def _get_line_shift(self, relative_path: str, line: int) -> int:
        """
        :return: by how many lines the rename moves the text of an unedited line
        """
        return sum(
            edit["newText"].count("\n") - (edit["range"]["end"]["line"] - edit["range"]["start"]["line"])
            for edit in self._get_edits(relative_path)
            if edit["range"]["end"]["line"] <= line
        )

    @staticmethod
    def _get_bounds(text_range: ls_types.Range) -> tuple[tuple[int, int], tuple[int, int]]:
        start, end = text_range["start"], text_range["end"]
        return (start["line"], start["character"]), (end["line"], end["character"])

    def _read_range(self, relative_path: str, text_range: ls_types.Range) -> str | None:
        """
        :param text_range: a range with columns as the language server counts them
        :return: the text in the range before the rename; None if it spans several lines or cannot be read
        """
        start, end = text_range["start"], text_range["end"]
        if start["line"] != end["line"]:
            return None
        if relative_path not in self._lines:
            try:
                self._lines[relative_path] = TextUtils.split_lines(self._project.read_file(relative_path))
            except (OSError, ValueError) as e:
                log.warning("Could not read %s to compare the uses in it", relative_path, exc_info=e)
                self._lines[relative_path] = []
        lines = self._lines[relative_path]
        if start["line"] >= len(lines):
            return None
        line_text = lines[start["line"]]
        start_column = TextUtils.utf16_offset_to_codepoint_offset(line_text, start["character"])
        end_column = TextUtils.utf16_offset_to_codepoint_offset(line_text, end["character"])
        return line_text[start_column:end_column]
