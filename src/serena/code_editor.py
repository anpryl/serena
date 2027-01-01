# SPDX-License-Identifier: GPL-3.0-or-later

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Reversible
from contextlib import contextmanager
from types import TracebackType
from typing import Any, Generic, Self, TypeVar, cast

from serena.jetbrains.jetbrains_plugin_client import JetBrainsPluginClient, ServerNotFoundError
from serena.outcome_reports import RenameOutcome, UsesLeft
from serena.symbol import NAME_PATH_SEP, JetBrainsSymbol, LanguageServerSymbol, LanguageServerSymbolRetriever, PositionInFile, Symbol
from solidlsp import SolidLanguageServer, ls_types
from solidlsp.ls import LSPFileBuffer
from solidlsp.ls_utils import PathUtils, TextStepper, TextUtils
from solidlsp.lsp_protocol_handler.lsp_types import FileChangeType

from .ls_manager import LanguageServerFileChangeEvent
from .project import Project
from .util.file_proxy import FileProxy
from .util.file_system import write_file_atomic

log = logging.getLogger(__name__)
TSymbol = TypeVar("TSymbol", bound=Symbol)


class CodeEditor(Generic[TSymbol], ABC):
    def __init__(self, project: Project) -> None:
        self.project = project
        self.project_root = project.project_root
        self.encoding = project.project_config.encoding
        self.newline = project.line_ending.newline_str

    def create_file(self, relative_path: str, contents: str) -> None:
        """
        Creates a new file with the given contents.

        :param relative_path: the relative path of the file to create
        :param contents: the contents of the file to create
        """
        abs_path = os.path.join(self.project_root, relative_path)
        if not os.path.exists(abs_path):
            # create parent directory if it doesn't exist
            parent_dir = os.path.dirname(abs_path)
            os.makedirs(parent_dir, exist_ok=True)
            # write the file atomically to avoid partial writes
            write_file_atomic(abs_path, contents, encoding=self.encoding, newline=self.newline)
            self._on_file_created(relative_path)
        else:
            # file exists, so treat it as an edit
            with self.edited_file_context(relative_path) as edited_file:
                edited_file.set_contents(contents)

    @abstractmethod
    def _on_file_created(self, relative_path: str) -> None:
        """
        Notifies the language backend that a new file has been created if necessary.

        :param relative_path: the relative path of the file that was created
        """

    class EditedFile(ABC):
        """
        Represents an existing file being edited
        """

        def __init__(self, relative_path: str) -> None:
            self.relative_path = relative_path

        @abstractmethod
        def get_contents(self) -> str:
            """
            :return: the contents of the file.
            """

        @abstractmethod
        def set_contents(self, contents: str) -> None:
            """
            Fully resets the contents of the file.

            :param contents: the new contents
            """

        @abstractmethod
        def delete_text_between_positions(self, start_pos: PositionInFile, end_pos: PositionInFile) -> None:
            pass

        @abstractmethod
        def insert_text_at_position(self, pos: PositionInFile, text: str) -> None:
            pass

        def apply_text_edits(self, text_edits: list[ls_types.TextEdit]) -> None:
            """
            Applies text edits whose ranges refer to the contents before any of them is applied.

            :param text_edits: the text edits to apply
            """
            # the last edit first, such that the ranges of the others stay valid; of edits with the same start, too
            for edit in sorted(text_edits, key=lambda e: (e["range"]["start"]["line"], e["range"]["start"]["character"]))[::-1]:
                start_pos, end_pos = (
                    PositionInFile(
                        position["line"],
                        TextUtils.utf16_offset_to_codepoint_offset(
                            TextUtils.get_line(self.get_contents(), position["line"]), position["character"]
                        ),
                    )
                    for position in (edit["range"]["start"], edit["range"]["end"])
                )
                self.delete_text_between_positions(start_pos, end_pos)
                self.insert_text_at_position(start_pos, edit["newText"])

        def discard_unsaved_contents(self) -> None:
            """
            Gives up the contents of the edit that are kept beyond this instance; to be called when the edit ends.
            """

    class PlainEditedFile(EditedFile):
        """
        A file edited in memory and written to disk without any language server.
        """

        def __init__(self, relative_path: str, project: Project):
            super().__init__(relative_path)
            path = os.path.join(project.project_root, relative_path)
            log.info("Editing file: %s", path)
            self._content = FileProxy.from_project_relative_path(project, relative_path).get_contents()

        def get_contents(self) -> str:
            return self._content

        def set_contents(self, contents: str) -> None:
            self._content = contents

        def delete_text_between_positions(self, start_pos: PositionInFile, end_pos: PositionInFile) -> None:
            self._content, _ = TextUtils.delete_text_between_positions(
                self._content, start_pos.line, start_pos.col, end_pos.line, end_pos.col
            )

        def insert_text_at_position(self, pos: PositionInFile, text: str) -> None:
            self._content, _, _ = TextUtils.insert_text_at_position(self._content, pos.line, pos.col, text)

    @contextmanager
    def _open_file_context(self, relative_path: str) -> Iterator["CodeEditor.EditedFile"]:
        """
        Context manager for opening an exiting file
        """
        raise NotImplementedError("This method must be overridden for each subclass")

    def read_file(self, relative_path: str, lines: tuple[int, int] | None = None) -> str:
        """
        Reads the content of a file.

        :param relative_path: the relative path of the file to read
        :param lines: tuple of (first_line, last_line) to read only a specific line range (0-based, inclusive)
        :return: the content of the file
        """
        with self._open_file_context(relative_path) as file:
            contents = file.get_contents()
            if lines is None:
                return contents
            else:
                first_line, last_line = lines
                return TextUtils.get_text_in_lines_range(contents, first_line, last_line)

    @contextmanager
    def edited_file_context(self, relative_path: str) -> Iterator["CodeEditor.EditedFile"]:
        """
        Context manager for editing an existing file.

        :param relative_path: the relative path of the file to edit
        :yield: an EditedFile instance representing the file being edited. Apply edits to this instance,
            and they will be saved when the context is exited.
        """
        if FileProxy.is_external_path(relative_path, self.project):
            raise ValueError(f"Cannot edit external file: {relative_path}")
        with self._open_file_context(relative_path) as edited_file:
            try:
                yield edited_file
                # save the file
                self._save_edited_file(edited_file)
            finally:
                edited_file.discard_unsaved_contents()

    def _save_edited_file(self, edited_file: "CodeEditor.EditedFile") -> None:
        abs_path = os.path.join(self.project_root, edited_file.relative_path)
        new_contents = edited_file.get_contents()
        write_file_atomic(abs_path, new_contents, encoding=self.encoding, newline=self.newline)

    @abstractmethod
    def _find_unique_symbol(self, name_path: str, relative_file_path: str) -> TSymbol:
        """
        Finds the unique symbol with the given name in the given file.
        If no such symbol exists, raises a ValueError.

        :param name_path: the name path
        :param relative_file_path: the relative path of the file in which to search for the symbol.
        :return: the unique symbol
        """

    def replace_body(self, name_path: str, relative_file_path: str, body: str) -> None:
        """
        Replaces the body of the symbol with the given name_path in the given file.

        :param name_path: the name path of the symbol to replace.
        :param relative_file_path: the relative path of the file in which the symbol is defined.
        :param body: the new body
        """
        symbol = self._find_unique_symbol(name_path, relative_file_path)
        start_pos = symbol.get_body_start_position_or_raise()
        end_pos = symbol.get_body_end_position_or_raise()

        with self.edited_file_context(relative_file_path) as edited_file:
            # make sure the replacement adds no additional newlines (before or after) - all newlines
            # and whitespace before/after should remain the same, so we strip it entirely
            body = body.strip()

            edited_file.delete_text_between_positions(start_pos, end_pos)
            edited_file.insert_text_at_position(start_pos, body)

    @staticmethod
    def _count_leading_newlines(text: Iterable) -> int:
        cnt = 0
        for c in text:
            if c == "\n":
                cnt += 1
            elif c == "\r":
                continue
            else:
                break
        return cnt

    @classmethod
    def _count_trailing_newlines(cls, text: Reversible) -> int:
        return cls._count_leading_newlines(reversed(text))

    def insert_after_symbol(self, name_path: str, relative_file_path: str, body: str) -> None:
        """
        Inserts content after the symbol with the given name in the given file.
        """
        symbol = self._find_unique_symbol(name_path, relative_file_path)
        # Note: for body to be available, the symbol dto that the symbol instance is built from
        # must have been retrieved either with body or at least with location.
        # since _find_unique_symbol passes include_location=True, it works here
        if symbol.body == symbol.name:
            raise ValueError(
                f"Cannot insert after this symbol (not a function, class or method): {symbol}. Consider using insert_before_symbol instead."
            )

        # make sure body always ends with at least one newline
        if not body.endswith("\n"):
            body += "\n"

        pos = symbol.get_body_end_position_or_raise()

        # start at the beginning of the next line
        col = 0
        line = pos.line + 1

        # make sure a suitable number of leading empty lines is used (at least 0/1 depending on the symbol type,
        # otherwise as many as the caller wanted to insert)
        original_leading_newlines = self._count_leading_newlines(body)
        body = body.lstrip("\r\n")
        min_empty_lines = 0
        if symbol.is_neighbouring_definition_separated_by_empty_line():
            min_empty_lines = 1
        num_leading_empty_lines = max(min_empty_lines, original_leading_newlines)
        if num_leading_empty_lines:
            body = ("\n" * num_leading_empty_lines) + body

        # make sure the one line break succeeding the original symbol, which we repurposed as prefix via
        # `line += 1`, is replaced
        body = body.rstrip("\r\n") + "\n"

        with self.edited_file_context(relative_file_path) as edited_file:
            edited_file.insert_text_at_position(PositionInFile(line, col), body)

    def insert_before_symbol(self, name_path: str, relative_file_path: str, body: str) -> None:
        """
        Inserts content before the symbol with the given name in the given file.
        """
        symbol = self._find_unique_symbol(name_path, relative_file_path)
        symbol_start_pos = symbol.get_body_start_position_or_raise()

        # insert position is the start of line where the symbol is defined
        line = symbol_start_pos.line
        col = 0

        original_trailing_empty_lines = self._count_trailing_newlines(body) - 1

        # ensure eol is present at end
        body = body.rstrip() + "\n"

        # add suitable number of trailing empty lines after the body (at least 0/1 depending on the symbol type,
        # otherwise as many as the caller wanted to insert)
        min_trailing_empty_lines = 0
        if symbol.is_neighbouring_definition_separated_by_empty_line():
            min_trailing_empty_lines = 1
        num_trailing_newlines = max(min_trailing_empty_lines, original_trailing_empty_lines)
        body += "\n" * num_trailing_newlines

        # apply edit
        with self.edited_file_context(relative_file_path) as edited_file:
            edited_file.insert_text_at_position(PositionInFile(line=line, col=col), body)

    def insert_at_line(self, relative_path: str, line: int, content: str) -> None:
        """
        Inserts content at the given line in the given file.

        :param relative_path: the relative path of the file in which to insert content
        :param line: the 0-based index of the line to insert content at
        :param content: the content to insert
        """
        with self.edited_file_context(relative_path) as edited_file:
            edited_file.insert_text_at_position(PositionInFile(line, 0), content)

    def delete_lines(self, relative_path: str, start_line: int, end_line: int) -> None:
        """
        Deletes lines in the given file.

        :param relative_path: the relative path of the file in which to delete lines
        :param start_line: the 0-based index of the first line to delete (inclusive)
        :param end_line: the 0-based index of the last line to delete (inclusive)
        """
        with self.edited_file_context(relative_path) as edited_file:
            self._delete_line_range(edited_file, start_line, end_line)

    def replace_lines(self, relative_path: str, start_line: int, end_line: int, content: str) -> None:
        """
        Replaces a range of lines in the given file, writing the file once.

        Deleting the range and inserting the replacement as two separate operations
        would persist the deletion even if the insertion failed, leaving the file
        without the lines the caller asked to replace.

        :param relative_path: the relative path of the file in which to replace the lines
        :param start_line: the 0-based index of the first line to replace (inclusive)
        :param end_line: the 0-based index of the last line to replace (inclusive)
        :param content: the content to insert in place of the range
        """
        with self.edited_file_context(relative_path) as edited_file:
            self._delete_line_range(edited_file, start_line, end_line)
            edited_file.insert_text_at_position(PositionInFile(line=start_line, col=0), content)

    def _delete_line_range(self, edited_file: "CodeEditor.EditedFile", start_line: int, end_line: int) -> None:
        """
        Deletes the given inclusive line range from an open edited file.

        :param edited_file: the open file to delete from
        :param start_line: the 0-based index of the first line to delete (inclusive)
        :param end_line: the 0-based index of the last line to delete (inclusive)
        """
        start_pos = PositionInFile(line=start_line, col=0)
        end_pos = PositionInFile(line=end_line + 1, col=0)
        edited_file.delete_text_between_positions(start_pos, end_pos)

    def delete_symbol(self, name_path: str, relative_file_path: str) -> None:
        """
        Deletes the symbol with the given name in the given file.
        """
        symbol = self._find_unique_symbol(name_path, relative_file_path)
        start_pos = symbol.get_body_start_position_or_raise()
        end_pos = symbol.get_body_end_position_or_raise()

        with self.edited_file_context(relative_file_path) as edited_file:
            # do the actual deletion
            edited_file.delete_text_between_positions(start_pos, end_pos)

            # empty line removal heuristic:
            # After the deletion, go to the line where the deleted symbol started,
            # check whether it and any subsequent lines are empty, and if so, delete them.
            # The empty lines preceding the deleted symbol's body should normally suffice as a separator
            # between the symbols before and after the deleted symbol.
            start_pos.col = 0
            stepper = TextStepper(edited_file.get_contents())
            stepper.step_to(start_pos.line, start_pos.col)
            apply_empty_line_deletion = False
            while stepper.step_line():
                line = stepper.get_last_line(with_end=False)
                if line.strip() == "":
                    end_pos.line = stepper.line
                    end_pos.col = stepper.col
                    apply_empty_line_deletion = True
                else:
                    break
            if apply_empty_line_deletion:
                edited_file.delete_text_between_positions(start_pos, end_pos)

    @abstractmethod
    def rename_symbol(self, name_path: str, relative_path: str, new_name: str) -> str:
        pass


class LanguageServerCodeEditor(CodeEditor[LanguageServerSymbol]):
    def __init__(self, symbol_retriever: LanguageServerSymbolRetriever):
        super().__init__(project=symbol_retriever.project)
        self._symbol_retriever = symbol_retriever

    def _on_file_created(self, relative_path: str) -> None:
        # notify language servers of the new file so they can index it
        events = [LanguageServerFileChangeEvent(relative_path, FileChangeType.Created)]
        self._symbol_retriever.get_ls_manager().send_project_file_events(events)

    def _get_language_server(self, relative_path: str) -> SolidLanguageServer:
        return self._symbol_retriever.get_language_server(relative_path)

    class EditedFile(CodeEditor.EditedFile):
        def __init__(self, lang_server: SolidLanguageServer, relative_path: str, file_buffer: LSPFileBuffer):
            super().__init__(relative_path)
            self._lang_server = lang_server
            self._file_buffer = file_buffer

        def get_contents(self) -> str:
            return self._file_buffer.contents

        def set_contents(self, contents: str) -> None:
            self._file_buffer.contents = contents

        def delete_text_between_positions(self, start_pos: PositionInFile, end_pos: PositionInFile) -> None:
            self._lang_server.delete_text_between_positions(self.relative_path, start_pos.to_lsp_position(), end_pos.to_lsp_position())

        def insert_text_at_position(self, pos: PositionInFile, text: str) -> None:
            self._lang_server.insert_text_at_position(self.relative_path, pos.line, pos.col, text)

        def apply_text_edits(self, text_edits: list[ls_types.TextEdit]) -> None:
            return self._lang_server.apply_text_edits_to_file(self.relative_path, text_edits)

        def discard_unsaved_contents(self) -> None:
            self._lang_server.discard_unsaved_contents(self.relative_path)

    @contextmanager
    def _open_file_context(self, relative_path: str) -> Iterator["CodeEditor.EditedFile"]:
        # an edit neither starts a language server nor needs one: the file's server only follows it if it is running
        lang_server = self._symbol_retriever.get_running_language_server(relative_path)
        if lang_server is None:
            yield self.PlainEditedFile(relative_path, self.project)
            return
        with lang_server.open_file(relative_path) as file_buffer:
            yield self.EditedFile(lang_server, relative_path, file_buffer)

    def _get_code_file_content(self, relative_path: str) -> str:
        """Get the content of a file using the language server."""
        lang_server = self._get_language_server(relative_path)
        return lang_server.language_server.retrieve_full_file_content(relative_path)

    def _find_unique_symbol(self, name_path: str, relative_file_path: str) -> LanguageServerSymbol:
        return self._symbol_retriever.find_unique(name_path, within_relative_path=relative_file_path)

    def _relative_path_from_uri(self, uri: str) -> str:
        return os.path.relpath(PathUtils.uri_to_path(uri), self.project_root)

    class EditOperation(ABC):
        @abstractmethod
        def apply(self) -> None:
            pass

        @property
        @abstractmethod
        def changed_relative_paths(self) -> list[str]:
            """
            :return: the files this operation changes, relative to the project root
            """

        @property
        def num_changes(self) -> int:
            """
            :return: the number of changes the operation makes
            """
            return 1

        def changes_text_at(self, relative_path: str | None, position: tuple[int, int]) -> bool:
            """
            :param relative_path: the file, relative to the project root, or None for a file outside the project
            :param position: a line and column in the file before the operation
            :return: whether the operation replaces the text at the position
            """
            return False

        @property
        def replaced_ranges(self) -> list[tuple[str, ls_types.Range]]:
            """
            The files, relative to the project root, and the ranges in them, before the operation, whose text the operation replaces
            """
            return []

    class EditOperationFileTextEdits(EditOperation):
        def __init__(self, code_editor: "LanguageServerCodeEditor", file_uri: str, text_edits: list[ls_types.TextEdit]):
            self._code_editor = code_editor
            self._relative_path = code_editor._relative_path_from_uri(file_uri)
            self._text_edits = text_edits

        @property
        def changed_relative_paths(self) -> list[str]:
            return [self._relative_path]

        @property
        def num_changes(self) -> int:
            return len(self._text_edits)

        def changes_text_at(self, relative_path: str | None, position: tuple[int, int]) -> bool:
            return relative_path == self._relative_path and any(
                (edit["range"]["start"]["line"], edit["range"]["start"]["character"])
                <= position
                < (edit["range"]["end"]["line"], edit["range"]["end"]["character"])
                for edit in self._text_edits
            )

        @property
        def replaced_ranges(self) -> list[tuple[str, ls_types.Range]]:
            return [(self._relative_path, edit["range"]) for edit in self._text_edits]

        def apply(self) -> None:
            with self._code_editor.edited_file_context(self._relative_path) as edited_file:
                edited_file = cast(LanguageServerCodeEditor.EditedFile, edited_file)
                edited_file.apply_text_edits(self._text_edits)

    class EditOperationRenameFile(EditOperation):
        def __init__(self, code_editor: "LanguageServerCodeEditor", old_uri: str, new_uri: str):
            self._code_editor = code_editor
            self._old_relative_path = code_editor._relative_path_from_uri(old_uri)
            self._new_relative_path = code_editor._relative_path_from_uri(new_uri)

        @property
        def changed_relative_paths(self) -> list[str]:
            return [self._old_relative_path, self._new_relative_path]

        def apply(self) -> None:
            old_abs_path = os.path.join(self._code_editor.project_root, self._old_relative_path)
            new_abs_path = os.path.join(self._code_editor.project_root, self._new_relative_path)
            os.rename(old_abs_path, new_abs_path)

    def _workspace_edit_to_edit_operations(self, workspace_edit: ls_types.WorkspaceEdit) -> list["LanguageServerCodeEditor.EditOperation"]:
        operations: list[LanguageServerCodeEditor.EditOperation] = []

        if "changes" in workspace_edit:
            for uri, edits in workspace_edit["changes"].items():
                operations.append(self.EditOperationFileTextEdits(self, uri, edits))

        if "documentChanges" in workspace_edit:
            for change in workspace_edit["documentChanges"]:
                if "textDocument" in change and "edits" in change:
                    operations.append(self.EditOperationFileTextEdits(self, change["textDocument"]["uri"], change["edits"]))
                elif "kind" in change:
                    if change["kind"] == "rename":
                        operations.append(self.EditOperationRenameFile(self, change["oldUri"], change["newUri"]))
                    else:
                        raise ValueError(f"Unhandled document change kind: {change}; Please report to Serena developers.")
                else:
                    raise ValueError(f"Unhandled document change format: {change}; Please report to Serena developers.")

        return operations

    def rename_symbol(self, name_path: str, relative_path: str, new_name: str) -> str:
        """
        Renames a symbol, file, or directory throughout the codebase.

        :param name_path: the name path of the symbol to rename
        :param relative_path: the relative path of the file containing the symbol.
        :param new_name: the new name
        :return: a status message
        """
        symbol = self._find_unique_symbol(name_path, relative_path)
        if not symbol.location.has_position_in_file():
            raise ValueError(f"Symbol '{name_path}' does not have a valid position in file for renaming")

        # After has_position_in_file check, line and column are guaranteed to be non-None
        assert symbol.location.line is not None
        assert symbol.location.column is not None

        lang_server = self._get_language_server(relative_path)
        rename_result = lang_server.request_rename_symbol_edit(
            relative_file_path=relative_path, line=symbol.location.line, column=symbol.location.column, new_name=new_name
        )
        if rename_result is None:
            raise ValueError(
                f"Language server for {lang_server.language_id} returned no rename edits for symbol '{name_path}'. "
                f"The symbol might not support renaming."
            )
        operations = self._workspace_edit_to_edit_operations(rename_result)
        num_changes = sum(operation.num_changes for operation in operations)

        if num_changes == 0:
            raise ValueError(
                f"Renaming symbol '{name_path}' to '{new_name}' resulted in no changes being applied; renaming may not be supported."
            )

        changed_files = tuple(dict.fromkeys(path for operation in operations for path in operation.changed_relative_paths))

        # count the uses that stay as they are, before the edit moves them; not knowing them is no reason not to rename
        try:
            uses_left = self._find_uses_left(lang_server, relative_path, symbol, operations, changed_files)
        except Exception as e:
            log.warning("Could not determine the uses that the rename of '%s' leaves", name_path, exc_info=e)
            uses_left = UsesLeft()

        for operation in operations:
            operation.apply()
        return RenameOutcome(
            name_path=name_path,
            new_name=new_name,
            changed_files=changed_files,
            n_changes=num_changes,
            uses_left=uses_left,
        ).message()

    def _read_range(self, relative_path: str, text_range: ls_types.Range) -> str | None:
        """
        :param text_range: a range with columns as the language server counts them
        :return: the text in the range; None if it spans several lines
        """
        start, end = text_range["start"], text_range["end"]
        if start["line"] != end["line"]:
            return None
        line_text = TextUtils.get_line(self.project.read_file(relative_path), start["line"])
        start_column = TextUtils.utf16_offset_to_codepoint_offset(line_text, start["character"])
        end_column = TextUtils.utf16_offset_to_codepoint_offset(line_text, end["character"])
        return line_text[start_column:end_column]

    def _find_uses_left(
        self,
        lang_server: SolidLanguageServer,
        relative_path: str,
        symbol: LanguageServerSymbol,
        operations: list[EditOperation],
        changed_files: tuple[str, ...],
    ) -> UsesLeft:
        """
        :return: the references to the symbol outside its declaration that the operations do not change, except for those under another
            name, as behind an import alias. If the operations change the declaration's file only and the language server may not know
            the uses in the project's other files, the files of the same type that hold the symbol's name.
        """
        line, column = symbol.location.line, symbol.location.column
        assert line is not None and column is not None
        references = {
            (location["relativePath"], (location["range"]["start"]["line"], location["range"]["start"]["character"])): location["range"]
            for location in lang_server.request_references(relative_path, line, column) or []
        }
        references.pop((relative_path, (line, column)), None)

        # the text that the rename replaces is the name as it is spelt in the code, which the symbol's name need not be, e.g. without
        # the quotes of a key; the symbol's own range is of no use here, as with some servers it holds the whole declaration
        replaced_texts = {self._read_range(*replaced_range) for operation in operations for replaced_range in operation.replaced_ranges}
        names = {symbol.name, *replaced_texts} - {None, ""}

        def is_left(path: str | None, position: tuple[int, int], text_range: ls_types.Range) -> bool:
            if any(operation.changes_text_at(path, position) for operation in operations):
                return False
            try:
                return path is None or self._read_range(path, text_range) in names
            except Exception as e:
                log.warning("Could not read the reference to '%s' at %s:%s", symbol.name, path, position, exc_info=e)
                return True

        n_references = sum(is_left(path, position, text_range) for (path, position), text_range in references.items())

        # the server for JavaScript often knows the file alone (without a jsconfig.json, or with a tsconfig.json that leaves
        # JavaScript out), so that references within the file prove nothing, except for a name inside another symbol, as such
        # names often belong to several symbols
        path_suffix = os.path.splitext(relative_path)[1]
        if path_suffix in (".js", ".jsx", ".mjs", ".cjs") and NAME_PATH_SEP not in symbol.get_name_path():
            knows_uses = any(path != relative_path for path, _ in references)
        else:
            knows_uses = len(references) > 0
        if n_references > 0 or knows_uses or changed_files != (relative_path,):
            return UsesLeft(n_references=n_references)

        name = re.compile(rf"(?<![\w$]){re.escape(symbol.name)}(?![\w$])")
        other_files = (source_file.rel_path for source_file in self.project.gather_source_files())
        n_files = sum(
            path != relative_path and path.endswith(path_suffix) and name.search(self.project.read_file(path)) is not None
            for path in other_files
        )
        return UsesLeft(n_files_with_name=n_files)


class JetBrainsCodeEditor(CodeEditor[JetBrainsSymbol]):
    def __init__(self, project: Project) -> None:
        self._project = project
        super().__init__(project)

    def _on_file_created(self, relative_path: str) -> None:
        self._refresh_file_in_ide(relative_path)

    @contextmanager
    def _open_file_context(self, relative_path: str) -> Iterator["CodeEditor.EditedFile"]:
        yield self.PlainEditedFile(relative_path, self._project)

    def _refresh_file_in_ide(self, relative_path: str):
        try:
            with JetBrainsPluginClient.from_project(self._project) as client:
                client.refresh_file(relative_path)
        except ServerNotFoundError:
            log.debug("JetBrains plugin server not found; file refresh skipped for %s", relative_path)

    def _save_edited_file(self, edited_file: "CodeEditor.EditedFile") -> None:
        super()._save_edited_file(edited_file)
        self._refresh_file_in_ide(edited_file.relative_path)

    def _find_unique_symbol(self, name_path: str, relative_file_path: str) -> JetBrainsSymbol:
        with JetBrainsPluginClient.from_project(self._project) as client:
            result = client.find_symbol(name_path, relative_path=relative_file_path, include_body=False, depth=0, include_location=True)
            symbols = result["symbols"]
            if not symbols:
                raise ValueError(f"No symbol with name {name_path} found in file {relative_file_path}")
            if len(symbols) > 1:
                raise ValueError(
                    f"Found multiple {len(symbols)} symbols with name {name_path} in file {relative_file_path}: "
                    + json.dumps(symbols, indent=2)
                )
            return JetBrainsSymbol(symbols[0], self._project)

    def rename_symbol(
        self,
        name_path: str | None,
        relative_path: str,
        new_name: str,
        rename_in_comments: bool = False,
        rename_in_text_occurrences: bool = False,
    ) -> str:
        """
        Renames a code symbol, file, or directory throughout the codebase.

        :param name_path: the name path of the symbol to rename. Set to None for renaming a file or directory.
        :param relative_path: if `name_path` is passed, the relative path of the file containing the symbol.
            Otherwise, the path to the directory or file to rename.
        :param new_name: the new name
        :param rename_in_comments: whether to rename occurrences of the symbol in comments
        :param rename_in_text_occurrences: whether to rename occurrences of the symbol in text
        :return: a status message
        """
        with JetBrainsPluginClient.from_project(self._project) as client:
            client.rename_symbol(
                name_path=name_path,
                relative_path=relative_path,
                new_name=new_name,
                rename_in_comments=rename_in_comments,
                rename_in_text_occurrences=rename_in_text_occurrences,
            )
            return "Success"


class EditedFileContext:
    """
    Context manager for file editing.

    Create the context, then use `set_updated_content` to set the new content, the original content
    being provided in `original_content`.
    When exiting the context without an exception, the updated content will be written back to the file.
    """

    def __init__(self, relative_path: str, code_editor: CodeEditor):
        self._relative_path = relative_path
        self._code_editor = code_editor
        self._edited_file: CodeEditor.EditedFile | None = None
        self._edited_file_context: Any = None

    def __enter__(self) -> Self:
        self._edited_file_context = self._code_editor.edited_file_context(self._relative_path)
        self._edited_file = self._edited_file_context.__enter__()
        return self

    def get_original_content(self) -> str:
        """
        :return: the original content of the file before any modifications.
        """
        assert self._edited_file is not None
        return self._edited_file.get_contents()

    def set_updated_content(self, content: str) -> None:
        """
        Sets the updated content of the file, which will be written back to the file
        when the context is exited without an exception.

        :param content: the updated content of the file
        """
        assert self._edited_file is not None
        self._edited_file.set_contents(content)

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        assert self._edited_file_context is not None
        self._edited_file_context.__exit__(exc_type, exc_value, traceback)
