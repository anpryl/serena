# SPDX-License-Identifier: GPL-3.0-or-later

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Self

from serena.util.path_renderer import PathRenderer
from serena.util.text_utils import TextOutputUtils
from solidlsp import ls_types
from solidlsp.lsp_protocol_handler.lsp_types import DiagnosticSeverity

if TYPE_CHECKING:
    from serena.agent import SerenaAgent
    from serena.symbol import LanguageServerSymbolRetriever
    from solidlsp import SolidLanguageServer


@dataclass(frozen=True)
class EditedFilePath:
    before_relative_path: str
    after_relative_path: str


@dataclass(frozen=True)
class DiagnosticIdentity:
    message: str
    start_line: int
    start_character: int
    end_line: int
    end_character: int
    severity: int | None
    code_repr: str | None
    source: str | None

    @classmethod
    def from_diagnostic(cls, diagnostic: ls_types.Diagnostic) -> "DiagnosticIdentity":
        diagnostic_range = diagnostic["range"]
        start = diagnostic_range["start"]
        end = diagnostic_range["end"]
        return DiagnosticIdentity(
            message=diagnostic["message"],
            start_line=start["line"],
            start_character=start["character"],
            end_line=end["line"],
            end_character=end["character"],
            severity=diagnostic.get("severity"),
            code_repr=cls._diagnostic_code_repr(diagnostic.get("code")),
            source=diagnostic.get("source"),
        )

    @staticmethod
    def _diagnostic_code_repr(code: Any) -> str | None:
        if code is None:
            return None
        try:
            return json.dumps(code, sort_keys=True, ensure_ascii=False)
        except TypeError:
            return repr(code)


class PublishedDiagnosticsSnapshot:
    def __init__(
        self,
        edited_file_paths: Iterable[EditedFilePath],
        symbol_retriever: "LanguageServerSymbolRetriever",
        start_language_servers: bool = False,
    ):
        """
        :param edited_file_paths: the files that are to be edited
        :param symbol_retriever: the retriever that provides the language servers of the files
        :param start_language_servers: whether to start the language servers of the files that are not running, for an
            edit that requires them anyway; otherwise, a file whose language server is not running is not captured
        """
        generation_by_after_path: dict[str, int] = {}
        warning_identities_by_before_path: dict[str, set[DiagnosticIdentity]] = {}

        for edited_file_path in edited_file_paths:
            language_server: "SolidLanguageServer | None"
            if start_language_servers:
                try:
                    language_server = symbol_retriever.get_language_server(edited_file_path.after_relative_path)
                except Exception:
                    # the edit itself reports why the file has no language server
                    continue
            else:
                language_server = symbol_retriever.get_running_language_server(edited_file_path.after_relative_path)
                if language_server is None:
                    continue

            generation_by_after_path[edited_file_path.after_relative_path] = language_server.get_published_diagnostics_generation(
                edited_file_path.after_relative_path
            )

            cached_diagnostics = language_server.get_cached_published_text_document_diagnostics(
                edited_file_path.before_relative_path,
                min_severity=2,
            )
            if cached_diagnostics is None:
                try:
                    requested_diagnostics = language_server.request_text_document_diagnostics(
                        edited_file_path.before_relative_path,
                        min_severity=2,
                    )
                except Exception:
                    requested_diagnostics = []
                # an empty answer is also given when the server answered nothing in time; it shows a clean file only
                # if the server has published the file's diagnostics
                cached_diagnostics = requested_diagnostics or language_server.get_cached_published_text_document_diagnostics(
                    edited_file_path.before_relative_path,
                    min_severity=2,
                )
            if cached_diagnostics is None:
                continue
            warning_identities_by_before_path[edited_file_path.before_relative_path] = {
                DiagnosticIdentity.from_diagnostic(diagnostic) for diagnostic in cached_diagnostics
            }

        self.generation_by_after_path = generation_by_after_path
        self.warning_identities_by_before_path = warning_identities_by_before_path
        """
        the identities of the warnings of each file before the edit, for each file whose diagnostics were obtained
        """


class GroupedDiagnostics:
    def __init__(self) -> None:
        self._grouped_diagnostics: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}

    def add(self, relative_path: str, name_path: str, diagnostic: ls_types.Diagnostic) -> None:
        severity_name = self._diagnostic_severity_name(diagnostic.get("severity"))
        self._grouped_diagnostics.setdefault(relative_path, {}).setdefault(severity_name, {}).setdefault(name_path, []).append(
            self._diagnostic_output_dict(diagnostic)
        )

    def get_dict(self) -> dict[str, dict[str, dict[str, list[dict[str, Any]]]]]:
        """
        Returns a nested dictionary of the form:
        {
            relative_file_path: {
                severity_name: {
                    name_path: [
                        diagnostic_dict,
                        ...
                    ],
                    ...
                },
                ...
            },
            ...
        }
        where:
        - relative_file_path is the path of the file containing the diagnostic, rendered in the style of the current call
        - severity_name is the name of the diagnostic severity (e.g. "Warning", "Error")
        - name_path is the name path of the symbol that owns the diagnostic (or "<file>" if no owner symbol was found)
        - diagnostic_dict is a dictionary containing the diagnostic's message, range, and optionally code and source
        """
        renderer = PathRenderer.current()
        return {renderer.render(path): by_severity for path, by_severity in self._grouped_diagnostics.items()}

    @staticmethod
    def _diagnostic_severity_name(severity: int | None) -> str:
        if severity is None:
            return "Unknown"
        try:
            return DiagnosticSeverity(severity).name
        except ValueError:
            return f"Severity_{severity}"

    @staticmethod
    def _diagnostic_output_dict(diagnostic: ls_types.Diagnostic) -> dict[str, Any]:
        result: dict[str, Any] = {
            "message": diagnostic["message"],
            "range": diagnostic["range"],
        }
        if "code" in diagnostic:
            result["code"] = diagnostic["code"]
        if "source" in diagnostic:
            result["source"] = diagnostic["source"]
        return result


class DiagnosticsDiff:
    def __init__(
        self,
        before_snapshot: PublishedDiagnosticsSnapshot,
        edited_files: Iterable[EditedFilePath],
        symbol_retriever: "LanguageServerSymbolRetriever",
    ):
        grouped_diagnostics = GroupedDiagnostics()

        for edited_file_path in edited_files:
            language_server = symbol_retriever.get_running_language_server(edited_file_path.after_relative_path)
            if language_server is None:
                continue
            # without the diagnostics from before the edit, no diagnostic can be told to be new
            existing_warning_identities = before_snapshot.warning_identities_by_before_path.get(edited_file_path.before_relative_path)
            if existing_warning_identities is None:
                continue

            published_diagnostics = language_server.request_published_text_document_diagnostics(
                relative_file_path=edited_file_path.after_relative_path,
                after_generation=before_snapshot.generation_by_after_path.get(edited_file_path.after_relative_path, -1),
                timeout=2.5,
                min_severity=2,
                allow_cached=True,
            )
            if not published_diagnostics:
                try:
                    published_diagnostics = language_server.request_text_document_diagnostics(
                        edited_file_path.after_relative_path,
                        min_severity=2,
                    )
                except:
                    published_diagnostics = None
            if published_diagnostics is None:
                continue

            new_warning_identities: set[DiagnosticIdentity] = set()

            for diagnostic in published_diagnostics:
                diagnostic_identity = DiagnosticIdentity.from_diagnostic(diagnostic)
                if diagnostic_identity in existing_warning_identities or diagnostic_identity in new_warning_identities:
                    continue
                new_warning_identities.add(diagnostic_identity)

                diagnostic_start = diagnostic["range"]["start"]
                owner_symbol = symbol_retriever.find_diagnostic_owner_symbol(
                    relative_file_path=edited_file_path.after_relative_path,
                    line=diagnostic_start["line"],
                    column=diagnostic_start["character"],
                    language_server=language_server,
                )
                name_path = owner_symbol.get_name_path() if owner_symbol is not None else "<file>"
                grouped_diagnostics.add(edited_file_path.after_relative_path, name_path, diagnostic)

        self._grouped_diagnostics = grouped_diagnostics

    def get_grouped_diagnostics(self) -> GroupedDiagnostics:
        return self._grouped_diagnostics


class DiagnosticsContext:
    ENABLE_DIAGNOSTICS_DEFAULT: bool = False
    """
    Global flag to enable/disable diagnostics for LSP-based editing tools derived from this class.
    The feature is currently disabled, because per-edit diagnostics are a questionable feature, since individual
    edits often intentionally introduce diagnostics (e.g. function signature mismatches or even syntax errors) that 
    are then resolved in subsequent edits.
    """

    DIAGNOSTICS_KEY = "diagnostics[warning-or-higher]"

    def __init__(
        self,
        agent: "SerenaAgent",
        *edited_relative_paths: str,
        enable: bool = ENABLE_DIAGNOSTICS_DEFAULT,
        start_language_servers: bool = False,
    ) -> None:
        """
        :param agent: the agent
        :param edited_relative_paths: the relative paths of the files that are to be edited within the context
        :param enable: whether to capture and report diagnostics
        :param start_language_servers: whether to start the language servers of the edited files that are not running
            before the edit, for an edit that requires them anyway; otherwise, diagnostics are reported only for files
            whose language server is running before the edit
        """
        self._is_diagnostics_enabled = enable and agent.get_language_backend()
        self._edited_files = [EditedFilePath(path, path) for path in edited_relative_paths]
        self._before_edit_diagnostics_snapshot: PublishedDiagnosticsSnapshot | None = None
        self._symbol_retriever: Optional["LanguageServerSymbolRetriever"] | None = None
        if self._is_diagnostics_enabled:
            from serena.symbol import LanguageServerSymbolRetriever  # local import to avoid a circular dependency

            self._symbol_retriever = LanguageServerSymbolRetriever(agent.get_active_project_or_raise())
            self._before_edit_diagnostics_snapshot = PublishedDiagnosticsSnapshot(
                self._edited_files, self._symbol_retriever, start_language_servers=start_language_servers
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def format_result(
        self,
        base_result: str,
    ) -> str:
        if not self._is_diagnostics_enabled:
            return base_result

        if self._before_edit_diagnostics_snapshot is None:
            return base_result

        assert self._symbol_retriever is not None
        diagnostics_diff = DiagnosticsDiff(self._before_edit_diagnostics_snapshot, self._edited_files, self._symbol_retriever)
        grouped_diagnostics = diagnostics_diff.get_grouped_diagnostics().get_dict()

        if not grouped_diagnostics:
            return base_result
        else:
            result_dict = {
                "result": base_result,
                self.DIAGNOSTICS_KEY: grouped_diagnostics,
            }
            return TextOutputUtils.to_json(result_dict)
