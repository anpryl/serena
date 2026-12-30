"""Edits through the language server code editor, which never need a language server."""

import threading
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from serena.code_editor import LanguageServerCodeEditor
from serena.lsp.lsp_diagnostics import DiagnosticsDiff, EditedFilePath, PublishedDiagnosticsSnapshot
from serena.project import Project
from serena.symbol import LanguageServerSymbolRetriever
from solidlsp import SolidLanguageServer
from test.conftest import create_default_serena_config


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Project]:
    (tmp_path / "app.py").write_text("def greeting():\n    return 'hi'\n")
    (tmp_path / "README.md").write_text("# Title\n")
    project = Project.load(tmp_path, serena_config=create_default_serena_config())
    project.create_language_server_manager()
    try:
        yield project
    finally:
        project.shutdown(timeout=5)


def test_a_file_no_language_server_serves_can_be_edited(project: Project) -> None:
    editor = LanguageServerCodeEditor(LanguageServerSymbolRetriever(project))

    editor.insert_at_line("README.md", 1, "Text\n")

    assert Path(project.project_root, "README.md").read_text() == "# Title\nText\n"


def test_editing_a_file_whose_language_server_is_not_running_does_not_start_it(project: Project) -> None:
    editor = LanguageServerCodeEditor(LanguageServerSymbolRetriever(project))

    editor.replace_lines("app.py", 1, 1, "    return 'hello'\n")

    assert Path(project.project_root, "app.py").read_text() == "def greeting():\n    return 'hello'\n"
    assert project.get_language_server_manager_or_raise().get_active_language_server_ids() == []


def test_diagnostics_around_an_edit_of_a_file_whose_language_server_is_not_running_do_not_start_it(project: Project) -> None:
    retriever = LanguageServerSymbolRetriever(project)
    edited_files = [EditedFilePath("app.py", "app.py"), EditedFilePath("README.md", "README.md")]

    before_edit = PublishedDiagnosticsSnapshot(edited_files, retriever)
    diff = DiagnosticsDiff(before_edit, edited_files, retriever)

    assert diff.get_grouped_diagnostics().get_dict() == {}
    assert project.get_language_server_manager_or_raise().get_active_language_server_ids() == []


def _editor_with_language_server(project: Project, monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, LanguageServerCodeEditor]:
    language_server = MagicMock(repository_root_path=str(project.project_root), open_file_buffers={}, _encoding="utf-8")
    language_server._path_contains_dots.return_value = False
    language_server._resolve_file_uri = lambda path: Path(project.project_root, path).as_uri()
    language_server.open_file = lambda path: SolidLanguageServer.open_file(language_server, path)
    language_server.discard_unsaved_contents = lambda path: SolidLanguageServer.discard_unsaved_contents(language_server, path)
    retriever = LanguageServerSymbolRetriever(project)
    monkeypatch.setattr(retriever, "get_running_language_server", lambda _: language_server)
    return language_server, LanguageServerCodeEditor(retriever)


def test_the_file_on_disk_counts_again_after_an_edit(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    language_server, editor = _editor_with_language_server(project, monkeypatch)
    path = Path(project.project_root, "app.py")

    with language_server.open_file("app.py") as buffer:
        with pytest.raises(ZeroDivisionError), editor.edited_file_context("app.py") as edited_file:
            edited_file.set_contents("given up")
            _ = 1 / 0
        assert buffer.contents == "def greeting():\n    return 'hi'\n"

        with editor.edited_file_context("app.py") as edited_file:
            edited_file.set_contents("saved")
        path.write_text("written by another program")
        assert buffer.contents == "written by another program"


def test_an_edit_is_saved_though_other_calls_use_the_file_meanwhile(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    _, editor = _editor_with_language_server(project, monkeypatch)
    seen: list[str] = []

    def read_and_give_up_an_edit() -> None:
        seen.append(editor.read_file("app.py"))
        with suppress(ZeroDivisionError), editor.edited_file_context("app.py"):
            _ = 1 / 0

    with editor.edited_file_context("app.py") as edited_file:
        edited_file.set_contents("edited")
        other_call = threading.Thread(target=read_and_give_up_an_edit)
        other_call.start()
        other_call.join(5)

    assert seen == ["edited"]
    assert Path(project.project_root, "app.py").read_text() == "edited"
