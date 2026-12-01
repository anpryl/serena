"""Edits through the language server code editor, which never need a language server."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from serena.code_editor import LanguageServerCodeEditor
from serena.lsp.lsp_diagnostics import DiagnosticsDiff, EditedFilePath, PublishedDiagnosticsSnapshot
from serena.project import Project
from serena.symbol import LanguageServerSymbolRetriever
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
