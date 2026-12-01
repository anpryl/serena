"""Language servers chosen per file and started on first use, with real language servers."""

import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from serena.config.serena_config import SerenaConfig
from serena.ls_manager import LanguageServerManager, LanguageServerStartFailed, NoLanguageServerForFile
from serena.project import Project
from serena.symbol import LanguageServerSymbolRetriever
from solidlsp.ls_config import LanguageServerId
from test.conftest import create_default_serena_config, language_server_tests_enabled

_EXECUTABLES: dict[LanguageServerId, tuple[str, ...]] = {
    LanguageServerId.GO: ("go", "gopls"),
    LanguageServerId.NIX: ("nixd",),
}
"""
the executables that a language server needs on the PATH in these tests, for the languages whose tests are enabled
without them
"""

_GO_FILES = {
    "go.mod": "module example.com/greeting\n\ngo 1.21\n",
    "main.go": 'package main\n\nfunc GoGreeting() string {\n\treturn "hi"\n}\n\nfunc main() {}\n',
}


def _requires(*ls_ids: LanguageServerId) -> Callable[[Callable], Callable]:
    """
    Marks a test with the markers of the given languages and skips it where one of their servers is unavailable: its
    tests are disabled, or an executable it needs is not on the PATH.
    """

    def decorate(test: Callable) -> Callable:
        for ls_id in ls_ids:
            test = getattr(pytest.mark, ls_id.get_key())(test)
            test = pytest.mark.skipif(not language_server_tests_enabled(ls_id), reason=f"{ls_id.get_key()} tests are disabled")(test)
            missing = [executable for executable in _EXECUTABLES.get(ls_id, ()) if shutil.which(executable) is None]
            test = pytest.mark.skipif(bool(missing), reason=f"{ls_id.get_key()} needs {', '.join(missing)} on the PATH")(test)
        return test

    return decorate


@contextmanager
def _project(root: Path, files: dict[str, str], serena_config: SerenaConfig | None = None) -> Iterator[Project]:
    for rel_path, content in files.items():
        (root / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (root / rel_path).write_text(content)
    project = Project.load(root, serena_config=serena_config or create_default_serena_config())
    project.create_language_server_manager()
    try:
        yield project
    finally:
        project.shutdown(timeout=5)


@_requires(LanguageServerId.PYTHON)
def test_a_project_whose_list_of_language_servers_is_empty_serves_its_python_file(tmp_path: Path) -> None:
    files = {
        ".serena/project.yml": "project_name: empty_list\nlanguage_servers: []\n",
        "app.py": "def py_greeting():\n    return 'hi'\n",
    }
    with _project(tmp_path, files) as project:
        symbols = LanguageServerSymbolRetriever(project).find("py_greeting", within_relative_path="app.py")

        assert [symbol.get_name_path() for symbol in symbols] == ["py_greeting"]


@_requires(LanguageServerId.GO, LanguageServerId.NIX)
def test_a_project_wide_query_returns_symbols_of_every_language_in_the_project(tmp_path: Path) -> None:
    files = {**_GO_FILES, "greeting.nix": '{\n  nixGreeting = "hi";\n}\n'}
    with _project(tmp_path, files) as project:
        symbols = LanguageServerSymbolRetriever(project).find("Greeting", substring_matching=True)

        assert {(symbol.get_name_path(), symbol.relative_path) for symbol in symbols} >= {
            ("GoGreeting", "main.go"),
            ("nixGreeting", "greeting.nix"),
        }


@_requires(LanguageServerId.GO)
def test_a_language_whose_server_cannot_start_fails_only_its_own_files(tmp_path: Path) -> None:
    serena_config = create_default_serena_config()
    serena_config.ls_specific_settings = {"python": {"ls_path": str(tmp_path / "missing" / "pyright-langserver")}}
    files = {**_GO_FILES, "app.py": "def py_greeting():\n    return 'hi'\n"}
    with _project(tmp_path, files, serena_config) as project:
        manager = project.get_language_server_manager_or_raise()
        retriever = LanguageServerSymbolRetriever(project)

        with pytest.raises(LanguageServerStartFailed) as first_failure:
            manager.get_language_server("app.py")
        go_symbols = retriever.find("GoGreeting", within_relative_path="main.go")
        with pytest.raises(LanguageServerStartFailed) as repeated_failure:
            manager.get_language_server("app.py")

        assert [symbol.get_name_path() for symbol in go_symbols] == ["GoGreeting"]
        assert str(repeated_failure.value).splitlines()[0] == str(first_failure.value).splitlines()[0]


@_requires(LanguageServerId.PYTHON)
def test_a_restart_starts_the_languages_that_were_running_at_once(tmp_path: Path) -> None:
    with _project(tmp_path, {"app.py": "def py_greeting():\n    return 'hi'\n"}) as project:
        project.get_language_server_manager_or_raise().get_language_server("app.py")

        failures = project.restart_language_servers()

        assert failures == []
        assert project.get_language_server_manager_or_raise().get_active_language_server_ids() == [LanguageServerId.PYTHON]


@_requires(LanguageServerId.PYTHON)
def test_a_restart_reports_a_language_that_still_cannot_start(tmp_path: Path) -> None:
    serena_config = create_default_serena_config()
    serena_config.ls_specific_settings = {"python": {"ls_path": str(tmp_path / "missing" / "pyright-langserver")}}
    with _project(tmp_path, {"app.py": "def py_greeting():\n    return 'hi'\n"}, serena_config) as project:
        with pytest.raises(LanguageServerStartFailed):
            project.get_language_server_manager_or_raise().get_language_server("app.py")

        failures = project.restart_language_servers()

        assert [failure.ls_id for failure in failures] == [LanguageServerId.PYTHON]


@_requires(LanguageServerId.PYTHON)
@pytest.mark.skipif(shutil.which("pyright-langserver") is None, reason="needs pyright-langserver on the PATH")
@pytest.mark.parametrize("recovery", ["retry delay", "restart"])
def test_a_language_that_failed_to_start_starts_after_the_retry_delay_or_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recovery: str
) -> None:
    monkeypatch.setattr(LanguageServerManager, "_RETRY_DELAY", 2.0)
    launcher = tmp_path / "bin" / "pyright-langserver"
    serena_config = create_default_serena_config()
    serena_config.ls_specific_settings = {"python": {"ls_path": str(launcher)}}
    with _project(tmp_path / "project", {"app.py": "def py_greeting():\n    return 'hi'\n"}, serena_config) as project:
        with pytest.raises(LanguageServerStartFailed):
            project.get_language_server_manager_or_raise().get_language_server("app.py")
        launcher.parent.mkdir()
        launcher.symlink_to(shutil.which("pyright-langserver"))  # type: ignore[arg-type]
        with pytest.raises(LanguageServerStartFailed):
            project.get_language_server_manager_or_raise().get_language_server("app.py")

        if recovery == "restart":
            assert project.restart_language_servers() == []
        else:
            time.sleep(2.1)
        symbols = LanguageServerSymbolRetriever(project).find("py_greeting", within_relative_path="app.py")

        assert [symbol.get_name_path() for symbol in symbols] == ["py_greeting"]


def test_a_markdown_file_resolves_to_no_language_server_and_starts_none(tmp_path: Path) -> None:
    with _project(tmp_path, {"README.md": "# Title\n", "app.py": "x = 1\n"}) as project:
        manager = project.get_language_server_manager_or_raise()

        assert not manager.has_suitable_ls_for_file("README.md")
        with pytest.raises(NoLanguageServerForFile):
            manager.get_language_server("README.md")
        assert manager.get_active_language_server_ids() == []
