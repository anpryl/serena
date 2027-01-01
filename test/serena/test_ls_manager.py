import concurrent.futures
import logging
import os
import pickle
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import psutil
import pytest

from serena.agent import SerenaAgent
from serena.config.serena_config import LanguageServerFileSystemSyncStrategy, ProjectConfig, SerenaConfig
from serena.ls_manager import (
    LanguageServerFileChangeEvent,
    LanguageServerManager,
    LanguageServerStartFailed,
    NoLanguageServerForFile,
)
from serena.ls_resolver import LanguageServerResolver
from serena.lsp.lsp_diagnostics import DiagnosticsContext
from serena.project import Project
from serena.repl.api.lsp_api import LspApi
from serena.symbol import LanguageServerSymbol, LanguageServerSymbolRetriever
from serena.task_executor import TaskExecutor
from solidlsp.ls_config import LanguageServerId, LanguageServerRegistry
from solidlsp.ls_exceptions import SolidLSPException
from solidlsp.ls_process import LanguageServerTerminatedException
from solidlsp.ls_types import SymbolKind, UnifiedSymbolInformation
from solidlsp.lsp_protocol_handler.lsp_types import FileChangeType
from test.conftest import project_context


class _FakeLanguageServer:
    """Duck-typed stand-in for SolidLanguageServer: the manager only calls
    `.start()`/`.is_running()`/`.save_cache()`/`.stop()` on it, never isinstance-checks the object.
    """

    def __init__(self, ls_id: LanguageServerId, spawn_process: bool, project_files: list[str] | None = None):
        self.ls_id = ls_id
        self.spawn_process = spawn_process
        self.project_files = project_files or []
        self.start_gate: threading.Event | None = None
        self.start_entered = threading.Event()
        self.proc: subprocess.Popen | None = None
        self.cache_saves = 0
        self._running = False
        self.server = SimpleNamespace(notify=SimpleNamespace(did_change_watched_files=lambda params: None))

    def is_ignored_path(self, relative_path: str, ignore_unsupported_files: bool = True) -> bool:
        return True

    def request_full_symbol_tree(self, within_relative_path: str | None = None, include_file=None) -> list[dict]:
        """Returns, for each project file the server's matcher accepts, a file symbol with one function `<stem>_fn`."""
        file_symbols = []
        for rel_path in self.project_files:
            if not self.ls_id.get_source_fn_matcher().is_relevant_filename(rel_path):
                continue
            if include_file is not None and not include_file(rel_path):
                continue
            stem = os.path.splitext(os.path.basename(rel_path))[0]
            location = {"relativePath": rel_path, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}}
            function: dict[str, Any] = {
                "name": f"{stem}_fn",
                "kind": SymbolKind.Function,
                "location": location,
                "selectionRange": location["range"],
                "children": [],
            }
            file_symbol = {"name": stem, "kind": SymbolKind.File, "location": location, "children": [function]}
            function["parent"] = file_symbol
            file_symbols.append(file_symbol)
        return file_symbols

    def request_document_symbols(self, relative_path: str) -> SimpleNamespace:
        file_symbols = [s for s in self.request_full_symbol_tree() if s["location"]["relativePath"] == relative_path]
        return SimpleNamespace(
            iter_symbols=lambda: iter([s for file_symbol in file_symbols for s in (file_symbol, *file_symbol["children"])])
        )

    def request_text_document_diagnostics(
        self, relative_file_path: str, start_line: int = 0, end_line: int = -1, min_severity: int = 4
    ) -> list[dict]:
        """Returns one warning on the first line of each file."""
        location_range = {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}
        return [{"severity": 2, "message": f"{self.ls_id.get_key()} warning in {relative_file_path}", "range": location_range}]

    def get_published_diagnostics_generation(self, relative_file_path: str) -> int:
        return -1

    def get_cached_published_text_document_diagnostics(self, relative_file_path: str, min_severity: int = 4) -> list[dict] | None:
        """Returns None, as the server published no diagnostics yet."""
        return None

    def request_published_text_document_diagnostics(self, relative_file_path: str, **kwargs: Any) -> list[dict] | None:
        return self.request_text_document_diagnostics(relative_file_path)

    def request_symbol_at_location(self, relative_file_path: str, line: int, column: int) -> dict | None:
        return None

    @contextmanager
    def open_file(self, relative_path: str) -> Iterator[None]:
        yield None

    def request_hover(self, relative_file_path: str, line: int, column: int, file_buffer: object = None) -> dict:
        return {"contents": f"{self.ls_id.get_key()} info on {relative_file_path}"}

    def start(self) -> "_FakeLanguageServer":
        if self.spawn_process:
            self.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(100)"])
        if self.start_gate is not None:
            self.start_entered.set()
            self.start_gate.wait(timeout=10)
        self._running = True
        return self

    def is_running(self) -> bool:
        return self._running

    def save_cache(self) -> None:
        self.cache_saves += 1

    def notify_watched_file_changes(self) -> None:
        pass

    def simulate_exit_leaving_processes(self) -> None:
        """Reports the server as no longer running while its process stays alive, like the children of an exited launcher."""
        self._running = False

    def stop(self, shutdown_timeout: float = 2.0) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=shutdown_timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._running = False


class _FakeLanguageServerFactory:
    """Creates fake language servers whose starts can be made to fail or to wait for a gate."""

    def __init__(self, spawn_process: bool = False) -> None:
        self.spawn_process = spawn_process
        self.failing: set[LanguageServerId] = set()
        self.failure_detail = ""
        self.failure: Exception | None = None
        self.gate: threading.Event | None = None
        self.start_gate: threading.Event | None = None
        self.start_began = threading.Event()
        self.starts: Counter[LanguageServerId] = Counter()
        self.created: list[_FakeLanguageServer] = []
        self.project_files: list[str] = []

    def create_language_server(self, ls_id: LanguageServerId) -> _FakeLanguageServer:
        self.starts[ls_id] += 1
        self.start_began.set()
        if self.gate is not None:
            self.gate.wait(timeout=10)
        if ls_id in self.failing:
            if self.failure is not None:
                raise self.failure
            raise RuntimeError(f"simulated: {ls_id.get_key()} cannot start{self.failure_detail}")
        ls = _FakeLanguageServer(ls_id, self.spawn_process, self.project_files)
        ls.start_gate = self.start_gate
        self.created.append(ls)
        return ls


@dataclass
class _FakeStat:
    st_mtime: float = 0.0


class _FakeDirEntry:
    def stat(self) -> _FakeStat:
        return _FakeStat()


@dataclass
class _FakeSourceFile:
    rel_path: str
    dir_entry: _FakeDirEntry = field(default_factory=_FakeDirEntry)


class _FakeProject:
    """A project with the given files, of which the given ones are ignored; files can be added later."""

    project_root = "/fake-project"

    def __init__(self, files: list[str], ignored: set[str] | None = None) -> None:
        self.files = files
        self._ignored = ignored or set()
        self.serena_config = SerenaConfig()
        self.project_config = ProjectConfig(project_name="fake-project")
        self.ls_file_system_sync_strategy = LanguageServerFileSystemSyncStrategy.FULL
        self.language_server_manager: LanguageServerManager | None = None

    def gather_source_files(self) -> list[_FakeSourceFile]:
        return [_FakeSourceFile(f) for f in self.files if f not in self._ignored]

    def is_ignored_path(self, path: str) -> bool:
        return path in self._ignored

    def get_language_server_manager_or_raise(self) -> LanguageServerManager:
        assert self.language_server_manager is not None
        return self.language_server_manager

    def ls_sync_file_system_changes(self) -> None:
        pass


def _project(
    factory: _FakeLanguageServerFactory,
    files: list[str] | None = None,
    ignored: set[str] | None = None,
    resolver: LanguageServerResolver | None = None,
    project_root: Path | None = None,
    idle_shutdown_timeout: float | None = None,
) -> _FakeProject:
    """
    :param project_root: the folder in which the project's directories exist on disk, for queries within a directory
    """
    resolver = resolver or LanguageServerResolver(LanguageServerRegistry.get_instance(), SerenaConfig())
    project = _FakeProject(files if files is not None else ["main.go", "flake.nix", "README.md", "app.py"], ignored)
    if project_root is not None:
        project.project_root = str(project_root)
        for rel_path in project.files:
            (project_root / rel_path).parent.mkdir(parents=True, exist_ok=True)
    factory.project_files = project.files
    project.language_server_manager = LanguageServerManager(resolver, factory, project, idle_shutdown_timeout)
    return project


def _manager(
    factory: _FakeLanguageServerFactory,
    files: list[str] | None = None,
    ignored: set[str] | None = None,
    resolver: LanguageServerResolver | None = None,
    idle_shutdown_timeout: float | None = None,
) -> LanguageServerManager:
    project = _project(factory, files, ignored, resolver, idle_shutdown_timeout=idle_shutdown_timeout)
    return project.get_language_server_manager_or_raise()


def _call_in_thread(fn) -> threading.Thread:
    thread = threading.Thread(target=fn, daemon=True)
    thread.start()
    return thread


def test_a_file_is_served_by_the_server_its_name_resolves_to() -> None:
    factory = _FakeLanguageServerFactory()
    manager = _manager(factory)

    assert manager.get_language_server("cmd/main.go").ls_id == LanguageServerId.GO
    assert manager.get_language_server("flake.nix").ls_id == LanguageServerId.NIX
    assert manager.get_language_server("cmd/other.go").ls_id == LanguageServerId.GO
    assert factory.starts == {LanguageServerId.GO: 1, LanguageServerId.NIX: 1}


def test_checking_whether_a_file_is_served_starts_no_server() -> None:
    factory = _FakeLanguageServerFactory()
    manager = _manager(factory)

    assert manager.has_suitable_ls_for_file("main.go")
    assert factory.starts == {}
    assert manager.get_active_language_server_ids() == []


@pytest.mark.parametrize("relative_path", ["README.md", "vendor/lib.go"])
def test_a_file_no_server_serves_is_rejected(relative_path: str) -> None:
    manager = _manager(_FakeLanguageServerFactory(), ignored={"vendor/lib.go"})

    assert not manager.has_suitable_ls_for_file(relative_path)
    with pytest.raises(NoLanguageServerForFile):
        manager.get_language_server(relative_path)


def test_callers_during_a_start_share_it_and_later_callers_reuse_it() -> None:
    factory = _FakeLanguageServerFactory()
    factory.gate = threading.Event()
    manager = _manager(factory)
    served: list[object] = []

    callers = [_call_in_thread(lambda: served.append(manager.get_language_server("main.go"))) for _ in range(2)]
    assert factory.start_began.wait(timeout=5)
    factory.gate.set()
    for caller in callers:
        caller.join(timeout=5)
    later = manager.get_language_server("main.go")

    assert served == [later, later]
    assert factory.starts == {LanguageServerId.GO: 1}


def test_a_start_outlives_a_tool_call_that_timed_out_and_the_next_call_reuses_it() -> None:
    factory = _FakeLanguageServerFactory()
    factory.gate = threading.Event()
    manager = _manager(factory)
    executor = TaskExecutor("test")
    with pytest.raises(concurrent.futures.TimeoutError):
        executor.execute_task(lambda: manager.get_language_server("main.go"), timeout=0.2)

    factory.gate.set()
    later = executor.execute_task(lambda: manager.get_language_server("main.go"), timeout=5)

    assert later.is_running()
    assert factory.starts == {LanguageServerId.GO: 1}


def test_a_failed_start_fails_only_its_own_language() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.GO}
    manager = _manager(factory)

    with pytest.raises(LanguageServerStartFailed, match="cannot start"):
        manager.get_language_server("main.go")

    assert manager.get_language_server("flake.nix").ls_id == LanguageServerId.NIX


def test_a_failed_start_is_retried_only_after_the_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LanguageServerManager, "_RETRY_DELAY", 0.3)
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.GO}
    manager = _manager(factory)
    with pytest.raises(LanguageServerStartFailed):
        manager.get_language_server("main.go")
    factory.failing = set()

    with pytest.raises(LanguageServerStartFailed, match="cannot start"):
        manager.get_language_server("main.go")
    assert factory.starts == {LanguageServerId.GO: 1}

    time.sleep(0.35)
    assert manager.get_language_server("main.go").ls_id == LanguageServerId.GO
    assert factory.starts == {LanguageServerId.GO: 2}


def test_a_restart_starts_a_failed_language_at_once() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.GO}
    manager = _manager(factory)
    with pytest.raises(LanguageServerStartFailed):
        manager.get_language_server("main.go")
    factory.failing = set()

    restarted = manager.restart_language_server(LanguageServerId.GO)

    assert manager.get_language_server("main.go") is restarted


def test_project_wide_queries_cover_every_language_with_a_file_and_skip_failed_ones() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    manager = _manager(factory, files=["main.go", "flake.nix", "README.md", "app.py"])

    project_language_servers = manager.get_project_language_servers()

    assert {ls.ls_id for ls in project_language_servers.servers} == {LanguageServerId.GO, LanguageServerId.NIX}
    assert [failure.ls_id for failure in project_language_servers.skipped] == [LanguageServerId.PYTHON]


@pytest.mark.parametrize("repeated", [False, True], ids=["failing start", "remembered failure"])
def test_a_project_wide_search_names_each_language_it_did_not_search_with_its_start_error(repeated: bool) -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "app.py"])
    retriever = LanguageServerSymbolRetriever(cast(Project, project))
    if repeated:
        retriever.find("main_fn")

    found = retriever.find("app_fn")
    with pytest.raises(ValueError) as not_found:
        retriever.find_unique("app_fn")

    assert list(found) == []
    for statement in (found.describe_skipped_languages(), str(not_found.value)):
        assert statement is not None
        assert "python failed to start: simulated: python cannot start" in statement
        assert "starts it again on the first call in" in statement


def test_a_search_result_that_skipped_a_language_survives_a_pickle_round_trip() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "app.py"])
    found = LanguageServerSymbolRetriever(cast(Project, project)).find("main_fn")

    restored = pickle.loads(pickle.dumps(found))

    assert [s.get_name_path() for s in restored] == [s.get_name_path() for s in found] == ["main_fn"]
    assert restored.describe_skipped_languages() == found.describe_skipped_languages()
    assert "simulated: python cannot start" in (restored.describe_skipped_languages() or "")


def test_the_diagnostics_of_a_symbol_found_project_wide_name_each_language_that_was_not_searched() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "app.py"])
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    agent.serena_config.default_max_tool_answer_chars = 10000

    rendered = LspApi(agent).get_diagnostics_for_symbol("main_fn").represent()

    assert "go warning in main.go" in rendered
    assert "python failed to start: simulated: python cannot start" in rendered


def _fail_request(request: str, error: Exception | None = None) -> Callable[[pytest.MonkeyPatch], None]:
    def raise_error(*args: object, **kwargs: object) -> Any:
        raise error or TimeoutError("Request timed out (timeout=1)")

    return lambda monkeypatch: monkeypatch.setattr(_FakeLanguageServer, request, raise_error)


def _break_symbol_bodies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes the body of every function symbol fail to be read, like a body whose range lies outside its file."""
    request_full_symbol_tree = _FakeLanguageServer.request_full_symbol_tree

    def raise_index_error() -> str:
        raise IndexError("line 7 is outside the file")

    def with_broken_bodies(self: _FakeLanguageServer, *args: Any, **kwargs: Any) -> list[dict]:
        file_symbols = request_full_symbol_tree(self, *args, **kwargs)
        for file_symbol in file_symbols:
            for function in file_symbol["children"]:
                function["body"] = SimpleNamespace(get_text=raise_index_error)
        return file_symbols

    monkeypatch.setattr(_FakeLanguageServer, "request_full_symbol_tree", with_broken_bodies)


@pytest.mark.parametrize(
    ("break_server", "query"),
    [
        (_fail_request("request_full_symbol_tree"), lambda api: api.find_symbol("main_fn")),
        (
            _fail_request("request_full_symbol_tree", OSError(2, "No such file or directory", "main.go")),
            lambda api: api.find_symbol("main_fn"),
        ),
        (None, lambda api: api.find_symbol("")),
        (_fail_request("request_hover"), lambda api: api.find_symbol("main_fn", include_info=True)),
        (_break_symbol_bodies, lambda api: api.find_symbol("main_fn", include_body=True).represent()),
        (_fail_request("request_text_document_diagnostics"), lambda api: api.get_diagnostics_for_symbol("main_fn")),
    ],
    ids=["symbol tree request", "file read", "name path matching", "info request", "body retrieval", "diagnostics request"],
)
def test_a_project_wide_query_that_fails_after_skipping_a_language_names_it_in_its_error(
    monkeypatch: pytest.MonkeyPatch,
    break_server: Callable[[pytest.MonkeyPatch], None] | None,
    query: Callable[[LspApi], object],
) -> None:
    if break_server is not None:
        break_server(monkeypatch)
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "app.py"])
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    agent.serena_config.default_max_tool_answer_chars = 10000

    with pytest.raises(Exception) as error:
        query(LspApi(agent))

    assert "python failed to start: simulated: python cannot start" in str(error.value)


def test_a_project_wide_query_whose_language_server_terminated_after_skipping_a_language_still_reports_the_termination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_terminated(*args: object, **kwargs: object) -> Any:
        raise SolidLSPException(
            "Error processing request workspace/symbol", cause=LanguageServerTerminatedException("terminated", LanguageServerId.GO)
        )

    monkeypatch.setattr(_FakeLanguageServer, "request_full_symbol_tree", raise_terminated)
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "app.py"])

    with pytest.raises(SolidLSPException) as error:
        LanguageServerSymbolRetriever(cast(Project, project)).find("main_fn")

    assert error.value.get_affected_language() == LanguageServerId.GO
    assert "python failed to start: simulated: python cannot start" in str(error.value)


def _diagnostics_of_an_edit(project: _FakeProject, relative_path: str, monkeypatch: pytest.MonkeyPatch, baseline_request: Any) -> str:
    """
    :param baseline_request: the implementation of the diagnostics request answering for the file before the edit
    :return: the result of an edit of the file that starts its language server, with the diagnostics it reports as new;
        after the edit, the server reports the file's one existing warning
    """
    after_edit_request = _FakeLanguageServer.request_text_document_diagnostics
    monkeypatch.setattr(_FakeLanguageServer, "request_text_document_diagnostics", baseline_request)
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    diagnostics_context = DiagnosticsContext(cast(SerenaAgent, agent), relative_path, enable=True, start_language_servers=True)
    monkeypatch.setattr(_FakeLanguageServer, "request_text_document_diagnostics", after_edit_request)
    return diagnostics_context.format_result("edited")


@pytest.mark.parametrize("baseline_unavailable_by", ["failed request", "no publication in time"])
def test_an_edit_without_diagnostics_from_before_it_reports_no_existing_diagnostic_as_new(
    monkeypatch: pytest.MonkeyPatch, baseline_unavailable_by: str
) -> None:
    def baseline_request(*args: object, **kwargs: object) -> list[dict]:
        if baseline_unavailable_by == "failed request":
            raise TimeoutError("Request timed out (timeout=1)")
        return []

    project = _project(_FakeLanguageServerFactory(), files=["main.go"])

    result = _diagnostics_of_an_edit(project, "main.go", monkeypatch, baseline_request)

    assert result == "edited"


def test_an_edit_of_a_file_published_as_clean_before_it_reports_a_diagnostic_as_new(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_FakeLanguageServer, "get_cached_published_text_document_diagnostics", lambda self, *args, **kwargs: [])
    project = _project(_FakeLanguageServerFactory(), files=["main.go"])

    result = _diagnostics_of_an_edit(project, "main.go", monkeypatch, _FakeLanguageServer.request_text_document_diagnostics)

    assert "go warning in main.go" in result


def test_a_skipped_language_is_named_with_the_reason_its_language_server_failed_a_request_while_starting() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    factory.failure = SolidLSPException(
        "Error processing request initialize with params:\n{'rootUri': 'file:///project'}",
        cause=RuntimeError("the language server process terminated unexpectedly"),
    )
    project = _project(factory, files=["main.go", "app.py"])

    found = LanguageServerSymbolRetriever(cast(Project, project)).find("main_fn")

    assert "python failed to start: the language server process terminated unexpectedly" in (found.describe_skipped_languages() or "")


def test_a_project_wide_search_with_too_many_matches_names_each_language_it_did_not_search() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "util.go", "app.py"])
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    agent.serena_config.default_max_tool_answer_chars = 10000

    with pytest.raises(ValueError) as too_many:
        LspApi(agent).find_symbol("_fn", substring_matching=True, max_matches=1)
    with pytest.raises(ValueError) as ambiguous:
        LanguageServerSymbolRetriever(cast(Project, project)).find_unique("_fn", substring_matching=True)

    for error in (too_many.value, ambiguous.value):
        assert "main_fn" in str(error)
        assert "python failed to start: simulated: python cannot start" in str(error)


def test_a_long_start_error_of_a_skipped_language_keeps_a_search_result_within_its_length_limit() -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    factory.failure_detail = " with params: " + "{'rootUri': 'file:///project'}, " * 100 + "\nTraceback:\n" + "  frame\n" * 100
    project = _project(factory, files=[f"module{i}.go" for i in range(30)] + ["app.py"])
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    agent.serena_config.default_max_tool_answer_chars = 10000

    for max_answer_chars in range(1000, 3000, 100):
        rendered = LspApi(agent).find_symbol("_fn", substring_matching=True, max_answer_chars=max_answer_chars).represent()

        assert len(rendered) <= max_answer_chars
        assert "python failed to start: simulated: python cannot start" in rendered
        assert "starts it again on the first call in" in rendered


@pytest.mark.parametrize(
    "failing", [{LanguageServerId.PYTHON}, {LanguageServerId.PYTHON, LanguageServerId.NIX}], ids=["one skipped", "two skipped"]
)
def test_a_search_result_that_skipped_languages_stays_within_a_small_length_limit_and_names_them(
    failing: set[LanguageServerId],
) -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = failing
    factory.failure_detail = " with params: " + "{'rootUri': 'file:///project'}, " * 100
    project = _project(factory, files=[f"module{i}.go" for i in range(30)] + ["app.py", "flake.nix"])
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    agent.serena_config.default_max_tool_answer_chars = 10000

    for max_answer_chars in range(1, 1000, 7):
        rendered = LspApi(agent).find_symbol("_fn", substring_matching=True, max_answer_chars=max_answer_chars).represent()

        assert len(rendered) <= max_answer_chars
        if max_answer_chars >= 200:
            for ls_id in failing:
                assert ls_id.get_key() in rendered


@pytest.mark.parametrize("max_answer_chars", [0, -5])
def test_a_search_result_rejects_a_length_limit_that_is_not_positive(max_answer_chars: int) -> None:
    factory = _FakeLanguageServerFactory()
    factory.failing = {LanguageServerId.PYTHON}
    project = _project(factory, files=["main.go", "app.py"])
    agent = MagicMock()
    agent.get_active_project_or_raise.return_value = project
    agent.serena_config.default_max_tool_answer_chars = 10000

    found = LspApi(agent).find_symbol("_fn", substring_matching=True, max_answer_chars=max_answer_chars)

    with pytest.raises(ValueError, match="max_answer_chars must be positive"):
        found.represent()


def test_project_wide_queries_cover_a_language_whose_first_file_was_created_after_the_last_poll() -> None:
    factory = _FakeLanguageServerFactory()
    project_files = ["main.go"]
    manager = _manager(factory, files=project_files)
    assert {ls.ls_id for ls in manager.get_project_language_servers().servers} == {LanguageServerId.GO}

    project_files.append("flake.nix")

    assert {ls.ls_id for ls in manager.get_project_language_servers().servers} == {LanguageServerId.GO, LanguageServerId.NIX}


class _GatedResolver(LanguageServerResolver):
    """A resolver whose next resolution, once armed, waits until it is released."""

    def __init__(self) -> None:
        super().__init__(LanguageServerRegistry.get_instance(), SerenaConfig())
        self.armed = False
        self.waiting = threading.Event()
        self.release = threading.Event()

    def resolve(self, relative_path: str) -> LanguageServerId | None:
        if self.armed:
            self.armed = False
            self.waiting.set()
            self.release.wait(timeout=5)
        return super().resolve(relative_path)


def test_a_language_found_by_a_poll_during_a_project_wide_query_is_covered_by_later_queries() -> None:
    resolver = _GatedResolver()
    factory = _FakeLanguageServerFactory()
    project_files = ["main.go"]
    manager = _manager(factory, files=project_files, resolver=resolver)
    resolver.armed = True
    query = _call_in_thread(lambda: list(manager.get_project_language_servers().servers))
    assert resolver.waiting.wait(timeout=5)

    project_files.append("flake.nix")
    manager.sync_file_system_changes()
    resolver.release.set()
    query.join(timeout=5)

    assert {ls.ls_id for ls in manager.get_project_language_servers().servers} == {LanguageServerId.GO, LanguageServerId.NIX}


@pytest.mark.parametrize("within_relative_path", [None, "web"])
def test_a_project_wide_query_takes_a_file_only_from_the_server_it_resolves_to(tmp_path: Path, within_relative_path: str | None) -> None:
    # the Vue server also accepts .ts files, which resolve to the TypeScript server
    factory = _FakeLanguageServerFactory()
    project = _project(factory, files=["web/greeting.ts", "web/App.vue"], project_root=tmp_path)
    retriever = LanguageServerSymbolRetriever(cast(Project, project))

    symbols = retriever.find("greeting_fn", within_relative_path=within_relative_path)

    assert {ls.ls_id for ls in factory.created} == {LanguageServerId.TYPESCRIPT, LanguageServerId.VUE}
    assert [symbol.relative_path for symbol in symbols] == ["web/greeting.ts"]


def test_a_query_within_a_directory_that_does_not_exist_or_is_ignored_fails(tmp_path: Path) -> None:
    factory = _FakeLanguageServerFactory()
    project = _project(factory, files=["cmd/main.go", "vendor/lib.go"], ignored={"vendor"}, project_root=tmp_path)
    retriever = LanguageServerSymbolRetriever(cast(Project, project))

    with pytest.raises(FileNotFoundError):
        retriever.find("main_fn", within_relative_path="missing")
    with pytest.raises(ValueError, match="ignored"):
        retriever.find("lib_fn", within_relative_path="vendor")


def test_a_query_within_a_directory_starts_only_the_languages_of_its_files() -> None:
    factory = _FakeLanguageServerFactory()
    manager = _manager(factory, files=["cmd/main.go", "flake.nix", "scripts/run.sh"])

    served = {ls.ls_id for ls in manager.get_project_language_servers("cmd/").servers}

    assert served == {LanguageServerId.GO}
    assert set(factory.starts) == {LanguageServerId.GO}


def _symbol_in(relative_path: str) -> LanguageServerSymbol:
    position = {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}
    symbol = {
        "name": "fn",
        "kind": SymbolKind.Function,
        "location": {"relativePath": relative_path, "range": position},
        "selectionRange": position,
        "children": [],
    }
    return LanguageServerSymbol(cast(UnifiedSymbolInformation, symbol))


def test_info_on_results_comes_from_the_server_that_returned_them() -> None:
    factory = _FakeLanguageServerFactory()
    project = _project(factory, files=["web/greeting.ts", "web/App.vue", "README.md"])
    retriever = LanguageServerSymbolRetriever(cast(Project, project))
    vue_server = retriever.get_language_server("web/App.vue")
    results = [_symbol_in("web/greeting.ts"), _symbol_in("vendor/README.md")]

    info = retriever.request_info_for_symbol_batch(results, vue_server)

    assert list(info.values()) == ["vue info on web/greeting.ts", "vue info on vendor/README.md"]
    assert set(factory.starts) == {LanguageServerId.VUE}


def test_info_on_results_whose_files_have_no_running_server_is_left_out_without_failing() -> None:
    factory = _FakeLanguageServerFactory()
    project = _project(factory, files=["main.go", "web/greeting.ts", "README.md"])
    retriever = LanguageServerSymbolRetriever(cast(Project, project))
    retriever.get_language_server("main.go")
    results = [_symbol_in("main.go"), _symbol_in("web/greeting.ts"), _symbol_in("README.md")]

    info = retriever.request_info_for_symbol_batch(results)

    assert list(info.values()) == ["go info on main.go", None, None]
    assert set(factory.starts) == {LanguageServerId.GO}


def test_a_start_in_progress_when_all_servers_stop_does_not_leave_its_server_running() -> None:
    factory = _FakeLanguageServerFactory()
    factory.gate = threading.Event()
    manager = _manager(factory)
    errors: list[Exception] = []

    def call() -> None:
        try:
            manager.get_language_server("main.go")
        except Exception as e:
            errors.append(e)

    caller = _call_in_thread(call)
    assert factory.start_began.wait(timeout=5)
    manager.shutdown()
    factory.gate.set()
    caller.join(timeout=5)

    assert len(errors) == 1
    assert not factory.created[0].is_running()


@pytest.fixture
def started_python_server() -> Iterator[tuple[LanguageServerManager, _FakeLanguageServerFactory]]:
    factory = _FakeLanguageServerFactory()
    manager = _manager(factory)
    manager.get_language_server("app.py")
    yield manager, factory


def test_cache_is_saved_at_most_once_per_interval_after_tool_calls(started_python_server) -> None:
    manager, factory = started_python_server

    for _ in range(3):
        manager.save_all_caches_if_due()

    assert factory.created[0].cache_saves == 1


def test_cache_is_saved_again_once_the_interval_has_passed(monkeypatch: pytest.MonkeyPatch, started_python_server) -> None:
    monkeypatch.setattr(LanguageServerManager, "_CACHE_SAVE_INTERVAL", 0.05)
    manager, factory = started_python_server
    manager.save_all_caches_if_due()

    time.sleep(0.1)
    manager.save_all_caches_if_due()

    assert factory.created[0].cache_saves == 2


def test_restart_saves_the_cache_of_the_replaced_server(started_python_server) -> None:
    manager, factory = started_python_server
    manager.save_all_caches_if_due()
    replaced_server = factory.created[0]
    replaced_server.stop()

    manager.restart_language_server(LanguageServerId.PYTHON)

    assert replaced_server.cache_saves == 2


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


@pytest.fixture
def idle_shutdown_manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[LanguageServerManager, _FakeLanguageServerFactory]]:
    """A manager with an idle shutdown timeout of 0.3 s whose Python server is running."""
    monkeypatch.setattr(LanguageServerManager, "_IDLE_CHECK_INTERVAL", 0.05)
    factory = _FakeLanguageServerFactory()
    manager = _manager(factory, idle_shutdown_timeout=0.3)
    manager.get_language_server("app.py")
    yield manager, factory
    manager.shutdown()


def test_idle_language_server_is_stopped_with_its_cache_saved_and_restarted_on_next_use(idle_shutdown_manager) -> None:
    manager, factory = idle_shutdown_manager
    idle_server = factory.created[0]

    assert _wait_until(lambda: not idle_server.is_running())
    assert idle_server.cache_saves == 1

    restarted = manager.get_language_server("app.py")
    assert restarted is not idle_server
    assert restarted.is_running()


@pytest.mark.parametrize("use", ["get_language_server", "get_running_language_server"])
def test_language_server_in_use_is_not_stopped(idle_shutdown_manager, use: str) -> None:
    manager, factory = idle_shutdown_manager

    for _ in range(20):
        getattr(manager, use)("app.py")
        time.sleep(0.05)

    assert len(factory.created) == 1
    assert factory.created[0].is_running()


def test_idle_time_of_a_language_server_used_while_in_use_counts_from_the_end_of_the_use(idle_shutdown_manager) -> None:
    manager, factory = idle_shutdown_manager

    with manager.in_use():
        manager.get_language_server("app.py")
        time.sleep(1.0)
    time.sleep(0.15)

    assert factory.created[0].is_running()
    assert _wait_until(lambda: not factory.created[0].is_running())


def test_saving_caches_does_not_restart_an_idle_stopped_language_server(idle_shutdown_manager) -> None:
    manager, factory = idle_shutdown_manager
    assert _wait_until(lambda: not factory.created[0].is_running())

    manager.save_all_caches()

    assert len(factory.created) == 1


@pytest.mark.python
class TestProjectLanguageServerIdleShutdown:
    """Tests for the idle shutdown timeout a project applies to its language servers (global setting and project override)."""

    @pytest.fixture(autouse=True)
    def _short_idle_check_interval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(LanguageServerManager, "_IDLE_CHECK_INTERVAL", 0.05)

    @staticmethod
    def _has_running_language_server(project: Project) -> bool:
        return next(project.get_language_server_manager_or_raise().iter_running_language_servers(), None) is not None

    @pytest.mark.parametrize(("global_minutes", "project_minutes"), [(0.01, None), (15, 0.01)])
    def test_idle_shutdown_after_configured_minutes(self, global_minutes: float, project_minutes: float | None) -> None:
        with project_context(LanguageServerId.PYTHON) as project:
            project.serena_config.ls_idle_shutdown_minutes = global_minutes
            project.project_config.ls_idle_shutdown_minutes = project_minutes
            manager = project.create_language_server_manager()

            # 0.01 minutes must allow at least 0.6 seconds of idle time after the last use
            manager.get_language_server("test_repo/models.py")
            start = time.monotonic()
            assert _wait_until(lambda: not self._has_running_language_server(project), timeout=30)
            assert time.monotonic() - start >= 0.6

    def test_project_timeout_of_zero_keeps_language_servers_running_despite_global_setting(self) -> None:
        with project_context(LanguageServerId.PYTHON) as project:
            project.serena_config.ls_idle_shutdown_minutes = 0.005
            project.project_config.ls_idle_shutdown_minutes = 0
            project.create_language_server_manager().get_language_server("test_repo/models.py")

            time.sleep(1.0)

            assert self._has_running_language_server(project)


@pytest.mark.parametrize("strategy", list(LanguageServerFileSystemSyncStrategy))
def test_project_wide_queries_cover_a_language_whose_first_file_serena_created(
    tmp_path: Path, strategy: LanguageServerFileSystemSyncStrategy
) -> None:
    (tmp_path / "main.go").write_text("package main\n")
    project = Project(
        project_root=str(tmp_path.resolve()),
        project_config=ProjectConfig(project_name="test", ls_file_system_sync_strategy=strategy.value),
        serena_config=SerenaConfig(),
    )
    factory = _FakeLanguageServerFactory()
    manager = LanguageServerManager(project.language_server_resolver, cast(Any, factory), project)
    assert [ls.ls_id for ls in manager.get_project_language_servers().servers] == [LanguageServerId.GO]

    (tmp_path / "app.py").write_text("")
    manager.send_project_file_events([LanguageServerFileChangeEvent("app.py", FileChangeType.Created)])

    assert [ls.ls_id for ls in manager.get_project_language_servers().servers] == [LanguageServerId.GO, LanguageServerId.PYTHON]


def test_file_system_sync_logs_elapsed_time(caplog: pytest.LogCaptureFixture) -> None:
    manager = _manager(_FakeLanguageServerFactory())

    with caplog.at_level(logging.INFO, logger="serena.ls_manager"):
        manager.sync_file_system_changes()

    assert any("synchronization" in message and "seconds" in message for message in caplog.messages)


@pytest.fixture
def _cleanup_leftover_pids():
    """Belt-and-braces: kill any spawned test subprocess still alive after the test body,
    so a regression in the fix under test cannot leak a real OS process past this test.
    """
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            psutil.Process(pid).kill()
        except psutil.NoSuchProcess:
            pass


@dataclass
class _ManagerWithExitedServer:
    """A manager whose single language server is no longer running but still has a live process."""

    manager: LanguageServerManager
    factory: _FakeLanguageServerFactory
    exited: _FakeLanguageServer
    exited_proc: subprocess.Popen


@pytest.fixture
def manager_with_exited_server(_cleanup_leftover_pids) -> _ManagerWithExitedServer:
    factory = _FakeLanguageServerFactory(spawn_process=True)
    manager = _manager(factory)
    exited = manager.get_language_server("app.py")
    assert isinstance(exited, _FakeLanguageServer) and exited.proc is not None
    _cleanup_leftover_pids.append(exited.proc.pid)
    exited.simulate_exit_leaving_processes()
    return _ManagerWithExitedServer(manager, factory, exited, exited.proc)


def test_a_server_that_exited_is_replaced_and_its_processes_released(manager_with_exited_server, _cleanup_leftover_pids):
    """A language server that is no longer running may still have processes alive (e.g. children of
    an exited launcher); replacing it must release them rather than leak them.
    """
    m = manager_with_exited_server

    replacement = m.manager.get_language_server("app.py")

    assert isinstance(replacement, _FakeLanguageServer) and replacement.proc is not None
    _cleanup_leftover_pids.append(replacement.proc.pid)
    assert replacement is not m.exited
    assert m.exited_proc.poll() is not None, "the previous instance's surviving process should be stopped"


def test_restart_stops_previous_instance_whose_processes_outlive_it(manager_with_exited_server, _cleanup_leftover_pids):
    m = manager_with_exited_server

    restarted = m.manager.restart_language_server(LanguageServerId.PYTHON)

    assert isinstance(restarted, _FakeLanguageServer) and restarted.proc is not None
    _cleanup_leftover_pids.append(restarted.proc.pid)
    assert restarted is not m.exited
    assert m.exited_proc.poll() is not None, "the previous instance's surviving process should be stopped"


def test_shutdown_releases_processes_of_exited_server_without_restarting_it(manager_with_exited_server):
    m = manager_with_exited_server

    m.manager.shutdown()

    assert m.factory.created == [m.exited], "an exited server should not be restarted only to be stopped"
    assert m.exited_proc.poll() is not None, "the exited server's surviving process should be stopped"


def test_stopping_all_servers_stops_a_server_whose_start_has_not_returned(_cleanup_leftover_pids) -> None:
    factory = _FakeLanguageServerFactory(spawn_process=True)
    factory.start_gate = threading.Event()
    manager = _manager(factory)
    errors: list[Exception] = []

    def call() -> None:
        try:
            manager.get_language_server("main.go")
        except Exception as e:
            errors.append(e)

    caller = _call_in_thread(call)
    assert factory.start_began.wait(timeout=5)
    for _ in range(50):
        if factory.created and factory.created[0].start_entered.is_set():
            break
        time.sleep(0.1)
    starting = factory.created[0]
    assert starting.proc is not None
    _cleanup_leftover_pids.append(starting.proc.pid)

    manager.shutdown()

    assert starting.proc.poll() is not None, "the process of a start that has not returned should be stopped"
    factory.start_gate.set()
    caller.join(timeout=5)
    assert len(errors) == 1


def test_a_start_that_fails_leaves_no_process(monkeypatch: pytest.MonkeyPatch, _cleanup_leftover_pids) -> None:
    factory = _FakeLanguageServerFactory(spawn_process=True)
    start = _FakeLanguageServer.start

    def fail_after_launch(self: _FakeLanguageServer) -> None:
        start(self)
        self.simulate_exit_leaving_processes()
        raise RuntimeError("simulated: the main process was not launched")

    monkeypatch.setattr(_FakeLanguageServer, "start", fail_after_launch)
    with pytest.raises(LanguageServerStartFailed):
        _manager(factory).get_language_server("main.go")

    (failed,) = factory.created
    assert failed.proc is not None
    _cleanup_leftover_pids.append(failed.proc.pid)
    assert failed.proc.poll() is not None


def test_a_start_that_fails_is_reported_even_if_the_cleanup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: _FakeLanguageServer, **kwargs: Any) -> None:
        raise OSError("simulated")

    monkeypatch.setattr(_FakeLanguageServer, "start", fail)
    monkeypatch.setattr(_FakeLanguageServer, "stop", fail)
    manager = _manager(_FakeLanguageServerFactory())
    errors: list[Exception] = []

    def call() -> None:
        try:
            manager.get_language_server("main.go")
        except Exception as e:
            errors.append(e)

    _call_in_thread(call).join(timeout=5)

    assert [type(e) for e in errors] == [LanguageServerStartFailed]


def test_a_server_created_after_all_servers_stopped_leaves_no_process(_cleanup_leftover_pids) -> None:
    factory = _FakeLanguageServerFactory(spawn_process=True)
    factory.gate = threading.Event()
    factory.start_gate = threading.Event()
    manager = _manager(factory)
    errors: list[Exception] = []

    def call() -> None:
        try:
            manager.get_language_server("main.go")
        except Exception as e:
            errors.append(e)

    caller = _call_in_thread(call)
    assert factory.start_began.wait(timeout=5)
    manager.shutdown()
    factory.gate.set()
    caller.join(timeout=5)
    created = factory.created[0]
    if created.proc is not None:
        _cleanup_leftover_pids.append(created.proc.pid)
    factory.start_gate.set()

    assert len(errors) == 1
    assert created.proc is None or created.proc.poll() is not None, "a server created after stopping should leave no process"
