# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from sensai.util.logging import LogTime

from serena.config.serena_config import LanguageServerFileSystemSyncStrategy, ProjectConfig, SerenaPaths
from serena.ls_resolver import LanguageServerResolver
from solidlsp import SolidLanguageServer
from solidlsp.ls_config import LanguageServerConfig, LanguageServerIdLike
from solidlsp.lsp_protocol_handler.lsp_types import DidChangeWatchedFilesParams, FileChangeType, FileEvent
from solidlsp.settings import SolidLSPSettings

if TYPE_CHECKING:
    from .project import Project

log = logging.getLogger(__name__)


class NoLanguageServerForFile(Exception):
    """
    Raised for a file that no language server serves: no registered language server accepts its name, or the project
    ignores it.
    """

    def __init__(self, relative_path: str):
        super().__init__(
            f"No language server serves {relative_path}: no language server supports its file type, or the project ignores it."
        )
        self.relative_path = relative_path


class LanguageServerStartFailed(Exception):
    """
    Raised for a file whose language server failed to start.
    """

    def __init__(self, ls_id: LanguageServerIdLike, cause: Exception, retry_in: float):
        """
        :param ls_id: the language server that failed to start
        :param cause: the error of the failed start
        :param retry_in: the time, in seconds, until a call starts the language server again
        """
        super().__init__(
            f"The language server {ls_id.get_key()} failed to start: {cause}\n"
            f"Serena starts it again on the first call in {retry_in:.0f} s, or at once when the language server is restarted."
        )
        self.ls_id = ls_id
        self.cause = cause
        self.retry_in = retry_in


@dataclass(frozen=True)
class SourceFileSnapshot:
    """
    The source files of a project found by one poll of the file system.
    """

    generation: int
    """
    the number of polls up to this one that found the source files for the first time or changed; snapshots of equal
    generation have equal files
    """
    relative_paths: tuple[str, ...]
    """
    the paths of the source files, relative to the project root
    """


@dataclass
class ProjectLanguageServers:
    """
    The language servers of a set of languages, such as the languages of a project or of a directory in it.
    """

    servers: list[SolidLanguageServer] = field(default_factory=list)
    """
    the running language servers
    """
    skipped: list[LanguageServerStartFailed] = field(default_factory=list)
    """
    the failed starts of the languages whose language servers are not running
    """


class LanguageServerFactory:
    def __init__(
        self,
        project_root: str,
        project_config: ProjectConfig,
        project_data_path: str,
        encoding: str,
        ignored_patterns: list[str],
        ls_timeout: float | None = None,
        ls_specific_settings: dict | None = None,
        trace_lsp_communication: bool = False,
        is_project_trusted: bool = True,
    ):
        self.project_root = project_root
        self.project_config = project_config
        self.project_data_path = project_data_path
        self.encoding = encoding
        self.ignored_patterns = ignored_patterns
        self.ls_timeout = ls_timeout
        self.ls_specific_settings = ls_specific_settings
        self.trace_lsp_communication = trace_lsp_communication
        self.is_project_trusted = is_project_trusted

    def create_language_server(self, ls_id: LanguageServerIdLike) -> SolidLanguageServer:
        ls_config = LanguageServerConfig(
            workspace_folders=self.project_config.ls_workspace_folders,
            additional_workspace_folders=self.project_config.ls_additional_workspace_folders,
            ls_id=ls_id,
            ignored_paths=self.ignored_patterns,
            trace_lsp_communication=self.trace_lsp_communication,
            encoding=self.encoding,
            is_project_trusted=self.is_project_trusted,
        )

        log.info(f"Creating language server instance for {self.project_root}, language={ls_id}.")
        return SolidLanguageServer.create(
            ls_config,
            self.project_root,
            timeout=self.ls_timeout,
            solidlsp_settings=SolidLSPSettings(
                solidlsp_dir=SerenaPaths().serena_user_home_dir,
                project_data_path=self.project_data_path,
                ls_specific_settings=self.ls_specific_settings or {},
            ),
        )


class LanguageServerManager:
    """
    Manages the language servers of a project. A file is served by the language server that the resolver chooses for its
    name, and that server is started the first time a file needs it.

    A failed start affects only its language. It is remembered, and calls for the language raise its error without a new
    start until `_RETRY_DELAY` seconds have passed; a restart starts the language server at once.
    """

    _CACHE_SAVE_INTERVAL = 30.0
    """
    the minimum time, in seconds, between two cache saves triggered by tool calls (see `save_all_caches_if_due`)
    """

    _RETRY_DELAY = 300.0
    """
    the time, in seconds, after a failed start during which calls for the language raise the start's error
    """

    _IDLE_CHECK_INTERVAL = 60.0
    """
    the time, in seconds, between two checks for language servers that have been idle for longer than the idle shutdown timeout
    """

    @dataclass(frozen=True)
    class _StartFailure:
        error: Exception
        monotonic_time: float

    @dataclass(frozen=True)
    class _ProjectLanguages:
        source_file_generation: int
        ls_ids: list[LanguageServerIdLike]

    def __init__(
        self,
        resolver: LanguageServerResolver,
        language_server_factory: LanguageServerFactory,
        project: "Project",
        idle_shutdown_timeout: float | None = None,
    ) -> None:
        """
        :param resolver: the resolver that chooses the language server for a file
        :param language_server_factory: the factory that creates the language servers
        :param project: the project the language servers serve
        :param idle_shutdown_timeout: the time, in seconds, after which a language server that has not been used is stopped
            (saving its cache); it is started again when a file next needs it. No server is stopped while the servers are
            marked as in use (see `in_use`). If None, language servers are never stopped for being idle.
        """
        self._resolver = resolver
        self._language_server_factory = language_server_factory
        self._project = project
        self._lock = threading.Lock()
        self._running: dict[LanguageServerIdLike, SolidLanguageServer] = {}
        self._failed: dict[LanguageServerIdLike, LanguageServerManager._StartFailure] = {}
        self._starting: dict[LanguageServerIdLike, Future[SolidLanguageServer]] = {}
        self._starting_instances: dict[LanguageServerIdLike, SolidLanguageServer] = {}
        """
        the created language servers whose start has not returned yet
        """
        self._project_languages: LanguageServerManager._ProjectLanguages | None = None
        self._is_stopped = False
        self._last_cache_save_time: float | None = None
        self._file_change_notifier = LanguageServerFileChangeNotifier(project, self)

        self._idle_shutdown_timeout = idle_shutdown_timeout
        self._last_usage_times: dict[LanguageServerIdLike, float] = {}
        self._num_uses_in_progress = 0
        self._idle_checks_ended = threading.Event()
        if idle_shutdown_timeout is not None:
            threading.Thread(target=self._stop_idle_language_servers_periodically, name="LSIdleShutdown", daemon=True).start()

    def _resolve(self, relative_path: str) -> LanguageServerIdLike | None:
        if self._project.is_ignored_path(relative_path):
            return None
        return self._resolver.resolve(relative_path)

    def has_suitable_ls_for_file(self, relative_file_path: str) -> bool:
        """
        :param relative_file_path: the path of a file, relative to the project root
        :return: whether a language server serves the file; the language server is not started
        """
        return self._resolve(relative_file_path) is not None

    def get_language_server(self, relative_path: str) -> SolidLanguageServer:
        """
        :param relative_path: the path of a file, relative to the project root
        :return: the running language server that serves the file, started if it is not running
        :raises NoLanguageServerForFile: if no language server serves the file
        :raises LanguageServerStartFailed: if the language server fails to start, or failed less than `_RETRY_DELAY` seconds ago
        """
        ls_id = self._resolve(relative_path)
        if ls_id is None:
            raise NoLanguageServerForFile(relative_path)
        return self._request_start(ls_id).result()

    def get_running_language_server(self, relative_path: str) -> SolidLanguageServer | None:
        """
        :param relative_path: the path of a file, relative to the project root
        :return: the language server that serves the file if it is running, None otherwise; none is started
        """
        ls_id = self._resolve(relative_path)
        if ls_id is None:
            return None
        with self._lock:
            ls = self._running.get(ls_id)
            if ls is None or not ls.is_running():
                return None
            self._last_usage_times[ls_id] = time.monotonic()
            return ls

    @contextmanager
    def in_use(self) -> Iterator[None]:
        """
        Marks the managed language servers as in use for the duration of the context, during which none of them
        is stopped for being idle (e.g. while a tool is being executed). The servers used within the context are
        considered last used when it ends.
        """
        with self._lock:
            self._num_uses_in_progress += 1
            start_time = time.monotonic()
        try:
            yield
        finally:
            with self._lock:
                self._num_uses_in_progress -= 1
                end_time = time.monotonic()
                for ls_id, last_usage_time in self._last_usage_times.items():
                    if last_usage_time >= start_time:
                        self._last_usage_times[ls_id] = end_time

    def _stop_idle_language_servers_periodically(self) -> None:
        assert self._idle_shutdown_timeout is not None
        while not self._idle_checks_ended.wait(self._IDLE_CHECK_INTERVAL):
            with self._lock:
                if self._num_uses_in_progress > 0:
                    continue
                for ls_id, ls in self._running.items():
                    if ls.is_running() and time.monotonic() - self._last_usage_times[ls_id] > self._idle_shutdown_timeout:
                        log.info(f"Language server for language {ls_id} has been idle for more than {self._idle_shutdown_timeout} s")
                        self._stop_language_server(ls, save_cache=True)

    def _request_start(self, ls_id: LanguageServerIdLike) -> "Future[SolidLanguageServer]":
        """
        :return: a future of the running language server for the given language: the running server, the start in
            progress, or a new start
        :raises LanguageServerStartFailed: if the language server failed to start less than `_RETRY_DELAY` seconds ago
        """
        with self._lock:
            if self._is_stopped:
                raise RuntimeError("The language server manager was stopped")

            # the running server, or the start in progress
            ls = self._running.get(ls_id)
            if ls is not None and ls.is_running():
                self._last_usage_times[ls_id] = time.monotonic()
                running: Future[SolidLanguageServer] = Future()
                running.set_result(ls)
                return running
            starting = self._starting.get(ls_id)
            if starting is not None:
                return starting

            # the remembered failure of a recent start
            failure = self._failed.get(ls_id)
            if failure is not None:
                retry_in = failure.monotonic_time + self._RETRY_DELAY - time.monotonic()
                if retry_in > 0:
                    raise LanguageServerStartFailed(ls_id, failure.error, retry_in)

            if ls is not None:
                log.info(f"Language server for language {ls_id.get_key()} is not running; restarting ...")
            return self._start(ls_id, replaced=self._running.pop(ls_id, None))

    def _start(self, ls_id: LanguageServerIdLike, replaced: SolidLanguageServer | None) -> "Future[SolidLanguageServer]":
        """
        Starts the language server for the given language in a thread of its own, such that a start outlives a caller
        that stops waiting for it. Must be called with the lock held.

        :param ls_id: the language server to start
        :param replaced: the previous instance of the language server, which is stopped first after its cache is saved
        :return: the future of the started language server
        """
        future: Future[SolidLanguageServer] = Future()
        self._starting[ls_id] = future

        def start() -> None:
            ls: SolidLanguageServer | None = None
            try:
                if replaced is not None:
                    # keep the cache entries of the replaced server, which the new server loads from disk
                    replaced.save_cache()
                    self._stop_language_server(replaced)
                with LogTime(f"Language server startup (ls_id={ls_id.get_key()})", logger=log):
                    ls = self._language_server_factory.create_language_server(ls_id)
                    with self._lock:
                        is_stopped = self._is_stopped
                        if not is_stopped:
                            self._starting_instances[ls_id] = ls
                    if not is_stopped:
                        ls.start()
                        if not ls.is_running():
                            raise RuntimeError(f"Failed to start the language server {ls_id.get_key()}")
            except Exception as e:
                log.error(f"Error starting language server {ls_id.get_key()}: {e}", exc_info=e)
                if ls is not None:
                    # the processes that it started beside its own, such as the companion of a Vue server
                    try:
                        self._stop_language_server(ls)
                    except Exception as stop_error:
                        log.error(f"Error stopping language server {ls_id.get_key()} after its failed start", exc_info=stop_error)
                with self._lock:
                    self._failed[ls_id] = self._StartFailure(e, time.monotonic())
                    del self._starting[ls_id]
                    self._starting_instances.pop(ls_id, None)
                future.set_exception(LanguageServerStartFailed(ls_id, e, self._RETRY_DELAY))
                return

            with self._lock:
                del self._starting[ls_id]
                self._starting_instances.pop(ls_id, None)
                is_stopped = self._is_stopped
                if not is_stopped:
                    self._running[ls_id] = ls
                    self._last_usage_times[ls_id] = time.monotonic()
                    self._failed.pop(ls_id, None)
            if is_stopped:
                self._stop_language_server(ls)
                future.set_exception(RuntimeError("The language server manager was stopped"))
            else:
                future.set_result(ls)

        threading.Thread(target=start, name="StartLS:" + ls_id.get_key(), daemon=True).start()
        return future

    def restart_language_server(self, ls_id: LanguageServerIdLike) -> SolidLanguageServer:
        """
        Starts the language server for the given language anew, also after a failed start. A running instance is stopped
        first, releasing any processes it left behind; a start in progress is awaited instead.

        :param ls_id: the language server identifier
        :return: the newly started language server
        :raises LanguageServerStartFailed: if the language server fails to start
        """
        with self._lock:
            if self._is_stopped:
                raise RuntimeError("The language server manager was stopped")
            self._failed.pop(ls_id, None)
            future = self._starting.get(ls_id)
            if future is None:
                future = self._start(ls_id, replaced=self._running.pop(ls_id, None))
        return future.result()

    def get_requested_language_ids(self) -> list[LanguageServerIdLike]:
        """
        :return: the languages whose language servers are running, starting, or failed to start
        """
        with self._lock:
            ls_ids = {*self._running, *self._starting, *self._failed}
        return sorted(ls_ids, key=lambda ls_id: ls_id.get_key())

    def start_language_servers(self, ls_ids: Iterable[LanguageServerIdLike]) -> ProjectLanguageServers:
        """
        Starts the language servers of the given languages that are not running (concurrently), and waits for them.

        :param ls_ids: the languages
        :return: the running language servers, and the failed starts of the languages whose servers are not running
        """
        result = ProjectLanguageServers()
        starts: list[Future[SolidLanguageServer]] = []
        for ls_id in ls_ids:
            try:
                starts.append(self._request_start(ls_id))
            except LanguageServerStartFailed as e:
                result.skipped.append(e)
        for start in starts:
            try:
                result.servers.append(start.result())
            except LanguageServerStartFailed as e:
                result.skipped.append(e)
        return result

    def _get_project_languages(self, within_relative_path: str | None = None) -> list[LanguageServerIdLike]:
        """
        :param within_relative_path: a directory, relative to the project root, to which to restrict the languages; the
            whole project if None
        :return: the languages that serve a source file found by the last poll; for the whole project, computed once
            per generation of the source files
        """
        snapshot = self._file_change_notifier.get_source_file_snapshot()

        # the languages of a directory
        directory = os.path.normpath(within_relative_path) if within_relative_path else os.curdir
        if directory != os.curdir:
            prefix = directory + os.sep
            return self._resolve_languages([p for p in snapshot.relative_paths if p.startswith(prefix)])

        # the languages of the whole project
        with self._lock:
            cached = self._project_languages
        if cached is not None and cached.source_file_generation == snapshot.generation:
            return cached.ls_ids
        languages = self._ProjectLanguages(snapshot.generation, self._resolve_languages(snapshot.relative_paths))
        # a computation from an older snapshot must not replace one from a newer snapshot
        with self._lock:
            if self._project_languages is None or self._project_languages.source_file_generation < languages.source_file_generation:
                self._project_languages = languages
        return languages.ls_ids

    def _resolve_languages(self, relative_paths: Iterable[str]) -> list[LanguageServerIdLike]:
        ls_ids = {ls_id for rel_path in relative_paths if (ls_id := self._resolver.resolve(rel_path)) is not None}
        return sorted(ls_ids, key=lambda ls_id: ls_id.get_key())

    def get_project_language_servers(self, within_relative_path: str | None = None) -> ProjectLanguageServers:
        """
        Gets the language servers of all languages that serve a file of the project, or of a directory in it, starting
        the ones that are not running (concurrently). The file system is polled first, such that files created since
        the last poll count.

        :param within_relative_path: a directory, relative to the project root, whose files determine the languages;
            the whole project if None
        :return: the running language servers, and the failed starts of the languages whose servers are not running
        """
        self.sync_file_system_changes()
        result = self.start_language_servers(self._get_project_languages(within_relative_path))
        for failure in result.skipped:
            log.warning(f"Skipping language {failure.ls_id.get_key()} in a project-wide query: {failure}")
        return result

    def is_served_by(self, relative_path: str, ls_id: LanguageServerIdLike) -> bool:
        """
        :param relative_path: the path of a file, relative to the project root
        :param ls_id: a language server
        :return: whether the file's name resolves to the given language server; the language server is not started
        """
        return self._resolver.resolve(relative_path) == ls_id

    def iter_running_language_servers(self) -> Iterator[SolidLanguageServer]:
        """
        Iterates over the language servers that are running; none is started.
        """
        with self._lock:
            servers = list(self._running.values())
        for ls in servers:
            if ls.is_running():
                yield ls

    def get_active_language_server_ids(self) -> list[LanguageServerIdLike]:
        """
        :return: the languages whose language servers are running
        """
        return [ls.ls_id for ls in self.iter_running_language_servers()]

    @staticmethod
    def _stop_language_server(ls: SolidLanguageServer, save_cache: bool = False, timeout: float = 2.0) -> None:
        if save_cache and ls.is_running():
            ls.save_cache()
        log.info(f"Stopping language server for language {ls.ls_id} ...")
        ls.stop(shutdown_timeout=timeout)

    def shutdown(self, save_cache: bool = False, timeout: float = 2.0) -> None:
        """
        Shuts down this manager, which must not be used again afterwards.

        Stops all language servers, including the ones that exited but may have left processes behind and the ones
        whose start is still in progress, which may never return; a start in progress stops its server once started, and
        a server it creates only afterwards is never started.

        :param save_cache: whether to save the cache before stopping
        :param timeout: timeout for shutdown of each language server
        """
        self._idle_checks_ended.set()
        with self._lock:
            self._is_stopped = True
            servers = list(self._running.values())
            self._running.clear()
            starting_servers = list(self._starting_instances.values())
        for ls in servers:
            self._stop_language_server(ls, save_cache=save_cache, timeout=timeout)
        for ls in starting_servers:
            self._stop_language_server(ls, timeout=timeout)

    def save_all_caches(self) -> None:
        """
        Saves the caches of all running language servers.
        """
        for ls in self.iter_running_language_servers():
            ls.save_cache()
        self._last_cache_save_time = time.monotonic()

    def save_all_caches_if_due(self) -> None:
        """
        Saves the caches of all running language servers unless they were saved less than `_CACHE_SAVE_INTERVAL`
        seconds ago, such that frequent tool calls do not rewrite large caches every time.
        Changes not saved yet are saved when the language servers are stopped or restarted.
        """
        if self._last_cache_save_time is not None and time.monotonic() - self._last_cache_save_time < self._CACHE_SAVE_INTERVAL:
            return
        self.save_all_caches()

    def sync_file_system_changes(self) -> int:
        """
        Polls the file system for changes to source files and notifies the running language servers of any changes
        (particularly changes that happened outside of Serena's own file tools, which are not covered by
        the notifications sent by those tools/CodeEditor).

        :return: the number of individual file change events detected (0 if nothing changed).
        """
        with LogTime("File system synchronization", logger=log):
            return self._file_change_notifier.poll_and_notify()

    def send_project_file_events(self, events: list["LanguageServerFileChangeEvent"]) -> None:
        """
        Notifies the running language servers of the given events, which are assumed to have happened in the project.

        :param events: the file change events to send
        """
        self._file_change_notifier.notify_external_events(events)


@dataclass
class LanguageServerFileChangeEvent:
    """
    Represents a file-related event that occurred in the project and should be sent to the language servers.
    """

    relative_path: str
    """
    the relative path within the project that changed
    """
    change_type: FileChangeType


class LanguageServerFileChangeNotifier:
    """
    Detects changes to source files on disk and notifies language servers of those changes.
    """

    def __init__(self, project: "Project", language_server_manager: LanguageServerManager, initial_poll: bool = True) -> None:
        self._project = project
        self._language_server_manager = language_server_manager
        if project.ls_file_system_sync_strategy == LanguageServerFileSystemSyncStrategy.FULL:
            self._event_detector: LanguageServerFileChangeEventDetector = LanguageServerFileChangeEventDetectorFullTraversal(project)
        elif project.ls_file_system_sync_strategy == LanguageServerFileSystemSyncStrategy.NONE:
            self._event_detector = LanguageServerFileChangeEventDetectorNone(project)
        else:
            raise ValueError(f"Unsupported language-server file-system synchronization strategy: {project.ls_file_system_sync_strategy}")

        if initial_poll:
            # initialize change detection; full synchronization establishes its baseline on the first call
            with LogTime("Initialising file change notifier"):
                self.poll_and_notify()

    def get_source_file_snapshot(self) -> SourceFileSnapshot:
        """
        :return: the source files of the project, as far as change detection knows them
        """
        return self._event_detector.get_source_file_snapshot()

    def poll_and_notify(self) -> int:
        """
        Detects source files that were changed, created or deleted on disk since the last call
        and notifies every running language server of the respective events.

        This exists because Serena's own file and symbol tools notify the language server inline
        (via didOpen/didChange/didClose) when they edit a file, but edits made through any other
        channel (another editor, a second agent, a git checkout, a build step) are otherwise
        invisible to a warm language server, causing symbolic queries to answer from a stale index.

        :return: the number of change events sent for source files (0 if nothing changed, if no language server is
            running yet, or while full synchronization establishes its baseline).
        """
        self._notify_watched_file_changes()
        events = self._event_detector.detect_events()
        if not events:
            return 0
        else:
            self._notify(events)
            return len(events)

    def _notify_watched_file_changes(self) -> None:
        """
        Notifies each language server of the changes to further files that it asked to watch. This must precede the notification
        of new source files, as the build configuration can decide how a language server treats them.
        """
        for ls in self._language_server_manager.iter_running_language_servers():
            ls.notify_watched_file_changes()

    def notify_external_events(self, events: list[LanguageServerFileChangeEvent]) -> None:
        """
        Notifies the language servers of any file changes that were explicitly reported externally, i.e. outside of the
        instance's own event detection.
        """
        self._event_detector.register_external_events(events)
        self._notify_watched_file_changes()
        self._notify(events)

    def _notify(self, events: list[LanguageServerFileChangeEvent]) -> None:
        # create parameters for the didChangeWatchedFiles notification
        changes: list[FileEvent] = [
            {"uri": Path(self._project.project_root, e.relative_path).resolve().as_uri(), "type": e.change_type} for e in events
        ]
        params: DidChangeWatchedFilesParams = {"changes": changes}

        # determine paths of newly created files
        created_paths = [e.relative_path for e in events if e.change_type == FileChangeType.Created]

        # notify all language servers of the changes
        for ls in self._language_server_manager.iter_running_language_servers():
            # send the didChangeWatchedFiles notification to the language server
            try:
                ls.server.notify.did_change_watched_files(params)
            except Exception as e:
                log.error("Failed to notify language server of watched file changes", exc_info=e)

            # A didChangeWatchedFiles(Created) notification alone is not enough for every backend
            # (observed with pyright) to fold a brand-new file into its cross-file reference graph;
            # an open/close cycle forces the parse+bind that Serena's own file tools trigger via
            # SolidLanguageServer.open_file().
            relevant_created_paths = [
                rel_path for rel_path in created_paths if not ls.is_ignored_path(rel_path, ignore_unsupported_files=True)
            ]
            if relevant_created_paths:
                try:
                    ls.notify_files_created(relevant_created_paths)
                except Exception as e:
                    log.error("Failed to notify language server of newly created files", exc_info=e)
            for rel_path in relevant_created_paths:
                try:
                    with ls.open_file(rel_path):
                        pass
                except Exception as e:
                    log.error(f"Failed to refresh newly created file {rel_path!r} in language server", exc_info=e)


class LanguageServerFileChangeEventDetector(ABC):
    """Detects source-file changes made outside Serena."""

    @abstractmethod
    def detect_events(self) -> list[LanguageServerFileChangeEvent]:
        """
        Detects file changes since the previous call.

        :return: list of events
        """

    @abstractmethod
    def register_external_events(self, events: list[LanguageServerFileChangeEvent]) -> None:
        """
        Registers file changes that were reported externally, i.e. outside of the instance's own event detection,
        adapting the internal state of the detector accordingly.

        :param events: the file change events to register
        """

    @abstractmethod
    def get_source_file_snapshot(self) -> SourceFileSnapshot:
        """
        :return: the source files of the project according to the detector's state, which includes registered external
            events; files are searched for only if the detector does not know any yet
        """


class LanguageServerFileChangeEventDetectorFullTraversal(LanguageServerFileChangeEventDetector):
    """
    Detects source file changes by comparing full file system snapshots.

    The snapshots contain exactly the files returned by the project's source file discovery.
    """

    def __init__(self, project: "Project") -> None:
        self._project = project
        self._last_seen_mtimes: dict[str, float] | None = None
        self._generation = 0
        self._lock = threading.Lock()

    def detect_events(self) -> list[LanguageServerFileChangeEvent]:
        # gather the current source-file snapshot
        current: dict[str, float] = {}
        for source_file in self._project.gather_source_files():
            try:
                stat = source_file.dir_entry.stat()
                current[source_file.rel_path] = stat.st_mtime
            except OSError:
                continue

        # read, compare and replace snapshots under the lock only
        with self._lock:
            previous = self._last_seen_mtimes
            self._last_seen_mtimes = current

            if previous is None:
                self._generation += 1
                return []

            events: list[LanguageServerFileChangeEvent] = []
            for rel_path, mtime in current.items():
                prev_mtime = previous.get(rel_path)
                if prev_mtime is None:
                    events.append(LanguageServerFileChangeEvent(rel_path, FileChangeType.Created))
                elif mtime != prev_mtime:  # an earlier time is that of an older version put back
                    events.append(LanguageServerFileChangeEvent(rel_path, FileChangeType.Changed))
            events.extend(
                LanguageServerFileChangeEvent(rel_path, FileChangeType.Deleted) for rel_path in previous if rel_path not in current
            )
            if events:
                self._generation += 1

        return events

    def register_external_events(self, events: list[LanguageServerFileChangeEvent]) -> None:
        with self._lock:
            if self._last_seen_mtimes is None:
                return
            for event in events:
                try:
                    relative_path = self._project.normalise_relative_path(event.relative_path)
                    if event.change_type == FileChangeType.Created or event.change_type == FileChangeType.Changed:
                        if self._project.is_ignored_path(relative_path, ignore_non_source_files=True, is_file=True):
                            continue
                        stat = os.stat(os.path.join(self._project.project_root, relative_path))
                        self._last_seen_mtimes[relative_path] = stat.st_mtime
                    elif event.change_type == FileChangeType.Deleted:
                        self._last_seen_mtimes.pop(relative_path, None)
                except Exception as e:
                    log.warning(f"Failed to register external file change event for {event.relative_path}: {e}", exc_info=e)
            self._generation += 1

    def get_source_file_snapshot(self) -> SourceFileSnapshot:
        if self._last_seen_mtimes is None:
            self.detect_events()
        with self._lock:
            return SourceFileSnapshot(self._generation, tuple(self._last_seen_mtimes or {}))


class LanguageServerFileChangeEventDetectorNone(LanguageServerFileChangeEventDetector):
    """
    A detector which does not detect any changes. The source files it reports are the ones that exist when they are first
    asked for, updated only by registered external events.
    """

    def __init__(self, project: "Project") -> None:
        self._source_files = LanguageServerFileChangeEventDetectorFullTraversal(project)

    def detect_events(self) -> list[LanguageServerFileChangeEvent]:
        return []

    def register_external_events(self, events: list[LanguageServerFileChangeEvent]) -> None:
        self._source_files.register_external_events(events)

    def get_source_file_snapshot(self) -> SourceFileSnapshot:
        return self._source_files.get_source_file_snapshot()
