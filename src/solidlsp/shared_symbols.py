# SPDX-License-Identifier: MIT
"""
A store of language servers' answers that all checkouts of a repository share, so that the files of a new worktree or clone need
no new analysis if the same contents were analysed in another one.
"""

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from overrides import override

from solidlsp.haskell_configuration import HaskellConfiguration, UnsupportedConfigurationError, has_only_harmless_pragmas

log = logging.getLogger(__name__)


class SharedSymbolStore:
    """
    The database of the shared answers, one per user. Any error of the database switches the store off for this process: it only
    saves time, so a call never fails because of it.
    """

    _MAX_UNUSED_DAYS = 60
    _LOCK_TIMEOUT = 1.0
    _MAX_LOCK_TIMEOUTS = 2
    _SCHEMA = """
        CREATE TABLE IF NOT EXISTS context (id INTEGER PRIMARY KEY, digest BLOB NOT NULL UNIQUE, description TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS entry (
            context_id INTEGER NOT NULL REFERENCES context(id),
            path TEXT NOT NULL,
            content BLOB NOT NULL,
            symbols BLOB NOT NULL,
            last_used INTEGER NOT NULL,
            UNIQUE (context_id, path, content)
        );
        CREATE INDEX IF NOT EXISTS entry_last_used ON entry(last_used);
    """

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path
        self._connection: sqlite3.Connection | None = None
        self._is_usable = True
        self._num_lock_timeouts = 0
        self._has_removed_unused_entries = False
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> int:
        return int(time.time() // 86400)

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            # create the file for this user only; the database's side files take its permissions
            self._database_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.close(os.open(self._database_path, os.O_CREAT | os.O_RDWR, 0o600))

            connection = sqlite3.connect(self._database_path, timeout=self._LOCK_TIMEOUT, check_same_thread=False)
            try:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = NORMAL")
                connection.executescript(self._SCHEMA)
            except sqlite3.Error:
                connection.close()
                raise
            self._connection = connection
        return self._connection

    def _run(self, operation: Callable[[sqlite3.Connection], Any]) -> Any:
        """
        :return: the result of the operation; None if the store is switched off or in use by another process for too long
        """
        with self._lock:
            if not self._is_usable:
                return None
            try:
                return operation(self._connect())
            except (sqlite3.Error, OSError) as e:
                if isinstance(e, sqlite3.OperationalError) and e.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                    self._num_lock_timeouts += 1
                    if self._num_lock_timeouts < self._MAX_LOCK_TIMEOUTS:
                        log.info("The store of shared symbols is in use by another process: %s", e)
                        return None
                log.warning("The store of shared symbols is not used any more: %s", self._database_path, exc_info=e)
                self._is_usable = False
                return None

    def get(self, context: bytes, path: str, content: bytes) -> tuple[bytes, bool] | None:
        """
        :return: the stored answer and whether it was used today before; None if there is none
        """

        def select(connection: sqlite3.Connection) -> tuple[bytes, bool] | None:
            row = connection.execute(
                "SELECT symbols, last_used FROM entry JOIN context ON context.id = context_id WHERE digest = ? AND path = ? AND content = ?",
                (context, path, content),
            ).fetchone()
            return None if row is None else (row[0], row[1] >= self._today())

        return self._run(select)

    def write(self, context: bytes, description: str, answers: dict[tuple[str, bytes], bytes], used: set[tuple[str, bytes]]) -> None:
        """
        :param context: identifies the context of the answers
        :param description: describes the context for a person who inspects the database
        :param answers: maps path and content to the answers to be added
        :param used: the path and content of entries that were used
        """

        def insert(connection: sqlite3.Connection) -> None:
            with connection:
                if not self._has_removed_unused_entries:
                    connection.execute("DELETE FROM entry WHERE last_used < ?", (self._today() - self._MAX_UNUSED_DAYS,))
                    connection.execute("DELETE FROM context WHERE id NOT IN (SELECT context_id FROM entry)")
                connection.execute("INSERT OR IGNORE INTO context (digest, description) VALUES (?, ?)", (context, description))
                (context_id,) = connection.execute("SELECT id FROM context WHERE digest = ?", (context,)).fetchone()
                connection.executemany(
                    "INSERT OR REPLACE INTO entry (context_id, path, content, symbols, last_used) VALUES (?, ?, ?, ?, ?)",
                    [(context_id, path, content, symbols, self._today()) for (path, content), symbols in answers.items()],
                )
                connection.executemany(
                    "UPDATE entry SET last_used = ? WHERE context_id = ? AND path = ? AND content = ?",
                    [(self._today(), context_id, path, content) for path, content in used],
                )
            self._has_removed_unused_entries = True

        self._run(insert)

    def close(self) -> None:
        with self._lock:
            self._is_usable = False
            if self._connection is not None:
                self._connection.close()
                self._connection = None


@dataclass(frozen=True)
class AnswerDependencies:
    """
    On what a server's answer for a file depends besides the file's path and contents and the server
    """

    options: tuple[str, ...] = ()
    configuration_paths: tuple[Path, ...] = ()
    """
    the files from which the options were read, and the folders in which an added or removed file could change them
    """


class SharedSymbols(ABC):
    """
    The shared answers of one running language server. They only save time, so an error switches them off instead of failing a call.
    """

    _FORMAT_VERSION = 1
    _CLOCK_TOLERANCE_NS = 10**9
    _IMMUTABLE_FOLDER = "/nix/store/"
    """
    the folder in which a path stands for fixed contents, so that an executable's path identifies the server; servers do not
    report a usable version
    """

    def __init__(
        self,
        project_root: Path,
        database_path: Path,
        answer_version: Hashable,
        get_executable: Callable[[], str | None],
        server_start_time_ns: int,
    ) -> None:
        """
        :param answer_version: identifies the form of the answers and the settings of the server that affect them
        :param get_executable: returns the executable of the server's process
        """
        self._project_root = project_root
        self._real_project_root = os.path.realpath(project_root)
        self._store = SharedSymbolStore(database_path)
        self._answer_version = answer_version
        self._get_executable = get_executable
        self._server_start_time_ns = server_start_time_ns
        self._executable: str | None = None
        self._is_executable_known = False
        self._pending: dict[str, tuple[dict[tuple[str, bytes], bytes], set[tuple[str, bytes]]]] = {}
        self._pending_lock = threading.Lock()
        self._is_usable = True

    @contextmanager
    def _switching_off_on_error(self) -> Iterator[None]:
        try:
            yield
        except Exception as e:
            log.warning("Symbols are not shared any more for %s", self._project_root, exc_info=e)
            self._is_usable = False

    @property
    @abstractmethod
    def _language(self) -> str:
        """
        The name of the language, for the entries' keys
        """

    @property
    @abstractmethod
    def _file_suffix(self) -> str:
        """
        The suffix of the files whose symbols are shared
        """

    @property
    @abstractmethod
    def _executable_name_pattern(self) -> re.Pattern[str]:
        """
        Matches the names of the server's own executable, as opposed to that of a program that launches it
        """

    @abstractmethod
    def _get_dependencies(self, relative_path: str, contents: str) -> AnswerDependencies | None:
        """
        :return: on what an answer for the file depends besides its path, its contents and the server; None if this cannot be told
        """

    def _get_context_and_key(self, relative_path: str, contents: str) -> tuple[str, tuple[str, bytes], tuple[Path, ...]] | None:
        """
        :return: everything on which an answer for the file depends: the context, which is common to many files, and the file's key;
            then the paths from which the context was read. None if the file's symbols are not shared
        """
        path = os.path.normpath(relative_path).replace(os.sep, "/")
        if not path.endswith(self._file_suffix) or path.startswith(("../", "/")) or not path.isprintable():
            return None
        if os.path.realpath(self._project_root / path) != os.path.join(self._real_project_root, *path.split("/")):
            return None  # behind a link, which can lead to another file later

        # identify the server
        if not self._is_executable_known:
            self._executable = self._get_executable()
            self._is_executable_known = True
        if self._executable is None or not self._executable.startswith(self._IMMUTABLE_FOLDER):
            return None
        if not self._executable_name_pattern.fullmatch(os.path.basename(self._executable)):  # e.g. a script that launches it
            return None

        dependencies = self._get_dependencies(path, contents)
        if dependencies is None:
            return None
        context = [self._FORMAT_VERSION, self._language, repr(self._answer_version), self._executable, *dependencies.options]
        return json.dumps(context), (path, self._digest(contents)), dependencies.configuration_paths

    def _get_identity(self, context: str, key: tuple[str, bytes]) -> list[str]:
        """
        :return: what an entry says it is the answer for, as a damaged database can return another one than the requested one
        """
        path, content = key
        return [self._digest(context).hex(), path, content.hex()]

    @staticmethod
    def _digest(text: str) -> bytes:
        return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).digest()

    def get(self, relative_path: str, contents: str) -> list[Any] | None:
        """
        :return: the server's answer for the file; None if it is not known
        """
        if self._is_usable:
            with self._switching_off_on_error():
                return self._get(relative_path, contents)
        return None

    def _get(self, relative_path: str, contents: str) -> list[Any] | None:
        context_and_key = self._get_context_and_key(relative_path, contents)
        if context_and_key is None:
            return None
        context, key, _ = context_and_key
        found = self._store.get(self._digest(context), *key)
        if found is None:
            return None
        symbols, was_used_today = found
        try:
            identity, answer = json.loads(zlib.decompress(symbols))
        except (zlib.error, ValueError, TypeError) as e:
            log.warning("Ignoring an unreadable shared entry for %s", relative_path, exc_info=e)
            return None
        if identity != self._get_identity(context, key) or not isinstance(answer, list):
            log.warning("Ignoring a shared entry that is not the one of %s", relative_path)
            return None
        if not was_used_today:
            with self._pending_lock:
                self._pending.setdefault(context, ({}, set()))[1].add(key)
        return answer

    def put(self, relative_path: str, contents: str, answer: list[Any]) -> None:
        """
        Adds an answer that the server gave for the contents; it is written to the database by :meth:`flush`.

        :param contents: the file's contents, which must be the only ones for which the server was ever told or asked of the file
        :param answer: the answer, unchanged since it was received
        """
        if self._is_usable:
            with self._switching_off_on_error():
                self._put(relative_path, contents, answer)

    def _put(self, relative_path: str, contents: str, answer: list[Any]) -> None:
        context_and_key = self._get_context_and_key(relative_path, contents)
        if context_and_key is None:
            return
        serialised = json.dumps(answer, ensure_ascii=False)
        if any(checkout_specific in serialised for checkout_specific in self._iter_checkout_specific_texts()):
            log.debug("Not sharing the symbols of %s, as they name a path", relative_path)
            return
        context, key, configuration_paths = context_and_key
        if not self._is_unchanged_since_server_start(key[0], configuration_paths):
            return
        entry = f"[{json.dumps(self._get_identity(context, key))}, {serialised}]"
        with self._pending_lock:
            self._pending.setdefault(context, ({}, set()))[0][key] = zlib.compress(entry.encode("utf-8", errors="surrogatepass"))

    def _is_unchanged_since_server_start(self, relative_path: str, configuration_paths: tuple[Path, ...]) -> bool:
        """
        :return: whether the file and its configuration are certain to be the same as when the server was started, so that the server
            has seen no other version of them, and cannot answer from one
        """
        # a folder that is moved in place of another one keeps the times of its files, but not its own
        folders = (self._project_root / folder for folder in Path(relative_path).parents if folder.name)
        paths = [self._project_root / relative_path, *folders, *configuration_paths]
        latest_time_ns = self._server_start_time_ns - self._CLOCK_TOLERANCE_NS
        try:
            return all(path.stat().st_ctime_ns < latest_time_ns for path in paths)
        except OSError:  # e.g. deleted in the meantime
            return False

    def _iter_checkout_specific_texts(self) -> Iterator[str]:
        yield "file://"
        yield str(self._project_root)

    def flush(self) -> None:
        """
        Writes the collected answers to the database.
        """
        if self._is_usable:
            with self._switching_off_on_error():
                self._flush()

    def _flush(self) -> None:
        with self._pending_lock:
            pending, self._pending = self._pending, {}
        if not pending:
            return
        for context, (answers, used) in pending.items():
            self._store.write(self._digest(context), context, answers, used)

    def close(self) -> None:
        self.flush()
        with self._switching_off_on_error():
            self._store.close()


class GoSharedSymbols(SharedSymbols):
    """
    The shared answers of gopls. An answer is right in every checkout, as gopls' symbols of a Go file depend on the file's contents
    only: not on the module, build flags or the platform. Broken code gives the same symbols with and without an earlier version.
    """

    _language = "go"
    _file_suffix = ".go"
    _executable_name_pattern = re.compile("gopls")

    @override
    def _get_dependencies(self, relative_path: str, contents: str) -> AnswerDependencies | None:
        return AnswerDependencies()


class HaskellSharedSymbols(SharedSymbols):
    """
    The shared answers of the Haskell Language Server (HLS), which parses a file with the language and extensions that cabal gives
    for it. They are shared for projects with a simple configuration only, see :class:`HaskellConfiguration`.
    """

    _language = "haskell"
    _file_suffix = ".hs"
    _executable_name_pattern = re.compile(r"\.?haskell-language-server-[\d.]+(?:-unwrapped)?")

    @override
    def _get_dependencies(self, relative_path: str, contents: str) -> AnswerDependencies | None:
        if not has_only_harmless_pragmas(contents):
            return None
        try:
            file_options = HaskellConfiguration(self._project_root).get_parse_options(relative_path)
        except (UnsupportedConfigurationError, OSError, UnicodeError) as e:
            log.debug("Not sharing the symbols of %s: %s", relative_path, e)
            return None
        return AnswerDependencies(file_options.parse_options, file_options.configuration_paths)
