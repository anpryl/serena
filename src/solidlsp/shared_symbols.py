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
from pathlib import Path
from typing import Any

import yaml

from solidlsp.ls_config import LanguageServerId, LanguageServerIdLike

log = logging.getLogger(__name__)


class SharedSymbolPolicy(ABC):
    """
    Determines which answers of a language server are a function of the shared entry's key alone, so that they are right in every
    checkout: the server's executable, the project's configuration as far as it matters, the file's relative path and its contents.
    """

    @abstractmethod
    def get_configuration(self) -> str | None:
        """
        :return: the parts of the project's configuration that affect the symbols of a file;
            None if they cannot be told, in which case nothing is shared
        """

    @abstractmethod
    def admits_contents(self, contents: str) -> bool:
        """
        :return: whether the symbols of a file with these contents depend on nothing but the entry's key
        """

    @abstractmethod
    def may_store(self, abs_path: Path, server_start_time_ns: int) -> bool:
        """
        :param abs_path: a file for which the server has just answered
        :param server_start_time_ns: the time at which the server's process was started
        :return: whether the answer is certain to describe the file's present contents and configuration
        """

    def is_configuration_unchanged_since(self, time_ns: int) -> bool:
        """
        :return: whether the configuration on disk is still the one of the given time
        """
        return True


class GoSharedSymbolPolicy(SharedSymbolPolicy):
    """
    The policy for gopls, whose symbols of a file depend on the file's contents only: not on the module, build flags, the platform,
    the file's name or its folder. Broken code gives the same symbols with and without an earlier version.
    """

    def get_configuration(self) -> str | None:
        return ""

    def admits_contents(self, contents: str) -> bool:
        return True

    def may_store(self, abs_path: Path, server_start_time_ns: int) -> bool:
        return True


class HaskellSharedSymbolPolicy(SharedSymbolPolicy):
    """
    The policy for the Haskell Language Server (HLS), which parses a file with the language extensions and options that cabal
    gives for it.
    """

    _IGNORED_CABAL_FIELDS = frozenset(
        ("version", "exposed-modules", "other-modules", "autogen-modules", "reexported-modules", "build-depends")
        + ("extra-source-files", "extra-doc-files", "data-files", "synopsis", "description", "category")
    )
    """
    the fields of a cabal file that change often or hold free text, and do not affect how a file is parsed
    """
    _CABAL_FIELD_PATTERN = re.compile(r"(\s*)([\w-]+)\s*:")
    _EXTERNAL_INPUT_PATTERN = re.compile(r"\bCPP\b|(?<!\S)(?:-F(?!\S)|-cpp|-pgm|-optP|-fplugin|-frontend|@)")
    """
    matches options with which a file's symbols depend on programs or files outside the entry's key:
    preprocessors, compiler plugins and files of further options
    """
    _OPTIONS_PRAGMA_PATTERN = re.compile(r"\{-#\s*OPTIONS(?:_\w+)?\s(.*?)#-\}", re.DOTALL | re.IGNORECASE)
    _LANGUAGE_PRAGMA_PATTERN = re.compile(r"\{-#\s*LANGUAGE\s(.*?)#-\}", re.DOTALL | re.IGNORECASE)
    _WARNING_OPTION_PATTERN = re.compile(r"-W\S*|-w|-f(?:no-)?warn-\S+")
    _CLOCK_TOLERANCE_NS = 10**9

    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root
        self._configuration_files: list[Path] | None = None
        self._configuration_state: tuple[object, ...] | None = None
        self._configuration: str | None = None
        self._lock = threading.Lock()

    def _find_configuration_files(self) -> list[Path]:
        """
        :return: the files from which cabal and HLS take a file's options: `hie.yaml`, `cabal.project*` and all cabal files
        """
        found = sorted(self._project_root.glob("cabal.project*"))
        for folder, subfolders, files in os.walk(self._project_root):
            subfolders[:] = sorted(name for name in subfolders if not name.startswith((".", "dist")) and name != "node_modules")
            found.extend(Path(folder, name) for name in sorted(files) if name.endswith(".cabal") or name == "hie.yaml")
        return found

    @staticmethod
    def _get_state(path: Path) -> tuple[int, ...] | None:
        try:
            status = path.stat()
        except OSError:
            return None
        return status.st_mtime_ns, status.st_ctime_ns, status.st_ino, status.st_size

    def get_configuration(self) -> str | None:
        with self._lock:
            if self._configuration_files is None:
                self._configuration_files = self._find_configuration_files()
            state = tuple(self._get_state(path) for path in self._configuration_files)
            if state != self._configuration_state:
                self._configuration = self._read_configuration(self._configuration_files)
                self._configuration_state = state
            return self._configuration

    def _read_configuration(self, files: list[Path]) -> str | None:
        try:
            if not self._uses_cabal_cradles_only([path for path in files if path.name == "hie.yaml"]):
                return None
            parts = []
            for path in files:
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".cabal":
                    text = self._reduce_cabal_file(text)
                if path.name != "hie.yaml":
                    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("--"))
                    if self._EXTERNAL_INPUT_PATTERN.search(text):
                        log.info("Symbols are not shared: %s uses a preprocessor, a compiler plugin or an options file", path)
                        return None
                parts.append((path.relative_to(self._project_root).as_posix(), text))
            return json.dumps(parts)
        except (OSError, ValueError, yaml.YAMLError) as e:
            log.warning("Symbols are not shared: the Haskell configuration of %s could not be read", self._project_root, exc_info=e)
            return None

    def _uses_cabal_cradles_only(self, hie_files: list[Path]) -> bool:
        """
        :return: whether the only `hie.yaml` is that of the project root and names cabal alone, as other ways to load a project
            can give a file any options
        """
        if hie_files != [self._project_root / "hie.yaml"]:
            return False
        content = yaml.safe_load(hie_files[0].read_text(encoding="utf-8"))
        return isinstance(content, dict) and set(content) == {"cradle"} and self._is_cabal_cradle(content["cradle"])

    @classmethod
    def _is_cabal_cradle(cls, cradle: Any) -> bool:
        if not isinstance(cradle, dict):
            return False
        if set(cradle) == {"multi"} and isinstance(cradle["multi"], list):
            return all(
                isinstance(entry, dict)
                and set(entry) == {"path", "config"}
                and isinstance(entry["config"], dict)
                and set(entry["config"]) == {"cradle"}
                and cls._is_cabal_cradle(entry["config"]["cradle"])
                for entry in cradle["multi"]
            )
        return set(cradle) == {"cabal"}

    @classmethod
    def _reduce_cabal_file(cls, text: str) -> str:
        """
        :return: the cabal file without the fields that do not matter; the whole file if it uses braces instead of indentation
        """
        if "{" in text:
            return text
        kept_lines = []
        ignored_field_indentation: int | None = None
        for line in text.splitlines():
            if not line.strip():
                continue
            indentation = len(line) - len(line.lstrip())
            if ignored_field_indentation is not None and indentation > ignored_field_indentation:
                continue
            field_match = cls._CABAL_FIELD_PATTERN.match(line)
            is_ignored = field_match is not None and field_match[2].lower() in cls._IGNORED_CABAL_FIELDS
            ignored_field_indentation = indentation if is_ignored else None
            if not is_ignored:
                kept_lines.append(line)
        return "\n".join(kept_lines)

    def admits_contents(self, contents: str) -> bool:
        if any(re.search(r"\bCPP\b", pragma) for pragma in self._LANGUAGE_PRAGMA_PATTERN.findall(contents)):
            return False
        options = " ".join(self._OPTIONS_PRAGMA_PATTERN.findall(contents)).split()
        return all(self._WARNING_OPTION_PATTERN.fullmatch(option) for option in options)

    def may_store(self, abs_path: Path, server_start_time_ns: int) -> bool:
        # HLS can answer from an earlier version of a file and reloads a changed configuration at its own time
        return self._is_older_than(abs_path, server_start_time_ns) and self._is_known_configuration_older_than(server_start_time_ns)

    @classmethod
    def _is_older_than(cls, path: Path, time_ns: int) -> bool:
        try:
            return path.stat().st_ctime_ns < time_ns - cls._CLOCK_TOLERANCE_NS
        except OSError:
            return False

    def _is_known_configuration_older_than(self, time_ns: int) -> bool:
        return self._configuration_files is not None and all(self._is_older_than(path, time_ns) for path in self._configuration_files)

    def is_configuration_unchanged_since(self, time_ns: int) -> bool:
        with self._lock:
            return self._configuration_files == self._find_configuration_files() and self._is_known_configuration_older_than(time_ns)


class SharedSymbolStore:
    """
    The database of the shared answers, one per user. Any error of the database switches the store off for this process: it only
    saves time, so a call never fails because of it.
    """

    _MAX_UNUSED_DAYS = 60
    _LOCK_TIMEOUT = 5.0
    _MAX_LOCK_TIMEOUTS = 3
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
                connection.execute("INSERT OR IGNORE INTO context (digest, description) VALUES (?, ?)", (context, description))
                (context_id,) = connection.execute("SELECT id FROM context WHERE digest = ?", (context,)).fetchone()
                connection.executemany(
                    "INSERT OR IGNORE INTO entry (context_id, path, content, symbols, last_used) VALUES (?, ?, ?, ?, ?)",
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


class SharedSymbols:
    """
    The shared answers of one running language server. They only save time, so an error switches them off instead of failing a call.
    """

    _FORMAT_VERSION = 1
    _POLICIES: dict[LanguageServerIdLike, Callable[[Path], SharedSymbolPolicy]] = {
        LanguageServerId.GO: lambda _: GoSharedSymbolPolicy(),
        LanguageServerId.HASKELL: HaskellSharedSymbolPolicy,
    }
    _IMMUTABLE_FOLDER = "/nix/store/"
    """
    the folder in which a path stands for fixed contents, so that an executable's path identifies the server; servers do not
    report a usable version
    """

    def __init__(
        self,
        ls_id: LanguageServerIdLike,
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
        self._ls_id = ls_id
        self._project_root = project_root
        self._policy = self._POLICIES[ls_id](project_root)
        self._store = SharedSymbolStore(database_path)
        self._answer_version = answer_version
        self._get_executable = get_executable
        self._server_start_time_ns = server_start_time_ns
        self._executable: str | None = None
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

    @classmethod
    def supports(cls, ls_id: LanguageServerIdLike) -> bool:
        return ls_id in cls._POLICIES

    def _get_context(self) -> str | None:
        """
        :return: everything but the file on which an answer depends; None if answers cannot be shared at present
        """
        if self._executable is None:
            self._executable = self._get_executable()
        if self._executable is None or not self._executable.startswith(self._IMMUTABLE_FOLDER):
            return None
        configuration = self._policy.get_configuration()
        if configuration is None:
            return None
        return json.dumps(
            [self._FORMAT_VERSION, self._ls_id.get_key(), repr(self._answer_version), self._executable, configuration], ensure_ascii=True
        )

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
        context = self._get_context()
        if context is None or not self._policy.admits_contents(contents):
            return None
        key = (Path(relative_path).as_posix(), self._digest(contents))
        found = self._store.get(self._digest(context), *key)
        if found is None:
            return None
        symbols, was_used_today = found
        try:
            answer = json.loads(zlib.decompress(symbols))
        except (zlib.error, ValueError) as e:
            log.warning("Ignoring an unreadable shared entry for %s", relative_path, exc_info=e)
            return None
        if not was_used_today:
            with self._pending_lock:
                self._pending.setdefault(context, ({}, set()))[1].add(key)
        return answer

    def put(self, relative_path: str, contents: str, answer: list[Any]) -> None:
        """
        Adds an answer that the server gave for the contents; it is written to the database by :meth:`flush`.

        :param answer: the answer, unchanged since it was received
        """
        if self._is_usable:
            with self._switching_off_on_error():
                self._put(relative_path, contents, answer)

    def _put(self, relative_path: str, contents: str, answer: list[Any]) -> None:
        context = self._get_context()
        if context is None or not self._policy.admits_contents(contents):
            return
        if not self._policy.may_store(self._project_root / relative_path, self._server_start_time_ns):
            return
        serialised = json.dumps(answer, ensure_ascii=False)
        if any(checkout_specific in serialised for checkout_specific in self._iter_checkout_specific_texts()):
            log.debug("Not sharing the symbols of %s, as they name a path", relative_path)
            return
        key = (Path(relative_path).as_posix(), self._digest(contents))
        with self._pending_lock:
            self._pending.setdefault(context, ({}, set()))[0][key] = zlib.compress(serialised.encode("utf-8", errors="surrogatepass"))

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
        is_configuration_unchanged = self._policy.is_configuration_unchanged_since(self._server_start_time_ns)
        for context, (answers, used) in pending.items():
            self._store.write(self._digest(context), context, answers if is_configuration_unchanged else {}, used)

    def close(self) -> None:
        self.flush()
        self._store.close()
