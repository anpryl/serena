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

    _CLOCK_TOLERANCE_NS = 10**9

    @property
    @abstractmethod
    def file_suffix(self) -> str:
        """
        The suffix of the files whose symbols are shared
        """

    @property
    @abstractmethod
    def executable_name_pattern(self) -> re.Pattern[str]:
        """
        Matches the names of the server's own executable, as opposed to that of a program that launches it
        """

    @abstractmethod
    def get_configuration(self, relative_path: str) -> tuple[str, str] | None:
        """
        :param relative_path: the path of a file, relative to the project root, with slashes
        :return: the parts of the project's configuration that affect the symbols of its files, and what it says of this file alone;
            None if they cannot be told, in which case the file's symbols are not shared
        """

    @abstractmethod
    def admits_contents(self, contents: str) -> bool:
        """
        :return: whether the symbols of a file with these contents depend on nothing but the entry's key
        """

    def is_unchanged_since(self, project_root: Path, relative_path: str, time_ns: int) -> bool:
        """
        :return: whether the file and the configuration are certain to be those of the given time. A server that was started then
            has seen no other version of them, and can thus not answer from one.
        """
        # a folder that is moved in place of another one keeps the times of its files, but not its own
        path_and_folders = [relative_path, *(folder.as_posix() for folder in Path(relative_path).parents if folder.name)]
        try:
            return all((project_root / path).stat().st_ctime_ns < time_ns - self._CLOCK_TOLERANCE_NS for path in path_and_folders)
        except OSError:
            return False

    def is_configuration_unchanged_since(self, time_ns: int) -> bool:
        """
        :return: whether the configuration on disk is certain to be the one of the given time
        """
        return True


class GoSharedSymbolPolicy(SharedSymbolPolicy):
    """
    The policy for gopls, whose symbols of a Go file depend on the file's contents only: not on the module, build flags or the
    platform. Broken code gives the same symbols with and without an earlier version.
    """

    file_suffix = ".go"
    executable_name_pattern = re.compile(r"gopls")

    def get_configuration(self, relative_path: str) -> tuple[str, str] | None:
        return "", ""

    def admits_contents(self, contents: str) -> bool:
        return True


class CabalFile:
    """
    The parts of a cabal file that affect how the modules of its package are parsed.
    """

    _MODULE_FIELDS = frozenset(
        ("exposed-modules", "other-modules", "autogen-modules", "virtual-modules", "signatures", "reexported-modules")
    )
    _IGNORED_FIELDS = frozenset(
        ("version", "synopsis", "description", "category", "extra-source-files", "extra-doc-files", "data-files", "extra-tmp-files")
    )
    """
    the fields that change often or hold free text, and affect neither how a module is parsed nor to which component it belongs
    """
    _FIELD_PATTERN = re.compile(r"\s*([\w-]+)\s*:(.*)")

    def __init__(self, text: str) -> None:
        """
        :param text: the contents of the file
        :raises ValueError: if the file uses braces instead of indentation, or if the package has a build script of its own
        """
        if "{" in text:
            raise ValueError("The cabal file uses braces")
        lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("--")]
        for line in lines:
            build_type_match = re.match(r"build-type\s*:(.*)", line, re.IGNORECASE)
            is_custom_build = build_type_match is not None and build_type_match[1].strip().lower() != "simple"
            if is_custom_build or re.match(r"custom-setup\b", line, re.IGNORECASE):
                raise ValueError("The package is not built by cabal alone")

        # cabal can choose the value of a flag by the dependencies that it finds, so these matter if there is a flag
        ignored_fields = (
            self._IGNORED_FIELDS
            if any(re.match(r"flag\s", line, re.IGNORECASE) for line in lines)
            else {*self._IGNORED_FIELDS, "build-depends"}
        )

        # separate the module lists from the text that applies to all modules
        kept_lines = []
        self._components_by_module: dict[str, list[str]] = {}
        component, field_name, field_indentation = "", None, 0
        for line in lines:
            indentation = len(line) - len(line.lstrip())
            is_continuation = field_name is not None and indentation > field_indentation
            content = line
            if not is_continuation:
                field_match = self._FIELD_PATTERN.fullmatch(line)
                field_name = field_match[1].lower() if field_match is not None else None
                field_indentation = indentation
                if field_match is not None:
                    content = field_match[2]
                elif indentation == 0:
                    component = line.strip().lower()
            if field_name in self._MODULE_FIELDS:
                for module in re.findall(r"[\w'.]+", content):
                    self._components_by_module.setdefault(module, []).append(f"{component}/{field_name}")
            elif field_name not in ignored_fields:
                kept_lines.append(line)
        self.common_text = "\n".join(kept_lines)

    def get_components(self, path_in_package: str) -> list[tuple[str, list[str]]]:
        """
        :param path_in_package: the path of a file, relative to the cabal file's folder, with slashes
        :return: the modules that the file may hold, by its path, with the components and fields that list them. They decide which
            component's options cabal uses.
        """
        parts = path_in_package.removesuffix(".hs").split("/")
        modules = (".".join(parts[i:]) for i in range(len(parts)))
        return [(module, self._components_by_module[module]) for module in modules if module in self._components_by_module]


class HaskellConfiguration:
    """
    The files from which cabal and the Haskell Language Server take the options with which they parse a project's files.
    """

    _CABAL_PROJECT_NAME_PATTERN = re.compile(r"(?:\./)?(cabal\.project[\w.-]*)")
    _OPTION_PATTERN = re.compile(
        r"-W\S*|-w|-f(?:no-)?warn-\S+|-O[012]?|-j\d*|-g[0123]?|-threaded|-rtsopts(?:=\w+)?|-with-rtsopts=-N\d*|-fhide-source-paths"
        r"|-X(?!CPP$)\w+|-haddock|-dynamic|-static|-main-is"
    )
    """
    matches the options that cannot make a file's symbols depend on a program or file outside the entry's key. All others are
    refused, as GHC has many ways to do so (preprocessors, compiler plugins, files of options).
    """

    def __init__(self, project_root: Path) -> None:
        """
        :raises ValueError: if the project is configured in a way that is not supported
        :raises OSError: if a file cannot be read
        """
        self._project_root = project_root
        self._paths = self._find_files(project_root)
        self._states = self._get_states()
        self._cabal_files: dict[str, CabalFile] = {}

        project_file = self._read_hie_file()
        texts = {}
        for path in self._paths:
            relative_path = path.relative_to(project_root).as_posix()
            text = self._read(path)
            if path.suffix == ".cabal":
                self._cabal_files[relative_path] = cabal_file = CabalFile(text)
                text = cabal_file.common_text
            elif path.name.startswith("cabal.project"):
                text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("--"))
                if path.name == project_file or path.name.startswith(project_file + "."):
                    self._check_project_file(text)
            if path.name != "hie.yaml":
                self._check_options(text)
            texts[relative_path] = text
        self.common_text = json.dumps(texts, sort_keys=True)
        """
        what applies to all files
        """

    @staticmethod
    def _find_files(project_root: Path) -> list[Path]:
        def fail(error: OSError) -> None:
            raise error

        found = sorted(project_root.glob("cabal.project*"))
        for folder, subfolders, files in os.walk(project_root, onerror=fail):
            subfolders[:] = sorted(
                name
                for name in subfolders
                if not (
                    name.startswith(".") or name == "node_modules" or Path(folder, name, "cache", "plan.json").exists()
                )  # cabal's builds
            )
            found.extend(Path(folder, name) for name in sorted(files) if name.endswith(".cabal") or name == "hie.yaml")
        return found

    @staticmethod
    def _read(path: Path) -> str:
        if not path.is_file():
            raise ValueError(f"{path} is not a file")
        return path.read_text(encoding="utf-8")

    def _get_states(self) -> list[tuple[int, ...]]:
        statuses = [path.stat() for path in self._paths]
        return [(status.st_mtime_ns, status.st_ctime_ns, status.st_ino, status.st_size) for status in statuses]

    def is_current(self) -> bool:
        """
        :return: whether the project still has the same files in the same state
        """
        try:
            return self._find_files(self._project_root) == self._paths and self._get_states() == self._states
        except OSError:
            return False

    def is_older_than(self, time_ns: int) -> bool:
        return all(change_time_ns < time_ns for _, change_time_ns, *_ in self._states)

    def _read_hie_file(self) -> str:
        """
        :return: the name of the cabal project file that `hie.yaml` selects
        :raises ValueError: if there is more than one `hie.yaml`, or if it does more than to select a cabal project of the root folder,
            as other ways to load a project can give a file any options
        """
        hie_path = self._project_root / "hie.yaml"
        if [path for path in self._paths if path.name == "hie.yaml"] != [hie_path]:
            raise ValueError("The project does not have exactly one hie.yaml, in its root folder")
        match yaml.safe_load(self._read(hie_path)):
            case {"cradle": {"cabal": None, **other_cradles}, **other_keys} if not other_cradles and not other_keys:
                project_file = "cabal.project"
            case {"cradle": {"cabal": {"cabalProject": str(name), **other_options}, **other_cradles}, **other_keys} if not (
                other_options or other_cradles or other_keys
            ) and (name_match := self._CABAL_PROJECT_NAME_PATTERN.fullmatch(name)):
                project_file = name_match[1]
            case _:
                raise ValueError("hie.yaml does not merely select a cabal project of the root folder")
        if self._project_root / project_file not in self._paths:  # cabal would search the parent folders
            raise ValueError(f"{project_file} does not exist")
        return project_file

    def _check_project_file(self, text: str) -> None:
        """
        :raises ValueError: if the cabal project uses configuration files or packages outside the found ones
        """
        if re.search(r"^\s*import\s*:", text, re.MULTILINE | re.IGNORECASE):
            raise ValueError("The cabal project imports another file")
        for field_match in re.finditer(r"^(?:optional-)?packages\s*:(.*(?:\n[ \t]+.*)*)", text, re.MULTILINE | re.IGNORECASE):
            for entry in re.split(r"[\s,]+", field_match[1].strip()):
                package_path = self._project_root / entry
                if not entry or not re.fullmatch(r"[\w./-]+", entry) or ".." in entry or entry.startswith("/"):
                    raise ValueError(f"The packages entry {entry!r} is not supported")
                if not any(package_path in (path, path.parent) for path in self._paths if path.suffix == ".cabal"):
                    raise ValueError(f"The package {entry!r} has no cabal file in the project")

    def _check_options(self, text: str) -> None:
        """
        :raises ValueError: if the text of a cabal or cabal project file has an option that is not known to be harmless
        """
        # (the options of the runtime system for the built programs can be quoted, with spaces)
        text = re.sub(r'"-with-rtsopts=[^"\n]*"', "", text)
        for word in re.split(r"[\s,\"]+", text):
            if (word.startswith("-") and not self._OPTION_PATTERN.fullmatch(word)) or word.startswith("@") or word.lower() == "cpp":
                raise ValueError(f"The option {word!r} is not supported")

    def get_file_text(self, relative_path: str) -> str:
        """
        :return: what the configuration says of the file alone. If it and the common text are equal, so are the options.
        """
        components = []
        for cabal_path, cabal_file in self._cabal_files.items():
            package_folder = cabal_path.rpartition("/")[0]
            if not package_folder or relative_path.startswith(package_folder + "/"):
                path_in_package = relative_path.removeprefix(package_folder + "/") if package_folder else relative_path
                components.append((cabal_path, cabal_file.get_components(path_in_package)))
        return json.dumps(components)


class HaskellSharedSymbolPolicy(SharedSymbolPolicy):
    """
    The policy for the Haskell Language Server (HLS), which parses a file with the language extensions and options that cabal
    gives for it.
    """

    file_suffix = ".hs"
    executable_name_pattern = re.compile(r"\.?haskell-language-server-[\d.]+(?:-unwrapped)?")

    _PRAGMA_START_PATTERN = re.compile(r"\{-#\s*(?:OPTIONS|LANGUAGE)", re.IGNORECASE)
    _HARMLESS_PRAGMA_PATTERN = re.compile(
        r"\{-#\s*(?:LANGUAGE\s+(?:(?!CPP\b)\w+\s*,\s*)*(?!CPP\b)\w+\s*,?"
        r"|OPTIONS_GHC(?:\s+(?:-W[\w=-]*|-w|-f(?:no-)?warn-[\w-]+))+"
        r"|OPTIONS_HADDOCK\s[^#]*?)\s*#-\}",
        re.IGNORECASE,
    )
    """
    matches the pragmas that cannot make a file's symbols depend on a program or file outside the entry's key: plain lists of
    extensions other than CPP, and options for warnings
    """
    _CHECK_INTERVAL = 1.0
    """
    the time, in seconds, for which the configuration is taken to be unchanged, as a check walks through the project's folders
    """

    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root
        self._configuration: HaskellConfiguration | None = None
        self._last_check_time: float | None = None
        self._lock = threading.Lock()

    def _get_current_configuration(self, is_check_forced: bool = False) -> HaskellConfiguration | None:
        with self._lock:
            now = time.monotonic()
            if not is_check_forced and self._last_check_time is not None and now - self._last_check_time < self._CHECK_INTERVAL:
                return self._configuration
            if self._configuration is None or not self._configuration.is_current():
                try:
                    self._configuration = HaskellConfiguration(self._project_root)
                except (OSError, ValueError, yaml.YAMLError) as e:
                    if self._last_check_time is None or self._configuration is not None:
                        log.info("The symbols of %s are not shared: %s", self._project_root, e)
                    self._configuration = None
            self._last_check_time = now
            return self._configuration

    def get_configuration(self, relative_path: str) -> tuple[str, str] | None:
        configuration = self._get_current_configuration()
        return None if configuration is None else (configuration.common_text, configuration.get_file_text(relative_path))

    def admits_contents(self, contents: str) -> bool:
        return all(
            self._HARMLESS_PRAGMA_PATTERN.match(contents, pragma_start.start()) is not None
            for pragma_start in self._PRAGMA_START_PATTERN.finditer(contents)
        )

    def is_unchanged_since(self, project_root: Path, relative_path: str, time_ns: int) -> bool:
        configuration = self._get_current_configuration()
        return self._is_configuration_older_than(configuration, time_ns) and super().is_unchanged_since(
            project_root, relative_path, time_ns
        )

    def is_configuration_unchanged_since(self, time_ns: int) -> bool:
        return self._is_configuration_older_than(self._get_current_configuration(is_check_forced=True), time_ns)

    def _is_configuration_older_than(self, configuration: HaskellConfiguration | None, time_ns: int) -> bool:
        return configuration is not None and configuration.is_older_than(time_ns - self._CLOCK_TOLERANCE_NS)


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
        self._real_project_root = os.path.realpath(project_root)
        self._policy = self._POLICIES[ls_id](project_root)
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

    @classmethod
    def supports(cls, ls_id: LanguageServerIdLike) -> bool:
        return ls_id in cls._POLICIES

    def _get_context_and_key(self, relative_path: str, contents: str) -> tuple[str, tuple[str, bytes]] | None:
        """
        :return: everything on which an answer for the file depends: the context, which is common to many files, and the file's key;
            None if its symbols are not shared
        """
        path = os.path.normpath(relative_path).replace(os.sep, "/")
        if not path.endswith(self._policy.file_suffix) or path.startswith(("../", "/")) or not path.isprintable():
            return None
        if os.path.realpath(self._project_root / path) != os.path.join(self._real_project_root, *path.split("/")):
            return None  # behind a link, where other files can apply

        # identify the server
        if not self._is_executable_known:
            self._executable = self._get_executable()
            self._is_executable_known = True
        if self._executable is None or not self._executable.startswith(self._IMMUTABLE_FOLDER):
            return None
        if not self._policy.executable_name_pattern.fullmatch(os.path.basename(self._executable)):
            return None

        configuration = self._policy.get_configuration(path)
        if configuration is None or not self._policy.admits_contents(contents):
            return None
        common_configuration, file_configuration = configuration
        context = [self._FORMAT_VERSION, self._ls_id.get_key(), repr(self._answer_version), self._executable, common_configuration]
        return json.dumps(context), (path, self._digest(json.dumps([contents, file_configuration])))

    @staticmethod
    def _digest(text: str) -> bytes:
        return hashlib.sha256(text.encode("utf-8")).digest()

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
        context, key = context_and_key
        found = self._store.get(self._digest(context), *key)
        if found is None:
            return None
        symbols, was_used_today = found
        try:
            answer = json.loads(zlib.decompress(symbols))
        except (zlib.error, ValueError) as e:
            log.warning("Ignoring an unreadable shared entry for %s", relative_path, exc_info=e)
            return None
        if not isinstance(answer, list):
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
        context, key = context_and_key
        if not self._policy.is_unchanged_since(self._project_root, key[0], self._server_start_time_ns):
            return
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
        with self._switching_off_on_error():
            self._store.close()
