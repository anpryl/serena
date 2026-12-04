# SPDX-License-Identifier: GPL-3.0-or-later

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, ParamSpec, TypeVar

from serena.config.serena_config import (
    SerenaPaths,
)
from serena.constants import SERENA_FILE_ENCODING
from serena.util.file_system import write_file_atomic
from serena.util.text_utils import ContentReplacer

from .memory_reference_analysis import (
    MEMORY_REF_PREFIX,
    AutofixReport,
    MemoryReferenceAnalyzer,
    ReferentialIntegrityReport,
)

log = logging.getLogger(__name__)


GITLEAKS_COMMAND: str | None = None
GITLEAKS_CONFIG_PATH: str | None = None
GITLEAKS_TIMEOUT_SECONDS: float = 30


class MemorySecretFoundError(Exception):
    """
    Raised when a memory write adds what the secret scanner flags as a secret.
    """


class MemorySecretScanError(Exception):
    """
    Raised when the secret scanner cannot run or fails, so a memory write cannot be checked.
    """


@dataclass(frozen=True)
class _FindingKey:
    rule_id: str
    match: str = field(repr=False)
    """the text the rule matched, unredacted, which must never reach an error, a log line or an exception.
    Not the secret gitleaks extracts, which for some rules is a fragment of the match that a rotated token keeps."""


@dataclass(frozen=True)
class _Finding:
    key: _FindingKey
    line_number: int
    """the 1-based line number in the scanned content"""


class MemorySecretScanner:
    """
    Checks the secrets a memory write adds, using gitleaks.

    The new content is scanned whole, so that a secret is seen together with the lines around it, and so is the old
    content: a finding counts as added when its rule and match occur more often in the new content than in the old.
    Thus, a memory that already holds a secret can still be edited, as long as the text the rule matched stays.
    Scanning is off while :data:`GITLEAKS_COMMAND` is None.
    """

    _PREAMBLE = "serena memory scan"
    """a harmless first line, so that gitleaks never takes the content for a binary file by its first bytes.
    It holds no gitleaks rule keyword, since a rule can match across the line break into the content's first line."""

    @staticmethod
    def is_enabled() -> bool:
        """
        :return: whether scanning is on, which it is while :data:`GITLEAKS_COMMAND` is set
        """
        return GITLEAKS_COMMAND is not None

    def check(self, old_content: str | None, new_content: str) -> None:
        """
        :param old_content: the memory's current content; None or empty for a new memory
        :param new_content: the content about to be written
        :raises MemorySecretFoundError: if the new content holds what looks like a secret that the old content does not
        :raises MemorySecretScanError: if gitleaks is missing, fails, times out, skips the content as binary, or writes a
            report that is not a list of findings or does not agree with its exit code
        """
        if not self.is_enabled():
            return
        new_findings = self._scan(new_content)
        if not new_findings:
            return

        # discount the findings that the old content already holds, one occurrence each
        remaining_old_keys = Counter(finding.key for finding in self._scan(old_content)) if old_content else Counter()
        added_findings = []
        for finding in sorted(new_findings, key=lambda f: f.line_number):
            if remaining_old_keys[finding.key] > 0:
                remaining_old_keys[finding.key] -= 1
            else:
                added_findings.append(finding)
        if not added_findings:
            return

        locations = ", ".join(f"{finding.key.rule_id} at line {finding.line_number}" for finding in added_findings)
        raise MemorySecretFoundError(
            f"Memory not written: it adds what looks like a secret ({locations}). "
            "Never store a secret's value in a memory; name where the secret lives instead (a sops key path, a Bitwarden item). "
            "If this is a false positive, rewrite the line so that no quoted value follows `password:`."
        )

    def _scan(self, content: str) -> list[_Finding]:
        # gitleaks runs in a private directory (mode 0700) that holds its report and nothing else:
        # - the report holds the secrets unredacted, and gitleaks deletes a report file that exists and recreates it
        #   with the default mode, so only the directory keeps it private; gitleaks writes no report to /dev/stdout
        # - the escapes an agent could add are not honoured: `gitleaks:allow` comments in the memory, and a
        #   .gitleaksignore, which gitleaks stdin reads from its working directory even when --gitleaks-ignore-path
        #   points elsewhere
        scan_dir = tempfile.mkdtemp(prefix="serena-gitleaks-")
        try:
            report_path = os.path.join(scan_dir, "report.json")
            # some rules' matches take the character after the secret, so a CRLF memory's matches would end in a carriage
            # return that the same text read back with LF line breaks does not have
            result = self._run_gitleaks(content.replace("\r\n", "\n"), scan_dir, report_path)
            report = self._read_report(report_path)
        finally:
            is_removed = self._remove_scan_dir(scan_dir)
        if isinstance(result, str):
            if not is_removed:
                result += f"; its directory {scan_dir} was left behind, delete it by hand"
            raise self._scan_error(result)
        if not is_removed:
            raise self._scan_error(
                f"the secret scanner's report could not be removed; delete {scan_dir} by hand (gitleaks exit code {result.returncode})"
            )

        # gitleaks skips input that carries a binary file signature at a fixed offset, which the preamble does not
        # prevent, and says so only at debug level
        if b"skipping binary file" in result.stderr:
            raise self._scan_error(
                f"gitleaks treated the memory as a binary file and did not scan it (gitleaks exit code {result.returncode})"
            )
        if report is None:
            raise self._scan_error(f"the secret scanner wrote no readable report (gitleaks exit code {result.returncode})")
        findings = self._parse_report(report)
        if findings is None:
            raise self._scan_error(
                f"the secret scanner wrote a report that is not a list of findings (gitleaks exit code {result.returncode})"
            )
        # gitleaks exits with 1 on findings but also on a fatal error, so the exit code and the report must agree
        if result.returncode != (1 if findings else 0):
            raise self._scan_error(f"the secret scanner failed (gitleaks exit code {result.returncode}); run gitleaks by hand to see why")
        return findings

    def _run_gitleaks(self, content: str, scan_dir: str, report_path: str) -> subprocess.CompletedProcess[bytes] | str:
        """
        :return: the finished run, or the reason gitleaks could not run to its end
        """
        assert GITLEAKS_COMMAND is not None
        command = [
            GITLEAKS_COMMAND,
            "stdin",
            "--no-banner",
            "--log-level",
            "debug",
            "--ignore-gitleaks-allow",
            "--gitleaks-ignore-path",
            scan_dir,
            "--report-format",
            "json",
            "--report-path",
            report_path,
        ]
        if GITLEAKS_CONFIG_PATH is not None:
            command += ["-c", GITLEAKS_CONFIG_PATH]
        try:
            # the scanner's output never reaches an error: gitleaks can echo a whole inline config, credentials included
            return subprocess.run(
                command,
                input=f"{self._PREAMBLE}\n{content}".encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd=scan_dir,
                timeout=GITLEAKS_TIMEOUT_SECONDS,
                check=False,
            )
        except FileNotFoundError:
            return f"the secret scanner '{GITLEAKS_COMMAND}' was not found"
        except subprocess.TimeoutExpired:
            return f"the secret scanner timed out after {GITLEAKS_TIMEOUT_SECONDS} seconds"

    @staticmethod
    def _read_report(report_path: str) -> bytes | None:
        """
        :param report_path: the path gitleaks was told to write its report to
        :return: the report, or None if it is missing or cannot be read
        """
        # None instead of raising, so that the scanner error raised for it has no exception as its context
        try:
            return Path(report_path).read_bytes()
        except OSError:
            return None

    @staticmethod
    def _remove_scan_dir(scan_dir: str) -> bool:
        """
        :param scan_dir: the private directory gitleaks ran in
        :return: whether it was removed, with the report it holds
        """
        try:
            shutil.rmtree(scan_dir)
        except OSError:
            return False
        return True

    @staticmethod
    def _parse_report(report: bytes) -> list[_Finding] | None:
        """
        :param report: the JSON report gitleaks wrote
        :return: the findings it lists, or None if it is not a list of findings
        """
        # every failure returns None instead of raising, since an exception raised here would keep the report, secrets
        # included, reachable from the scanner error as its context
        try:
            entries = json.loads(report.decode("utf-8"))
        except ValueError:
            return None
        if not isinstance(entries, list):
            return None
        findings = []
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            rule_id, match, secret, start_line = entry.get("RuleID"), entry.get("Match"), entry.get("Secret"), entry.get("StartLine")
            if not isinstance(rule_id, str) or not isinstance(match, str) or not isinstance(secret, str) or type(start_line) is not int:
                return None
            # StartLine is 1-based and counts the preamble
            findings.append(_Finding(_FindingKey(rule_id, match), start_line - 1))
        return findings

    @staticmethod
    def _scan_error(reason: str) -> MemorySecretScanError:
        return MemorySecretScanError(f"Memory not written: {reason}. Memory writes are blocked until the scanner works.")


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _without_paths_in_os_errors(operation: Callable[_P, _R]) -> Callable[_P, _R]:
    """
    Makes a memory operation re-raise an OSError of the file system with nothing but its error number and description.
    The original names the memory's path, and with it the memory name, which may be a secret the scan has yet to refuse
    (a name too long for the file system fails before the scan). An OSError the operation raises with a message of its
    own has no description and is re-raised unchanged.
    """

    @functools.wraps(operation)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return operation(*args, **kwargs)
        except OSError as e:
            if e.strerror is None:
                raise
            error = type(e)(e.errno, e.strerror)
        # raised outside the except block, so that the original error is not logged as this error's context
        raise error

    return wrapper


class MemoryManager:
    GLOBAL_TOPIC = "global"
    _global_memory_dir = SerenaPaths().global_memories_path
    _MEMORY_REF_PREFIX = MEMORY_REF_PREFIX

    def __init__(
        self,
        serena_data_folder: str | Path | None,
        read_only_memory_patterns: Sequence[str] = (),
        ignored_memory_patterns: Sequence[str] = (),
    ):
        """
        :param serena_data_folder: the absolute path to the project's .serena data folder
        :param read_only_memory_patterns: whether to allow writing global memories in tool execution contexts
        :param ignored_memory_patterns: regex patterns for memories to completely exclude from listing, reading, and writing.
            Matching memories will not appear in list_memories or activate_project output and cannot be accessed
            via read_memory or write_memory. Use read_file on the raw path to access ignored memory files.
        """
        self._project_memory_dir: Path | None = None
        if serena_data_folder is not None:
            self._project_memory_dir = Path(serena_data_folder) / "memories"
            self._project_memory_dir.mkdir(parents=True, exist_ok=True)
        self._encoding = SERENA_FILE_ENCODING
        self._read_only_memory_patterns = [re.compile(pattern) for pattern in set(read_only_memory_patterns)]
        self._ignored_memory_patterns = [re.compile(pattern) for pattern in set(ignored_memory_patterns)]

    def _is_read_only_memory(self, name: str) -> bool:
        for pattern in self._read_only_memory_patterns:
            if pattern.fullmatch(name):
                return True
        return False

    def _is_ignored_memory(self, name: str) -> bool:
        for pattern in self._ignored_memory_patterns:
            if pattern.fullmatch(name):
                return True
        return False

    def _check_not_ignored(self, name: str) -> None:
        if self._is_ignored_memory(name):
            raise ValueError(
                "The memory name matches an ignored_memory_patterns pattern and cannot be accessed. "
                "Use the read_file tool on the raw file path instead."
            )

    def _is_global(self, name: str) -> bool:
        return name == self.GLOBAL_TOPIC or name.startswith(self.GLOBAL_TOPIC + "/")

    @classmethod
    def _sanitize_name(cls, name: str) -> str:
        """Corrects the name for common mistakes made by LLMs (``mem:`` prefix, ``.md`` suffix, OS-specific separators)."""
        name = name.removeprefix(cls._MEMORY_REF_PREFIX)
        if name.endswith(".md"):
            name = name[:-3]
        return name.replace(os.sep, "/")

    @classmethod
    def _add_reference_prefix(cls, name: str) -> str:
        name = cls._sanitize_name(name)
        return cls._MEMORY_REF_PREFIX + name

    MEMORY_MAINTENANCE_NAME: str = "memory_maintenance"
    _MEMORY_MAINTENANCE_TEMPLATE_PATH: Path = SerenaPaths().get_resource_path("memory_maintenance.md")

    def ensure_memory_maintenance_memory(self) -> str:
        """
        Ensures a memory describing how memories should be maintained exists for this project,
        and returns the name to reference it by.

        Precedence:

        1. If a global copy exists at ``global/memory_maintenance``, return that name; no
           project copy is created (the global version takes precedence).
        2. Else if a project copy already exists, return its name unchanged.
        3. Else seed a project copy from the package-shipped template and return that name.

        Existing memory files are never overwritten; users may have customized them. To
        refresh from the shipped template, delete the existing memory first.

        :return: the bare name to reference the maintenance memory by (without the ``mem:``
            prefix); either ``"global/memory_maintenance"`` or ``"memory_maintenance"``.
        :raises FileNotFoundError: if the shipped template is missing on disk.
        :raises AssertionError: if this manager has no associated project directory.
        """
        global_name = f"{self.GLOBAL_TOPIC}/{self.MEMORY_MAINTENANCE_NAME}"
        if self.get_memory_file_path(global_name).exists():
            return global_name
        if self.get_memory_file_path(self.MEMORY_MAINTENANCE_NAME).exists():
            return self.MEMORY_MAINTENANCE_NAME

        # seed a project copy from the shipped template
        template_path = self._MEMORY_MAINTENANCE_TEMPLATE_PATH
        if not template_path.exists():
            raise FileNotFoundError(f"Memory maintenance template not found at {template_path}")
        content = template_path.read_text(encoding=self._encoding)
        self.save_memory(self.MEMORY_MAINTENANCE_NAME, content, is_tool_context=False)
        return self.MEMORY_MAINTENANCE_NAME

    def rename_references_to_memory(self, content: str, old_name: str, new_name: str) -> tuple[str, int]:
        r"""
        Replaces all occurrences of a memory reference (e.g. ``mem:foo``) in ``content`` with
        the reference to ``new_name``.

        Matches only references whose name is exactly ``old_name``: the match must not be
        embedded in a longer memory name. A memory name consists of the character class
        ``[A-Za-z0-9_\\-/]`` (alphanumerics, underscore, hyphen, slash for topic separation),
        which determines the boundary of the match. The surrounding delimiters (backticks,
        quotes, parentheses, whitespace, etc.) are intentionally unconstrained.

        :param content: the text to search through
        :param old_name: the memory name being renamed away from (without the ``mem:`` prefix)
        :param new_name: the memory name being renamed to (without the ``mem:`` prefix)
        :return: a tuple of (updated content, number of replacements made)
        """
        # define the character class that constitutes a memory name; matches inside such a run are not real references
        name_char = r"[A-Za-z0-9_\-/]"
        ref_old = self._add_reference_prefix(old_name)
        ref_new = self._add_reference_prefix(new_name)

        # build a pattern that anchors the reference on both sides so it cannot be embedded inside a longer name
        pattern = rf"(?<!{name_char}){re.escape(ref_old)}(?!{name_char})"

        # use a callable replacement to avoid backreference interpretation of characters in ref_new
        return re.subn(pattern, lambda _m: ref_new, content)

    def _resolve_memory_path(self, base_dir: Path, parts: Sequence[str]) -> Path:
        """
        Builds the ``*.md`` path for ``parts`` under ``base_dir`` and guarantees the result stays
        inside ``base_dir``. No directory is created: a write creates the parent directories once
        its checks have passed, so a refused name leaves nothing on disk.

        The containment check is a defense-in-depth backstop for :meth:`get_memory_file_path`'s
        up-front segment validation: even if a crafted name slipped through, the built path must
        never escape the memories sandbox (which would let an agent read/write/delete arbitrary
        files). It is deliberately *lexical* (``normpath``, no symlink resolution): directory
        symlinks placed inside the memories folder are a supported way to share memories (e.g. a
        monorepo symlinking each submodule's memory dir), and those must keep resolving to their
        targets at I/O time.
        """
        filename = f"{parts[-1]}.md"
        subdir = base_dir if len(parts) == 1 else base_dir.joinpath(*parts[:-1])
        candidate = subdir / filename
        base_norm = Path(os.path.normpath(base_dir))
        if not Path(os.path.normpath(candidate)).is_relative_to(base_norm):
            raise ValueError("Memory name resolves outside the memories directory.")
        return candidate

    def get_memory_file_path(self, name: str) -> Path:
        name = self._sanitize_name(name)
        parts = name.split("/")

        if ".." in parts:
            raise ValueError("Memory name cannot contain '..' segments.")

        # Reject absolute names and empty path segments: pathlib discards the base directory when
        # joined with an absolute path (e.g. "/etc/cron.d/backdoor" would reset to "/etc/cron.d"),
        # letting a memory name escape the sandbox. A leading "/" produces an empty first segment.
        if os.path.isabs(name) or "" in parts:
            raise ValueError("Memory name cannot be absolute or contain empty path segments.")

        if self._is_global(name):
            if name == self.GLOBAL_TOPIC:
                raise ValueError(
                    f'Bare "{self.GLOBAL_TOPIC}" is not a valid memory name. Use "{self.GLOBAL_TOPIC}/<name>" to address a global memory.'
                )
            # Strip "global/" prefix and resolve against global dir
            sub_name = name[len(self.GLOBAL_TOPIC) + 1 :]
            return self._resolve_memory_path(self._global_memory_dir, sub_name.split("/"))

        # Project-local memory
        assert self._project_memory_dir is not None, "Project dir was not passed at initialization"
        return self._resolve_memory_path(self._project_memory_dir, parts)

    def _check_write_access(self, name: str, is_tool_context: bool) -> None:
        # in tool context, memories can be read-only
        if is_tool_context and self._is_read_only_memory(name):
            raise PermissionError("Attempted to write to a read_only memory.")

    @_without_paths_in_os_errors
    def load_memory(self, name: str) -> str:
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        memory_file_path = self.get_memory_file_path(name)
        if not memory_file_path.exists():
            raise FileNotFoundError("Memory not found.")
        with open(memory_file_path, encoding=self._encoding) as f:
            return f.read()

    @_without_paths_in_os_errors
    def save_memory(self, name: str, content: str, is_tool_context: bool, *, scan_for_secrets: bool = True) -> str:
        """
        :param name: the memory name
        :param content: the memory's full new content
        :param is_tool_context: whether the write comes from a tool, for read-only enforcement
        :param scan_for_secrets: whether to check the write with :class:`MemorySecretScanner`, together with the name
            of a memory that does not exist yet. Pass False only for a rewrite that changes nothing but ``mem:``
            references, under a name that was already checked.
        :return: a confirmation message
        :raises MemorySecretFoundError: if the content, or a new memory's name, adds what looks like a secret
        :raises MemorySecretScanError: if the secret scanner fails
        """
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        self._check_write_access(name, is_tool_context)
        memory_file_path = self.get_memory_file_path(name)
        if scan_for_secrets and MemorySecretScanner.is_enabled():
            scanner = MemorySecretScanner()
            old_content = None
            try:
                is_new_memory = not memory_file_path.exists()
            except OSError:
                # a name the file system cannot hold makes no memory, and its scan must come before the write fails on it
                is_new_memory = True
            if not is_new_memory:
                try:
                    # no newline translation, so that the old content compares equal to new content that spells its newlines alike
                    with open(memory_file_path, encoding=self._encoding, newline="") as f:
                        old_content = f.read()
                except UnicodeDecodeError:
                    # an undecodable memory gives no baseline, so every finding in the new content counts as added
                    pass
            else:
                scanner.check(None, name)
            scanner.check(old_content, content)
        memory_file_path.parent.mkdir(parents=True, exist_ok=True)
        write_file_atomic(str(memory_file_path), content, encoding=self._encoding)
        return f"Memory {name} written."

    class MemoriesList:
        def __init__(self) -> None:
            self.memories: list[str] = []
            self.read_only_memories: list[str] = []

        def __len__(self) -> int:
            return len(self.memories) + len(self.read_only_memories)

        def add(self, memory_name: str, is_read_only: bool) -> None:
            if is_read_only:
                self.read_only_memories.append(memory_name)
            else:
                self.memories.append(memory_name)

        def extend(self, other: "MemoryManager.MemoriesList") -> None:
            self.memories.extend(other.memories)
            self.read_only_memories.extend(other.read_only_memories)

        def to_dict(self) -> dict[str, list[str]]:
            result = {}
            if self.memories:
                result["memories"] = sorted(self.memories)
            if self.read_only_memories:
                result["read_only_memories"] = sorted(self.read_only_memories)
            return result

        def get_full_list(self) -> list[str]:
            return sorted(self.memories + self.read_only_memories)

    @staticmethod
    def _iter_memory_files(search_dir: Path) -> Iterator[Path]:
        """Yields every ``*.md`` file under ``search_dir``, descending into symlinked directories.

        Directory symlinks must be followed so that memories shared via symlink are discovered
        (e.g. a monorepo whose ``.serena/memories`` folder symlinks each submodule's memory
        directory, making them addressable as ``<submodule>/<name>``). ``Path.rglob`` only
        follows symlinked directories from Python 3.13 onwards, via ``recurse_symlinks``; on
        3.11/3.12 it silently skips them, so we fall back to ``os.walk(followlinks=True)`` there.
        ``rglob`` is preferred when available as it is faster than ``os.walk``.
        """
        for root, _dirs, files in os.walk(search_dir, followlinks=True):
            for filename in files:
                if filename.endswith(".md"):
                    yield Path(root) / filename

    def _list_memories(self, search_dir: Path, base_dir: Path, prefix: str = "") -> MemoriesList:
        result = self.MemoriesList()
        if not search_dir.exists():
            return result
        for md_file in self._iter_memory_files(search_dir):
            rel = str(md_file.relative_to(base_dir).with_suffix("")).replace(os.sep, "/")
            memory_name = prefix + rel
            if self._is_ignored_memory(memory_name):
                continue
            result.add(memory_name, is_read_only=self._is_read_only_memory(memory_name))
        return result

    def list_global_memories(self, subtopic: str = "") -> MemoriesList:
        dir_path = self._global_memory_dir
        if subtopic:
            dir_path = dir_path / subtopic.replace("/", os.sep)
        return self._list_memories(dir_path, self._global_memory_dir, self.GLOBAL_TOPIC + "/")

    def list_project_memories(self, topic: str = "") -> MemoriesList:
        assert self._project_memory_dir is not None, "Project dir was not passed at initialization"
        dir_path = self._project_memory_dir
        if topic:
            dir_path = dir_path / topic.replace("/", os.sep)
        return self._list_memories(dir_path, self._project_memory_dir)

    def list_memories(self, topic: str = "") -> MemoriesList:
        """
        Lists all memories, optionally filtered by topic.
        If the topic is omitted, both global and project-specific memories are returned.
        """
        memories: MemoryManager.MemoriesList

        if topic:
            if self._is_global(topic):
                topic_parts = topic.split("/")
                subtopic = "/".join(topic_parts[1:])
                memories = self.list_global_memories(subtopic=subtopic)
            else:
                memories = self.list_project_memories(topic=topic)
        else:
            memories = self.list_project_memories()
            memories.extend(self.list_global_memories())

        return memories

    @_without_paths_in_os_errors
    def delete_memory(self, name: str, is_tool_context: bool) -> str:
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        self._check_write_access(name, is_tool_context)
        memory_file_path = self.get_memory_file_path(name)
        if not memory_file_path.exists():
            return "Memory not found."
        memory_file_path.unlink()
        return f"Memory {name} deleted."

    @_without_paths_in_os_errors
    def move_memory(self, old_name: str, new_name: str, is_tool_context: bool) -> str:
        """
        Rename or move a memory file.
        Moving between global and project scope (e.g. "global/foo" -> "bar") is supported.
        """
        old_name = self._sanitize_name(old_name)
        new_name = self._sanitize_name(new_name)
        self._check_not_ignored(old_name)
        self._check_not_ignored(new_name)
        self._check_write_access(old_name, is_tool_context)
        self._check_write_access(new_name, is_tool_context)

        old_path = self.get_memory_file_path(old_name)
        new_path = self.get_memory_file_path(new_name)

        if not old_path.exists():
            raise FileNotFoundError("Memory not found.")
        if new_path.exists():
            raise FileExistsError("A memory with the new name already exists.")

        new_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old_path, new_path)

        return f"Memory renamed from {old_name} to {new_name}."

    @_without_paths_in_os_errors
    def rename_memory_and_propagate_references(self, old_name: str, new_name: str, is_tool_context: bool) -> tuple[str, int]:
        """
        Renames a memory and updates every ``mem:OLD_NAME`` reference in the memories which
        accept writes in the given context.

        Memories whose content does not contain a reference to ``old_name`` are left
        untouched (no spurious mtime changes); those that do are rewritten via
        :meth:`save_memory`. References in a memory which does not accept writes (a read-only
        memory in a tool context) are not affected and remain reported as stale by
        :meth:`validate_referential_integrity`.
        The new name and every rewrite are checked with :class:`MemorySecretScanner` before
        anything is moved or written, so a refused rename changes nothing.

        :param old_name: the current memory name (the source of the rename)
        :param new_name: the target memory name
        :param is_tool_context: forwarded to :meth:`save_memory` for read-only enforcement
        :return: a tuple of (rename message returned by :meth:`move_memory`, total number of
            ``mem:`` reference occurrences rewritten in those memories).
        :raises MemorySecretFoundError: if the new name or a rewrite adds what looks like a secret
        :raises MemorySecretScanError: if the secret scanner fails
        """
        scanner = MemorySecretScanner()
        scanner.check(None, new_name)

        # compute and check every rewrite before the move; the read-only memories are excluded
        # in a tool context because writing to one would raise after the move was already
        # applied, leaving the memory graph half-updated
        memories_list = self.list_memories()
        source_names = sorted(memories_list.memories) if is_tool_context else memories_list.get_full_list()
        old_path = self.get_memory_file_path(old_name)
        rewrites: dict[str, str] = {}
        total_updates = 0
        for memory_name in source_names:
            content = self.load_memory(memory_name)
            updated_content, n_replacements = self.rename_references_to_memory(content, old_name, new_name)
            if n_replacements > 0:
                scanner.check(content, updated_content)
                # the renamed memory's own rewrite goes to its new name; it is found by its file and its resolved path,
                # since old_name may spell the listed name differently (a `./` segment, another case on a case-insensitive
                # file system, a directory symlink), while a hard link under another name is a memory of its own
                memory_path = self.get_memory_file_path(memory_name)
                is_renamed_memory = (
                    old_path.exists()
                    and memory_path.samefile(old_path)
                    and str(memory_path.resolve()).casefold() == str(old_path.resolve()).casefold()
                )
                rewrites[new_name if is_renamed_memory else memory_name] = updated_content
                total_updates += n_replacements

        renaming_message = self.move_memory(old_name, new_name, is_tool_context=is_tool_context)

        for memory_name, updated_content in rewrites.items():
            self.save_memory(memory_name, updated_content, is_tool_context=is_tool_context, scan_for_secrets=False)
        return renaming_message, total_updates

    @_without_paths_in_os_errors
    def edit_memory(
        self,
        name: str,
        needle: str,
        repl: str,
        mode: Literal["literal", "regex"],
        allow_multiple_occurrences: bool,
        is_tool_context: bool,
        regex_multiline: bool = True,
    ) -> str:
        """
        Edit a memory by replacing content matching a pattern.

        :param name: the memory name
        :param needle: the string or regex to search for
        :param repl: the replacement string
        :param mode: "literal" or "regex"
        :param allow_multiple_occurrences:
        :param is_tool_context: whether the call originates from a tool invocation (affects write-access checks)
        :param regex_multiline: whether to apply multi-line regex matching, enabling the flags re.DOTALL and re.MULTILINE
        """
        name = self._sanitize_name(name)
        self._check_not_ignored(name)
        self._check_write_access(name, is_tool_context)
        memory_file_path = self.get_memory_file_path(name)
        if not memory_file_path.exists():
            raise FileNotFoundError("Memory not found.")
        with open(memory_file_path, encoding=self._encoding) as f:
            original_content = f.read()
        replacer = ContentReplacer(mode=mode, allow_multiple_occurrences=allow_multiple_occurrences, regex_multiline=regex_multiline)
        needle_error = None
        try:
            updated_content = replacer.replace(original_content, needle, repl)
        except re.error as e:
            needle_error = f"The needle is not a valid regular expression (error at position {e.pos})."
        # raised outside the except block, so that the re.error, whose message quotes the needle's group names, is not
        # logged as this error's context
        if needle_error is not None:
            raise ValueError(needle_error) from None
        MemorySecretScanner().check(original_content, updated_content)
        write_file_atomic(str(memory_file_path), updated_content, encoding=self._encoding)
        return f"Memory {name} edited successfully."

    def validate_referential_integrity(
        self, include_unmarked: bool = True, include_fuzzy_matching: bool = True
    ) -> ReferentialIntegrityReport:
        """
        Validates referential integrity across this manager's memories.

        Thin wrapper around :meth:`MemoryReferenceAnalyzer.validate_referential_integrity`;
        see that method for the full description of behavior and parameters.
        """
        return MemoryReferenceAnalyzer(self).validate_referential_integrity(
            include_unmarked=include_unmarked,
            include_fuzzy_matching=include_fuzzy_matching,
        )

    def auto_prefix_bare_references(
        self,
        include_flat_names: bool = False,
        include_read_only: bool = False,
        include_global: bool = False,
        dry_run: bool = False,
    ) -> AutofixReport:
        """
        Rewrites bare occurrences of existing memory names to include the ``mem:`` prefix.

        Thin wrapper around :meth:`MemoryReferenceAnalyzer.auto_prefix_bare_references`;
        see that method for the full description of behavior and parameters.
        """
        return MemoryReferenceAnalyzer(self).auto_prefix_bare_references(
            include_flat_names=include_flat_names,
            include_read_only=include_read_only,
            include_global=include_global,
            dry_run=dry_run,
        )
