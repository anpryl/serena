# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import os
import stat
from typing import TYPE_CHECKING, Any

from solidlsp.ls_config import FilenameMatcher, LanguageServerIdLike, LanguageServerRegistry

if TYPE_CHECKING:
    from serena.config.serena_config import SerenaConfig

log = logging.getLogger(__name__)


class LanguageServerResolver:
    """
    Maps a file to the language server that serves it, from the file's name, the source file matchers of the
    registered language servers, the file extensions configured for them and their priorities. The file itself is read
    only if its name has no extension: such a script is mapped by its shebang line.

    The candidates are the registered language servers with a positive priority. A file is served by the candidate
    with the highest priority that accepts the file; candidates of equal priority are ordered as in the registry.
    """

    _FILE_FILTER_SETTING = "file_filter"
    """
    the key of the language-server-specific setting that lists further file extensions of a language server's sources
    """

    def __init__(
        self,
        registry: LanguageServerRegistry,
        serena_config: "SerenaConfig",
        ls_specific_settings: dict[str, Any] | None = None,
        project_root: str | None = None,
    ) -> None:
        """
        :param registry: the registry whose language servers are the candidates
        :param serena_config: the configuration that determines the candidates' priorities
        :param ls_specific_settings: the language-server-specific settings that apply, by language server key; the
            extensions in a language server's `file_filter` setting are accepted in addition to its matcher's
        :param project_root: the directory that the resolved relative paths are relative to; if None, files are mapped by
            their names alone
        """
        self._project_root = project_root
        priorities = {ls_id: serena_config.get_ls_priority(ls_id) for ls_id in registry.iter_registered_ls_ids()}
        self._priorities = {ls_id: priority for ls_id, priority in priorities.items() if priority > 0}
        self._candidates = sorted(self._priorities, key=lambda ls_id: -self._priorities[ls_id])
        self._configured_extensions = self._read_configured_extensions(self._candidates, ls_specific_settings or {})
        self._candidates_by_suffix: dict[str, list[LanguageServerIdLike]] | None = None
        self._reported_ties: set[tuple[str, str]] = set()
        self._shebang_candidates = [ls_id for ls_id in self._candidates if ls_id.get_source_fn_matcher().shebang_interpreters]
        self._shebang_interpreters: dict[str, tuple[tuple[int, ...], str | None]] = {}
        """by path, the state of the file when it was read, and the interpreter that its shebang line named"""

    @classmethod
    def _read_configured_extensions(
        cls, candidates: list[LanguageServerIdLike], ls_specific_settings: dict[str, Any]
    ) -> dict[LanguageServerIdLike, tuple[str, ...]]:
        result: dict[LanguageServerIdLike, tuple[str, ...]] = {}
        for ls_id in candidates:
            extensions = (ls_specific_settings.get(ls_id.get_key()) or {}).get(cls._FILE_FILTER_SETTING) or []
            if extensions:
                result[ls_id] = tuple(extensions)
        return result

    @staticmethod
    def _suffix(name: str) -> str:
        return name.rsplit(".", 1)[-1].lower()

    def _get_extensions(self, ls_id: LanguageServerIdLike) -> list[str]:
        return [*ls_id.get_source_fn_matcher().file_extensions, *self._configured_extensions.get(ls_id, ())]

    def _accepts(self, ls_id: LanguageServerIdLike, name: str) -> bool:
        return ls_id.get_source_fn_matcher().is_relevant_filename(name) or name.endswith(self._configured_extensions.get(ls_id, ()))

    def _get_candidates_by_suffix(self) -> dict[str, list[LanguageServerIdLike]]:
        index = self._candidates_by_suffix
        if index is None:
            index = {}
            for ls_id in self._candidates:
                for suffix in sorted({self._suffix(ext) for ext in self._get_extensions(ls_id)}):
                    index.setdefault(suffix, []).append(ls_id)
            self._candidates_by_suffix = index
        return index

    def _match_shebang(self, relative_path: str) -> list[LanguageServerIdLike]:
        """
        :param relative_path: the path of a file
        :return: the candidates, by descending priority, whose interpreter the shebang line of the file names; none if
            the file's name has an extension
        """
        if self._project_root is None or os.path.splitext(os.path.basename(relative_path))[1]:
            return []
        interpreter = self._get_shebang_interpreter(os.path.join(self._project_root, relative_path))
        if interpreter is None:
            return []
        return [ls_id for ls_id in self._shebang_candidates if interpreter in ls_id.get_source_fn_matcher().shebang_interpreters]

    def _get_shebang_interpreter(self, path: str) -> str | None:
        """
        :return: the interpreter that the file's shebang line names, or None if there is none. The file is read again only
            after it changed, as every poll for changed files asks for every file without an extension.
        """
        try:
            status = os.stat(path)
        except OSError:
            return None
        if not stat.S_ISREG(status.st_mode):
            return None
        state = (status.st_mtime_ns, status.st_ctime_ns, status.st_ino, status.st_size)
        known = self._shebang_interpreters.get(path)
        if known is None or known[0] != state:
            known = self._shebang_interpreters[path] = state, FilenameMatcher.read_shebang_interpreter(path)
        return known[1]

    def resolve(self, relative_path: str) -> LanguageServerIdLike | None:
        """
        :param relative_path: the path of a file, relative to the project root or absolute
        :return: the language server that serves the file, or None if no candidate accepts it
        """
        name = os.path.basename(relative_path)
        candidates = self._get_candidates_by_suffix().get(self._suffix(name), [])
        matches = [ls_id for ls_id in candidates if self._accepts(ls_id, name)] or self._match_shebang(relative_path)
        if not matches:
            return None
        chosen = matches[0]
        if len(matches) > 1 and self._priorities[matches[1]] == self._priorities[chosen]:
            self._report_tie(chosen, matches[1], name)
        return chosen

    def _report_tie(self, chosen: LanguageServerIdLike, runner_up: LanguageServerIdLike, name: str) -> None:
        tie = (chosen.get_key(), runner_up.get_key())
        if tie in self._reported_ties:
            return
        self._reported_ties.add(tie)
        log.warning(
            "Files such as %s match the language servers %s and %s, which have equal priority; using %s. "
            "Set ls_priorities in the Serena configuration to choose the other.",
            name,
            chosen.get_key(),
            runner_up.get_key(),
            chosen.get_key(),
        )

    def code_extensions(self) -> list[str]:
        """
        :return: the sorted file extensions that some candidate accepts
        """
        return sorted({ext for ls_id in self._candidates for ext in self._get_extensions(ls_id)})

    def describe_unused(self, ls_id: LanguageServerIdLike) -> str | None:
        """
        :param ls_id: a language server
        :return: a statement that the language server serves none of the files it accepts, naming the servers that serve
            them instead and the `ls_priorities` setting that makes it serve them; None if it serves some of them
        """
        chosen_by_extension = {ext: self.resolve(f"file{ext}") for ext in self._get_extensions(ls_id)}
        if ls_id in chosen_by_extension.values():
            return None
        chosen = {chosen_ls_id for chosen_ls_id in chosen_by_extension.values() if chosen_ls_id is not None}
        required_priority = max((self._priorities[chosen_ls_id] for chosen_ls_id in chosen), default=0) + 1
        served_by = ", ".join(sorted(chosen_ls_id.get_key() for chosen_ls_id in chosen)) or "no language server"
        return (
            f"The language server {ls_id.get_key()} serves none of its files, which are served by {served_by}. "
            f"Set `ls_priorities: {{{ls_id.get_key()}: {required_priority}}}` in the global Serena configuration to use it."
        )
