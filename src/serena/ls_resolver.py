# SPDX-License-Identifier: GPL-3.0-or-later

import logging
import os
from typing import TYPE_CHECKING

from solidlsp.ls_config import LanguageServerIdLike, LanguageServerRegistry

if TYPE_CHECKING:
    from serena.config.serena_config import SerenaConfig

log = logging.getLogger(__name__)


class LanguageServerResolver:
    """
    Maps a file to the language server that serves it, from the file's name, the source file matchers of the
    registered language servers and their priorities only.

    The candidates are the registered language servers with a positive priority. A file is served by the candidate
    with the highest priority whose matcher accepts the file's name; candidates of equal priority are ordered as in
    the registry.
    """

    def __init__(self, registry: LanguageServerRegistry, serena_config: "SerenaConfig") -> None:
        """
        :param registry: the registry whose language servers are the candidates
        :param serena_config: the configuration that determines the candidates' priorities
        """
        priorities = {ls_id: serena_config.get_ls_priority(ls_id) for ls_id in registry.iter_registered_ls_ids()}
        self._priorities = {ls_id: priority for ls_id, priority in priorities.items() if priority > 0}
        self._candidates = sorted(self._priorities, key=lambda ls_id: -self._priorities[ls_id])
        self._candidates_by_suffix: dict[str, list[LanguageServerIdLike]] | None = None
        self._reported_ties: set[tuple[str, str]] = set()

    @staticmethod
    def _suffix(name: str) -> str:
        return name.rsplit(".", 1)[-1].lower()

    def _get_candidates_by_suffix(self) -> dict[str, list[LanguageServerIdLike]]:
        index = self._candidates_by_suffix
        if index is None:
            index = {}
            for ls_id in self._candidates:
                for suffix in sorted({self._suffix(ext) for ext in ls_id.get_source_fn_matcher().file_extensions}):
                    index.setdefault(suffix, []).append(ls_id)
            self._candidates_by_suffix = index
        return index

    def refresh(self) -> None:
        """
        Re-reads the file extensions of the candidates' matchers, which a language server may extend when it is created.
        """
        self._candidates_by_suffix = None

    def resolve(self, relative_path: str) -> LanguageServerIdLike | None:
        """
        :param relative_path: the path of a file; only its name is considered
        :return: the language server that serves the file, or None if no candidate accepts the file's name
        """
        name = os.path.basename(relative_path)
        candidates = self._get_candidates_by_suffix().get(self._suffix(name), [])
        matches = (ls_id for ls_id in candidates if ls_id.get_source_fn_matcher().is_relevant_filename(name))
        chosen = next(matches, None)
        if chosen is not None:
            runner_up = next(matches, None)
            if runner_up is not None and self._priorities[runner_up] == self._priorities[chosen]:
                self._report_tie(chosen, runner_up, name)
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
        return sorted({ext for ls_id in self._candidates for ext in ls_id.get_source_fn_matcher().file_extensions})
