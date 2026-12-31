# SPDX-License-Identifier: MIT
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from solidlsp.lsp_protocol_handler.lsp_types import FileChangeType, FileEvent


class WatchedFiles:
    """
    The single files of which a language server asked to be told changes, such as the build configuration from which it loaded the
    project. Watchers with glob patterns are not covered.
    """

    _State = tuple[int, int, int] | None
    """
    modification time, size and inode; None if the file does not exist
    """
    _GLOB_CHARACTERS = frozenset("*?[]{}")

    def __init__(self) -> None:
        self._states: dict[str, WatchedFiles._State] = {}
        self._unreported_paths: set[str] = set()
        self._lock = threading.Lock()

    @staticmethod
    def _get_state(path: str) -> _State:
        try:
            status = os.stat(path)
        except OSError:
            return None
        return status.st_mtime_ns, status.st_size, status.st_ino

    def register(self, params: dict[str, Any], is_relevant: Callable[[str], bool]) -> None:
        """
        Adds the files that a language server names in a `client/registerCapability` request.

        :param params: the request's parameters
        :param is_relevant: tells whether the file with the given absolute path is to be added
        """
        for registration in params.get("registrations", []):
            if registration.get("method") != "workspace/didChangeWatchedFiles":
                continue
            for watcher in (registration.get("registerOptions") or {}).get("watchers", []):
                path = watcher.get("globPattern")
                if (
                    not isinstance(path, str)
                    or not os.path.isabs(path)
                    or self._GLOB_CHARACTERS.intersection(path)
                    or not is_relevant(path)
                ):
                    continue
                state = self._get_state(path)
                with self._lock:
                    if path not in self._states:
                        self._states[path] = state
                        self._unreported_paths.add(path)

    def detect_events(self) -> list[FileEvent]:
        """
        :return: the changes since the previous call. A file that was added since then counts as changed, as the server read it before
            it asked to watch it.
        """
        events: list[FileEvent] = []
        with self._lock:
            for path, previous_state in self._states.items():
                state = self._get_state(path)
                if state == previous_state and path not in self._unreported_paths:
                    continue
                if state is None:
                    change_type = FileChangeType.Deleted
                else:
                    change_type = FileChangeType.Changed if previous_state is not None else FileChangeType.Created
                self._states[path] = state
                events.append({"uri": Path(path).as_uri(), "type": change_type})
            self._unreported_paths.clear()
        return events
