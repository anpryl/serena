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

    _State = tuple[int, int, int, int]
    """
    modification time, time of the last status change, size and inode
    """
    _CLOCK_TOLERANCE_NS = 50 * 10**6
    """
    by how much the time of a change, which the file system takes from a coarser clock, can lie before the actual time
    """

    def __init__(self) -> None:
        self._reported_states: dict[str, WatchedFiles._State | None] = {}
        """
        the state of each file that the server knows; None if it is uncertain which one it knows
        """
        self._reported_states_lock = threading.Lock()
        self._report_lock = threading.Lock()

    @staticmethod
    def _get_state(path: str) -> _State | None:
        """
        :return: the state; None if the file does not exist
        """
        try:
            status = os.stat(path)
        except OSError:
            return None
        return status.st_mtime_ns, status.st_ctime_ns, status.st_size, status.st_ino

    def register(self, params: dict[str, Any], is_relevant: Callable[[str], bool], server_start_time_ns: int) -> None:
        """
        Adds the files that a language server names in a `client/registerCapability` request.

        :param params: the request's parameters
        :param is_relevant: tells whether the file with the given absolute path is to be added
        :param server_start_time_ns: when the server was started. It read a file before it asked to watch it, so it certainly knows the
            present state only if the file did not change since then.
        """
        for registration in params.get("registrations", []):
            if registration.get("method") != "workspace/didChangeWatchedFiles":
                continue
            for watcher in (registration.get("registerOptions") or {}).get("watchers", []):
                path = watcher.get("globPattern")
                if isinstance(path, str) and os.path.isabs(path) and "*" not in path and is_relevant(path):
                    state = self._get_state(path)
                    if state is not None and state[1] >= server_start_time_ns - self._CLOCK_TOLERANCE_NS:
                        state = None
                    with self._reported_states_lock:
                        self._reported_states.setdefault(path, state)

    def report_changes(self, send: Callable[[list[FileEvent]], None]) -> None:
        """
        Reports the files that changed since they were last reported. A concurrent call returns only after the report was sent.

        A missing file is not reported until it exists again: it is usually about to be generated anew, and a server that is told of
        the deletion fails to load the project and then no longer follows the file.

        :param send: sends the events to the language server; if it raises an exception, the changes are reported again by the next call
        """
        with self._report_lock:
            # detect changes
            with self._reported_states_lock:
                reported_states = dict(self._reported_states)
            changed_states = {}
            for path, reported_state in reported_states.items():
                state = self._get_state(path)
                if state is not None and state != reported_state:
                    changed_states[path] = state

            # report them
            if changed_states:
                send([{"uri": Path(path).as_uri(), "type": FileChangeType.Changed} for path in changed_states])
                with self._reported_states_lock:
                    self._reported_states.update(changed_states)
