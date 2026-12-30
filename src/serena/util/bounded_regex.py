"""
Matching of regular expressions within a time limit
"""

import pickle
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from serena.util import regex_worker
from solidlsp.util.subprocess_util import subprocess_kwargs


class RegexMatchingError(ValueError):
    """
    An expression that is valid but could not be matched
    """


class RegexTimeLimitExceededError(RegexMatchingError):
    """
    An expression whose matching was aborted because it exceeded the time limit
    """

    def __init__(self, pattern: str, time_limit_seconds: float):
        super().__init__(
            f"Matching the regular expression {pattern!r} exceeded the time limit of {time_limit_seconds:g} seconds. "
            r"It probably backtracks: a repetition within a repeated group, e.g. `(?:.*\n)*?`, can match a text in exponentially "
            r"many ways, all the more if `.` also matches line breaks, which is the default. "
            r"Write `[^\n]*` for the remainder of a line, or a plain `.*?` to span several lines."
        )


@dataclass(frozen=True)
class BoundedMatch:
    """
    A match of a :class:`BoundedPattern`, with the interface of ``re.Match`` as far as it is provided
    """

    string: str
    spans: tuple[tuple[int, int], ...]
    """the spans of the match and its groups, ``(-1, -1)`` for a group that did not participate"""
    contains_further_match: bool
    """whether the match probably covers more than intended (see :func:`regex_worker.find_matches`)"""

    @property
    def text(self) -> str:
        return self.string[self.start() : self.end()]

    def start(self, group: int = 0) -> int:
        return self.spans[group][0]

    def end(self, group: int = 0) -> int:
        return self.spans[group][1]

    def group(self, group: int = 0) -> str | None:
        start, end = self.spans[group]
        return None if start < 0 else self.string[start:end]

    def groups(self) -> tuple[str | None, ...]:
        return tuple(self.group(i) for i in range(1, len(self.spans)))


class _WorkerProcess:
    """
    The process that matches expressions for this one. It is started when it is first needed, serves one request at a time,
    is ended when a request exceeds its time limit, and ends by itself when this process does.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None

    def _start(self) -> subprocess.Popen[bytes]:
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", regex_worker.__file__],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess_kwargs().get("creationflags", 0),
        )
        self._process = process
        self._receive(process)
        return process

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            process.kill()
            process.communicate()

    @staticmethod
    def _receive(process: subprocess.Popen[bytes]) -> Any:
        assert process.stdout is not None
        return pickle.load(process.stdout)

    def find_matches(self, pattern: str, flags: int, text: str, time_limit: float) -> list[tuple[tuple[tuple[int, int], ...], bool]]:
        """
        Applies :func:`regex_worker.find_matches`.

        :param time_limit: the time limit, in seconds, which does not include the start of the process
        """
        with self._lock:
            is_expired = threading.Event()
            timer: threading.Timer | None = None
            try:
                process = self._process
                if process is None or process.poll() is not None:
                    process = self._start()

                # end the process once the time limit is exceeded, which ends the wait for its response
                def expire() -> None:
                    is_expired.set()
                    process.kill()

                timer = threading.Timer(time_limit, expire)
                timer.daemon = True
                timer.start()

                assert process.stdin is not None
                pickle.dump((pattern, flags, text, time_limit), process.stdin)
                process.stdin.flush()
                is_success, result = self._receive(process)
            except (EOFError, OSError, pickle.UnpicklingError) as e:
                self._stop()
                if is_expired.is_set():
                    raise RegexTimeLimitExceededError(pattern, time_limit) from e
                raise RegexMatchingError(f"The process that matches regular expressions ended unexpectedly: {e!r}") from e
            finally:
                if timer is not None:
                    timer.cancel()
                    timer.join()
                if is_expired.is_set():
                    self._stop()

        if not is_success:
            raise result
        return result


class BoundedPattern:
    """
    A regular expression of ``re`` whose matching is aborted when it exceeds :attr:`TIME_LIMIT_SECONDS`.

    ``re`` holds the GIL while it matches and cannot be interrupted, so an expression that backtracks catastrophically
    would block the entire process. It is therefore matched in a process of its own.
    """

    TIME_LIMIT_SECONDS = 10.0

    _worker = _WorkerProcess()

    def __init__(self, pattern: str, flags: int = 0, is_literal: bool = False):
        """
        :param pattern: the regular expression, or a literal text
        :param flags: the flags of ``re``
        :param is_literal: whether the pattern is a literal text, which cannot backtrack and is matched in this process
        :raises re.error: if the regular expression is not valid
        """
        self._pattern = re.escape(pattern) if is_literal else pattern
        self._flags = int(flags)
        self._is_literal = is_literal
        re.compile(self._pattern, self._flags)

    def finditer(self, text: str) -> list[BoundedMatch]:
        """
        :param text: the text to search
        :return: all non-overlapping matches
        """
        if self._is_literal:
            matches = regex_worker.find_matches(self._pattern, self._flags, text)
        else:
            matches = self._worker.find_matches(self._pattern, self._flags, text, self.TIME_LIMIT_SECONDS)
        return [BoundedMatch(text, spans, contains_further_match) for spans, contains_further_match in matches]

    def subn(self, replacement: Callable[[BoundedMatch], str], text: str) -> tuple[str, int]:
        """
        :param replacement: the function that provides the replacement of a match
        :param text: the text in which to replace all matches
        :return: the updated text and the number of replacements
        """
        matches = self.finditer(text)
        parts: list[str] = []
        position = 0
        for match in matches:
            parts += [text[position : match.start()], replacement(match)]
            position = match.end()
        return "".join([*parts, text[position:]]), len(matches)
