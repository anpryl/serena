"""
Matching of regular expressions within a time limit
"""

import pickle
import re
import subprocess
import sys
import threading
import time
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
    """whether the match probably covers more than intended (see :func:`regex_worker.find_matches`); False if not checked"""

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

    _START_LIMIT_SECONDS = 60.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None

    def _start(self) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [sys.executable, "-I", "-S", regex_worker.__file__],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess_kwargs().get("creationflags", 0),
        )

    @staticmethod
    def _stop(process: subprocess.Popen[bytes]) -> None:
        process.kill()
        try:
            # an interrupted poll() leaves the process object locked for good, so that an unlimited wait would never return
            process.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            pass

    @staticmethod
    def _exchange(process: subprocess.Popen[bytes], request: Any, time_limit: float) -> Any:
        """
        Sends a request, if any, and waits for the response.

        :raises TimeoutError: if the time limit was exceeded
        """
        assert process.stdin is not None and process.stdout is not None
        is_expired = threading.Event()

        def expire() -> None:
            is_expired.set()
            process.kill()

        response = None
        deadline = time.monotonic() + time_limit
        timer = threading.Timer(time_limit, expire)
        timer.daemon = True
        try:
            timer.start()
            if request is not None:
                pickle.dump(request, process.stdin)
                process.stdin.flush()
            response = pickle.load(process.stdout)
        except (EOFError, OSError, pickle.UnpicklingError) as e:
            if not is_expired.is_set() and time.monotonic() < deadline:
                raise RegexMatchingError(f"The process that matches regular expressions ended unexpectedly: {e!r}") from e
        finally:
            timer.cancel()
            if timer.is_alive():
                timer.join()
        if is_expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError
        return response

    def find_matches(self, *arguments: Any, time_limit: float) -> list[tuple[tuple[tuple[int, int], ...], bool]]:
        """
        Applies :func:`regex_worker.find_matches`.

        :param arguments: the arguments of the function
        :param time_limit: the time limit, in seconds, which does not include the start of the process
        :raises TimeoutError: if the time limit was exceeded
        """
        with self._lock:
            # own the process until it has answered this request: after an exchange that was cut short, it would answer the
            # next request with the response to this one
            process, self._process = self._process, None
            try:
                if process is not None and process.poll() is not None:
                    self._stop(process)
                    process = None
                if process is None:
                    process = self._start()
                    try:
                        self._exchange(process, None, self._START_LIMIT_SECONDS)
                    except TimeoutError as e:
                        raise RegexMatchingError("The process that matches regular expressions did not start") from e
                is_success, result = self._exchange(process, (time_limit, arguments), time_limit)
            except BaseException:
                if process is not None:
                    self._stop(process)
                raise
            self._process = process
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

    def finditer(self, text: str, detect_over_matches: bool = False) -> list[BoundedMatch]:
        """
        :param text: the text to search
        :param detect_over_matches: whether to determine :attr:`BoundedMatch.contains_further_match`
        :return: all non-overlapping matches
        """
        arguments = (self._pattern, self._flags, text, detect_over_matches)
        if self._is_literal:
            matches = regex_worker.find_matches(*arguments)
        else:
            try:
                matches = self._worker.find_matches(*arguments, time_limit=self.TIME_LIMIT_SECONDS)
            except TimeoutError as e:
                raise RegexTimeLimitExceededError(self._pattern, self.TIME_LIMIT_SECONDS) from e
        return [BoundedMatch(text, spans, contains_further_match) for spans, contains_further_match in matches]

    def subn(self, replacement: Callable[[BoundedMatch], str], text: str) -> tuple[str, int]:
        """
        :param replacement: the function that provides the replacement of a match, whose
            :attr:`BoundedMatch.contains_further_match` is determined
        :param text: the text in which to replace all matches
        :return: the updated text and the number of replacements
        """
        matches = self.finditer(text, detect_over_matches=True)
        parts: list[str] = []
        position = 0
        for match in matches:
            parts += [text[position : match.start()], replacement(match)]
            position = match.end()
        return "".join([*parts, text[position:]]), len(matches)
