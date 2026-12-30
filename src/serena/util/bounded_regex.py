"""
Matching of regular expressions within a time limit
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import regex


class RegexTimeLimitExceededError(ValueError):
    """
    An expression whose matching was aborted because it exceeded the time limit
    """

    def __init__(self, pattern: str, time_limit_seconds: float):
        super().__init__(
            f"Matching the regular expression {pattern!r} exceeded the time limit of {time_limit_seconds:g} seconds. "
            r"The expression backtracks: `.` also matches line breaks, so a repeated group such as `(?:.*\n)*?` can match a text "
            r"in exponentially many ways. Write `[^\n]*` for the remainder of a line, or a plain `.*?` to span several lines."
        )


class BoundedPattern:
    """
    A compiled regular expression with the syntax and semantics of ``re``, each of whose operations is aborted
    when it exceeds :attr:`TIME_LIMIT_SECONDS`.

    ``re`` holds the GIL while it matches and cannot be interrupted, so an expression that backtracks catastrophically
    would block the entire process. The ``regex`` package supports a time limit, but extends the syntax of ``re``:
    it reads ``{e}`` as approximate matching and ``[[:x:]]`` as a POSIX class. These are escaped, as ``re`` takes them literally.
    """

    TIME_LIMIT_SECONDS = 10.0

    _SYNTAX_ELEMENT = re.compile(
        r"""
        \\N\{[^}]*\}                                            # a named character
        | \\.                                                   # an escape
        | \{(?:\d+(?:,\d*)?|,\d*)\}                             # a repetition
        | (?P<set> \[\^?\]? (?:\\N\{[^}]*\} | \\. | [^\]\\])* \] )
        | (?P<literal_brace> \{ )
        """,
        re.VERBOSE | re.DOTALL,
    )
    _SET_ELEMENT = re.compile(r"\\.|\[", re.DOTALL)

    def __init__(self, pattern: str, flags: int = 0):
        """
        :param pattern: the regular expression
        :param flags: the flags of ``re`` with which to compile it
        :raises re.error: if ``re`` does not accept the expression
        """
        re.compile(pattern, flags)
        self._pattern = pattern
        self._compiled = regex.compile(self._SYNTAX_ELEMENT.sub(self._escape_extension, pattern), int(flags) | regex.VERSION0)

    @classmethod
    def _escape_extension(cls, element: re.Match[str]) -> str:
        text = element.group()
        if element.group("literal_brace"):
            return "\\{"
        if element.group("set"):
            return "[" + cls._SET_ELEMENT.sub(lambda m: "\\[" if m.group() == "[" else m.group(), text[1:])
        return text

    def finditer(self, text: str) -> list[re.Match[str]]:
        """
        :param text: the text to search
        :return: all non-overlapping matches
        """
        with self._time_limit():
            return list(self._compiled.finditer(text, timeout=self.TIME_LIMIT_SECONDS))

    def subn(self, replacement: Callable[[re.Match[str]], str], text: str) -> tuple[str, int]:
        """
        :param replacement: the function that provides the replacement of a match
        :param text: the text in which to replace all matches
        :return: the updated text and the number of replacements
        """
        with self._time_limit():
            return self._compiled.subn(replacement, text, timeout=self.TIME_LIMIT_SECONDS)

    def matches_again_within(self, match: re.Match[str]) -> bool:
        """
        :param match: a match of this expression
        :return: whether the match spans several lines and contains a further match, which indicates that it covers more
            than intended, e.g. ``start.*?end`` in ``start A⏎start B⏎end``. A further match that merely lacks leading
            whitespace of the match is no indication, because it covers the same content.
        """
        matched_text = match.group()
        if "\n" not in matched_text or matched_text.isspace():
            return False
        content_start = match.start() + len(matched_text) - len(matched_text.lstrip())
        with self._time_limit():
            return self._compiled.search(match.string, content_start + 1, match.end(), timeout=self.TIME_LIMIT_SECONDS) is not None

    @contextmanager
    def _time_limit(self) -> Iterator[None]:
        try:
            yield
        except TimeoutError as e:
            raise RegexTimeLimitExceededError(self._pattern, self.TIME_LIMIT_SECONDS) from e
