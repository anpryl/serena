"""
The process in which regular expressions are matched, so that a match can be aborted by ending the process.
It is run as a script and therefore imports the standard library only.

It answers each pickled request, ``time_limit`` and the arguments of :func:`find_matches`, on its standard input by a pickled
``(True, matches)`` or ``(False, exception)`` on its standard output, after announcing itself by ``None``.
"""

import pickle
import re
import signal
import sys


def _contains_further_match(pattern: re.Pattern[str], match: re.Match[str]) -> bool:
    """
    :return: whether a match that spans several lines contains a further match, which indicates that it covers more than
        intended, e.g. ``start.*?end`` in ``start A⏎start B⏎end``. A further match that merely lacks leading whitespace of
        the match is no such indication, because it covers the same content.
    """
    text, start, end = match.string, match.start(), match.end()
    if text.find("\n", start, end) < 0:
        return False
    content_start = start + len(match.group()) - len(match.group().lstrip())
    further = pattern.search(text, start + 1, end)
    if further is not None and further.start() <= content_start and further.end() == end:
        # disregard the shorter indentations of the same content
        further = pattern.search(text, content_start + 1, end) if content_start < end else None
    return further is not None


def find_matches(pattern: str, flags: int, text: str, detect_over_matches: bool) -> list[tuple[tuple[tuple[int, int], ...], bool]]:
    """
    :param pattern: the regular expression
    :param flags: the flags of ``re``
    :param text: the text to search
    :param detect_over_matches: whether to check if a match contains a further match, which costs up to two searches per match
    :return: for each non-overlapping match, the spans of the match and its groups (``(-1, -1)`` for a group that did not
        participate), and whether the match contains a further match and thus probably covers more than intended
    """
    compiled = re.compile(pattern, flags)
    return [(match.regs, detect_over_matches and _contains_further_match(compiled, match)) for match in compiled.finditer(text)]


def _serve() -> None:
    requests, responses = sys.stdin.buffer, sys.stdout.buffer
    pickle.dump(None, responses)
    responses.flush()
    while True:
        try:
            time_limit, arguments = pickle.load(requests)
        except EOFError:
            return

        # end this process even if the requesting one, which normally does so, is gone
        if hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, time_limit + 1)
        try:
            response = (True, find_matches(*arguments))
        except Exception as e:
            response = (False, e)
        if hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0)

        pickle.dump(response, responses)
        responses.flush()


if __name__ == "__main__":
    _serve()
