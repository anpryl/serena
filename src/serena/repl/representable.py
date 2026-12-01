"""
The representation protocol through which objects returned from REPL code are rendered for the LLM.
"""

# SPDX-License-Identifier: GPL-3.0-or-later

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from serena.util.text_utils import TextOutputUtils

if TYPE_CHECKING:
    from serena.agent import SerenaAgent


T = TypeVar("T")


class Renderer(Generic[T], ABC):
    def __init__(self, agent: "SerenaAgent", max_answer_chars: int = -1):
        """
        :param agent: the agent, from which the configured default length limit is taken (the agent itself is not
            retained, such that results remain picklable)
        :param max_answer_chars: the maximum number of characters; -1 for the configured default
        """
        self._default_max_answer_chars = agent.serena_config.default_max_tool_answer_chars
        self._max_answer_chars = max_answer_chars

    def _limit_length(
        self,
        result: str,
        shortened_result_factories: list[Callable[[], str]] | None = None,
        note: str | None = None,
    ) -> str:
        """Limit the length of the result string, optionally trying progressively shorter versions.

        :param result: the full result string
        :param shortened_result_factories: optional list of closures, each producing a progressively shorter
            version of the result. They are tried in order until one fits within ``max_answer_chars``.
        :param note: a statement to append to the result, whose first line must be a complete statement on its own.
            The combined text stays within the limit: if the result cannot leave room for the whole note, only the
            note's first line is appended; if not even that leaves room, the answer is the note's first line, cut to
            the limit.
        :return: the result string, potentially replaced by a shortened version
        """
        max_answer_chars = self._get_max_answer_chars()
        if note is None:
            return TextOutputUtils.limit_length(
                result=result, max_answer_chars=max_answer_chars, shortened_result_factories=shortened_result_factories
            )

        first_line = note.split("\n", 1)[0]
        for appended_note in (note, first_line):
            max_result_chars = max_answer_chars - len(appended_note) - 1
            if max_result_chars <= 0:
                continue
            limited_result = TextOutputUtils.limit_length(
                result=result, max_answer_chars=max_result_chars, shortened_result_factories=shortened_result_factories
            )
            if len(limited_result) <= max_result_chars:
                return f"{limited_result}\n{appended_note}"
        return first_line[:max_answer_chars]

    def _get_max_answer_chars(self) -> int:
        """
        :return: the effective maximum number of characters, resolving the default from the configuration
        """
        max_answer_chars = self._default_max_answer_chars if self._max_answer_chars == -1 else self._max_answer_chars
        if max_answer_chars <= 0:
            raise ValueError(f"max_answer_chars must be positive; got: {max_answer_chars=}")
        return max_answer_chars

    def _to_json(self, x: Any) -> str:
        return TextOutputUtils.to_json(x)

    @abstractmethod
    def render(self, obj: T) -> str:
        """
        :return: a textual representation of this object for the LLM
        """


class Representable(ABC):
    """
    An object which can render itself as a string suitable for consumption by an LLM.
    """

    @abstractmethod
    def represent(self) -> str:
        """
        :return: a textual representation of this object for the LLM
        """


class RepresentableViaRenderer(Representable):
    """
    A representable object which uses a renderer to render itself.
    """

    def __init__(self, renderer: Renderer):
        self._renderer = renderer

    def represent(self) -> str:
        return self._renderer.render(self)


class JsonObject(RepresentableViaRenderer):
    """
    A JSON-serializable result (dict, list, etc.) which is rendered as JSON, subject to length limitation.
    """

    def __init__(self, data: Any, renderer: "JsonObjectRenderer"):
        """
        :param data: the JSON-serializable data
        :param renderer: the renderer to use for representing the data
        """
        super().__init__(renderer)
        self.data = data

    data: Any
    """the JSON-serializable data (dict, list, etc.)"""


class JsonObjectRenderer(Renderer[JsonObject]):
    def render(self, obj: JsonObject) -> str:
        return self._limit_length(self._to_json(obj.data))
