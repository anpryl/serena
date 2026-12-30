# SPDX-License-Identifier: GPL-3.0-or-later

import math
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from types import TracebackType
from typing import Any, Protocol

import anyio
import anyio.abc
from anyio import to_thread
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from mcp_types import CONNECTION_CLOSED, CallToolResult, TextContent
from sensai.util import logging

from serena.config.serena_config import DEFAULT_FOLLOW_CWD_IDLE_TIMEOUT
from serena.router.call_target import CallTarget
from serena.router.project_facts import ProjectFacts, ProjectInspector
from serena.router.status_file import ChildState, ChildStatus, StatusFile
from serena.util.path_renderer import PathRenderer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChildOptions:
    """
    The launch options that every child Serena inherits from the router.
    """

    context: str
    """the built-in context name or the path of the context file"""
    modes: tuple[str, ...] = ()
    added_modes: tuple[str, ...] = ()
    language_backend: str | None = None
    tool_timeout: float | None = None
    """seconds within which a child itself ends every call, the wait behind its earlier calls included; None leaves it to
    the child's configuration"""
    log_level: str | None = None
    untrusted: bool = False
    """whether every child runs untrusted, whatever its project's trust (the router's own ``--untrusted``)"""

    _BOOTSTRAP = "from serena.cli import top_level; top_level()"

    def command(self, root: Path, trusted: bool = True) -> list[str]:
        """
        :param root: the real path of the project root the child is launched on
        :param trusted: whether the project may run project-defined programs; if not, the child is launched untrusted
        :return: the command line that starts a child Serena on the root, running on the router's own interpreter
            without the working directory on its module path
        """
        command = [
            sys.executable,
            "-P",
            "-c",
            self._BOOTSTRAP,
            "start-mcp-server",
            "--context",
            self.context,
            "--project",
            str(root),
            "--project-registry",
            "false",
            "--read-only-config",
            "true",
            "--agent-interface",
            "tools",
            "--enable-web-dashboard",
            "false",
            "--open-web-dashboard",
            "false",
            "--enable-gui-log-window",
            "false",
        ]
        if self.untrusted or not trusted:
            command.append("--untrusted")
        for mode in self.modes:
            command += ["--mode", mode]
        for mode in self.added_modes:
            command += ["--add-mode", mode]
        if self.language_backend is not None:
            command += ["--language-backend", self.language_backend]
        if self.tool_timeout is not None:
            command += ["--tool-timeout", str(self.tool_timeout)]
        if self.log_level is not None:
            command += ["--log-level", self.log_level]
        return command


class ChildFailedError(ToolError):
    """
    Raised when a child cannot be started or stops answering; the next call to its root starts a new child.
    """


@dataclass(frozen=True)
class AnswerLimits:
    """
    The times that decide when a child which does not answer counts as frozen.
    """

    grace: float = 10.0
    """seconds beyond the tool timeout after which a child is pinged, and between two pings"""
    ping_timeout: float = 15.0
    """seconds within which a child has to answer a ping"""


class Clock(Protocol):
    """
    The source of time for the pool's idle stop.
    """

    def now(self) -> float:
        """
        :return: seconds, on a clock that never goes back
        """
        ...


class MonotonicClock:
    def now(self) -> float:
        return monotonic()


@dataclass(frozen=True)
class ChildReply:
    """
    A child's answer to a call, with what the router knows about the child's project.
    """

    result: CallToolResult
    project_name: str
    activation_text: str


class _FreezeWatch:
    """
    Tells a frozen child from a busy one. A child is pinged while a request to it has been open for longer than the
    child's own tool timeout, and is frozen if it misses two such pings in a row: a busy child answers them, as neither
    its event loop nor the threads of its connection wait for its tools. A single miss may also stem from a pause of
    this process during the ping.
    """

    _MISSED_PINGS_OF_A_FROZEN_CHILD = 2

    def __init__(self, tool_timeout: float | None, limits: AnswerLimits):
        """
        :param tool_timeout: the child's own tool timeout; if None, the child has no known limit and never counts as frozen
        """
        self.request_limit = math.inf if tool_timeout is None else max(tool_timeout, 0) + limits.grace
        self._limits = limits
        self._open_since: dict[object, float] = {}

    @contextmanager
    def open_request(self) -> Iterator[None]:
        """
        :return: a context that spans one request to the child, from sending it to its answer
        """
        key = object()
        self._open_since[key] = anyio.current_time()
        try:
            yield
        finally:
            del self._open_since[key]

    async def wait_until_frozen(self, session: ClientSession) -> None:
        """
        Returns once the child is frozen, and never for a child that is not.
        """
        missed_pings = 0
        while True:
            now = anyio.current_time()
            due = min(self._open_since.values(), default=now) + self.request_limit
            if now < due:
                missed_pings = 0
                await anyio.sleep(due - now)
            elif missed_pings == self._MISSED_PINGS_OF_A_FROZEN_CHILD:
                return
            elif await self._answers_ping(session):
                missed_pings = 0
                await anyio.sleep(self._limits.grace)
            else:
                missed_pings += 1

    async def _answers_ping(self, session: ClientSession) -> bool:
        with anyio.move_on_after(self._limits.ping_timeout):
            # an error is an answer, too, or the end of the connection, which fails the open requests itself
            with suppress(MCPError):
                await session.send_ping()
            return True
        return False


class _ChildProcess:
    """
    One child Serena and its MCP client session. The process and the session live in a task of their own,
    since the transport's context must be exited by the task that entered it.
    """

    INITIAL_INSTRUCTIONS_TOOL_NAME = "initial_instructions"

    def __init__(
        self,
        root: Path,
        options: ChildOptions,
        trusted: bool,
        inspector: ProjectInspector | None,
        last_used: float,
        on_change: Callable[[], None],
        answer_limits: AnswerLimits,
    ):
        self.root = root
        self.trusted = trusted
        self.last_used = last_used
        self.active_calls = 0
        self.activation_text = ""
        self.facts = ProjectFacts(name=root.name)
        self._options = options
        self._inspector = inspector
        self._on_change = on_change
        self._freeze_watch = _FreezeWatch(options.tool_timeout, answer_limits)
        self._session: ClientSession | None = None
        self._ready = anyio.Event()
        self._stop = anyio.Event()
        self._failure: BaseException | None = None

    async def run(self) -> None:
        argv = self._options.command(self.root, self.trusted)
        parameters = StdioServerParameters(command=argv[0], args=argv[1:], env=dict(os.environ), cwd=self.root)
        log.info("Starting child Serena for %s", self.root)
        try:
            async with stdio_client(parameters) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session, anyio.create_task_group() as task_group:
                    task_group.start_soon(self._stop_when_frozen, session, task_group.cancel_scope)
                    with self._freeze_watch.open_request():
                        await session.initialize()
                        self.activation_text = await self._fetch_activation_text(session)
                    if self._inspector is not None:
                        self.facts = await to_thread.run_sync(self._inspector.inspect, self.root)
                    self._session = session
                    self._ready.set()
                    self._on_change()
                    await self._stop.wait()
                    task_group.cancel_scope.cancel()
        except Exception as e:
            self._failure = self._cause(e)
            log.error("Child Serena for %s failed: %s", self.root, self._failure)
        finally:
            self._session = None
            self._stop.set()
            self._ready.set()
            self._on_change()
            log.info("Child Serena for %s stopped", self.root)

    @staticmethod
    def _cause(error: BaseException) -> BaseException:
        """
        :return: the error that the task groups around the connection wrapped, or the given one if they hold several
        """
        while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
            error = error.exceptions[0]
        return error

    async def _stop_when_frozen(self, session: ClientSession, connection: anyio.CancelScope) -> None:
        """
        :param connection: the scope in which the connection is used; leaving it ends the process and fails the open calls
        """
        await self._freeze_watch.wait_until_frozen(session)
        log.error("Child Serena for %s is frozen; ending it", self.root)
        self._failure = TimeoutError(
            f"it is frozen (it answered neither a request within {self._freeze_watch.request_limit:.0f} s nor two pings) and is being ended; "
            "the next call starts a new one"
        )
        self.stop()
        connection.cancel()

    @classmethod
    async def _fetch_activation_text(cls, session: ClientSession) -> str:
        result = await session.call_tool(cls.INITIAL_INSTRUCTIONS_TOOL_NAME, {})
        return "".join(block.text for block in result.content if isinstance(block, TextContent))

    async def wait_until_ready(self) -> None:
        """
        :raises ChildFailedError: if the child did not come up
        """
        await self._ready.wait()
        if self._session is None:
            raise ChildFailedError(f"The Serena child for {self.root} could not be started: {self._failure or 'it exited'}")

    @property
    def is_running(self) -> bool:
        return self._session is not None and not self.is_stopped

    @property
    def is_stopped(self) -> bool:
        return self._stop.is_set()

    async def call_tool(self, name: str, arguments: dict[str, Any], caller_dir: Path) -> CallToolResult:
        """
        :raises ChildFailedError: if the child's connection is closed, as it is for a frozen child, which also marks the
            child as stopped
        """
        session = self._session
        if session is None:
            raise ChildFailedError(f"The Serena child for {self.root} is not running")
        try:
            with self._freeze_watch.open_request():
                return await session.call_tool(name, arguments, meta={PathRenderer.CALLER_DIR_META_KEY: str(caller_dir)})
        except (anyio.ClosedResourceError, anyio.BrokenResourceError) as e:
            self.stop()
            raise ChildFailedError(f"The Serena child for {self.root} stopped answering: {self._failure or repr(e)}") from e
        except MCPError as e:
            if e.code != CONNECTION_CLOSED:
                raise
            self.stop()
            raise ChildFailedError(f"The Serena child for {self.root} stopped answering: {self._failure or e}") from e

    @property
    def state(self) -> ChildState | None:
        """
        :return: the child's state for the status file, or None once it has stopped
        """
        if self._stop.is_set():
            return None
        if self._session is None:
            return ChildState.STARTING
        return ChildState.READY if self.active_calls > 0 else ChildState.IDLE

    def stop(self) -> None:
        self._stop.set()
        self._on_change()


class ChildPool:
    """
    The owner of all children: one per project root (by real path), started on first use, restarted on the
    call after it died or after the project's trust changed, and stopped together when the pool is left.
    A child idle for ``idle_timeout`` seconds stops, and at most ``max_children`` run: the least recently used
    stops first.

    Use as an async context manager, entered and left by the same task.
    """

    DEFAULT_IDLE_TIMEOUT = DEFAULT_FOLLOW_CWD_IDLE_TIMEOUT
    DEFAULT_MAX_CHILDREN = 8
    DEFAULT_SWEEP_INTERVAL = 60.0

    def __init__(
        self,
        options: ChildOptions,
        inspector: ProjectInspector | None = None,
        clock: Clock | None = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        max_children: int = DEFAULT_MAX_CHILDREN,
        sweep_interval: float = DEFAULT_SWEEP_INTERVAL,
        status_file: StatusFile | None = None,
        answer_limits: AnswerLimits = AnswerLimits(),
    ):
        """
        :param options: the launch options of the children
        :param inspector: reads each project's configuration when its child has started
        :param clock: the source of time for the idle stop
        :param idle_timeout: seconds after which an unused child stops
        :param max_children: the number of children above which the least recently used one stops
        :param sweep_interval: seconds between looks for idle children
        :param status_file: where the children and their states are published on every start, ready, stop and idle change
        :param answer_limits: when a child that does not answer counts as frozen
        """
        self._options = options
        self._inspector = inspector
        self._clock = clock or MonotonicClock()
        self._idle_timeout = idle_timeout
        self._max_children = max_children
        self._sweep_interval = sweep_interval
        self._status_file = status_file
        self._answer_limits = answer_limits
        self._children: dict[Path, _ChildProcess] = {}
        self._task_group: anyio.abc.TaskGroup | None = None
        self._closing = anyio.Event()

    async def __aenter__(self) -> "ChildPool":
        self._task_group = anyio.create_task_group()
        await self._task_group.__aenter__()
        self._task_group.start_soon(self._sweep_periodically)
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> bool | None:
        assert self._task_group is not None
        self._closing.set()
        for child in self._children.values():
            child.stop()
        try:
            return await self._task_group.__aexit__(exc_type, exc_value, traceback)
        finally:
            if self._status_file is not None:
                self._status_file.remove()

    async def forward(self, target: CallTarget, tool_name: str, arguments: dict[str, Any]) -> ChildReply:
        """
        :param target: the project, caller folder and trust of the call
        :param tool_name: the tool to call on the project's child
        :param arguments: the arguments of the tool, without ``cwd``
        :return: the child's result, unchanged, with what is known about its project
        :raises ChildFailedError: if the child cannot be started, its connection closes or it is frozen
        """
        child = await self._running_child(target)
        try:
            result = await child.call_tool(tool_name, arguments, target.caller_dir)
        finally:
            self._release(child)
        return ChildReply(result, child.facts.name, child.activation_text)

    async def activation(self, target: CallTarget) -> ChildReply:
        """
        :return: the activation text of the target's project, without a call to the child (the result is empty)
        :raises ChildFailedError: if the child cannot be started
        """
        child = await self._running_child(target)
        self._release(child)
        return ChildReply(CallToolResult(content=[]), child.facts.name, child.activation_text)

    def _release(self, child: _ChildProcess) -> None:
        child.active_calls -= 1
        child.last_used = self._clock.now()
        self._publish()

    def _publish(self) -> None:
        if self._status_file is None:
            return
        statuses = [
            ChildStatus(root, child.facts.name, state) for root, child in self._children.items() if (state := child.state) is not None
        ]
        try:
            self._status_file.write(statuses)
        except OSError as e:
            log.warning("Cannot write the status file %s: %s", self._status_file.path, e)

    def stop_idle_children(self) -> None:
        """
        Stops the children that no call has used for the idle timeout.
        """
        now = self._clock.now()
        for root, child in list(self._children.items()):
            if child.is_running and child.active_calls == 0 and now - child.last_used >= self._idle_timeout:
                log.info("Stopping the idle child Serena for %s", root)
                child.stop()
                del self._children[root]

    async def _sweep_periodically(self) -> None:
        while not self._closing.is_set():
            with anyio.move_on_after(self._sweep_interval):
                await self._closing.wait()
            self.stop_idle_children()

    def _make_room_for_another_child(self) -> None:
        running = {root: child for root, child in self._children.items() if child.is_running}
        while len(running) >= self._max_children:
            idle = [(child.last_used, root) for root, child in running.items() if child.active_calls == 0]
            if not idle:
                return
            _, root = min(idle)
            log.info("Stopping the least recently used child Serena for %s", root)
            running.pop(root).stop()
            del self._children[root]

    async def _running_child(self, target: CallTarget) -> _ChildProcess:
        """
        :return: the child for the target, started if necessary and claimed for a call; callers that wait for the same start
            with the same trust share its outcome
        :raises ChildFailedError: if the child cannot be started
        """
        root = target.root
        while not self._closing.is_set():
            child = self._children.get(root)
            if child is not None and child.is_running and child.trusted != target.trusted:
                log.info("Restarting the child Serena for %s, as its trust changed to %s", root, target.trusted)
                child.stop()
            if child is None or child.is_stopped:
                child = self._start_child(target)

            # claimed before the wait, so that a child which comes up for a call is ready and never idle in between
            child.last_used = self._clock.now()
            child.active_calls += 1
            try:
                await child.wait_until_ready()
            except ChildFailedError:
                self._release(child)
                if child.trusted != target.trusted:
                    # not the start this caller needs, which can succeed
                    continue
                raise
            except BaseException:
                self._release(child)
                raise
            if child.is_running and child.trusted == target.trusted:
                self._publish()
                return child
            self._release(child)
        raise ChildFailedError(f"The Serena child for {root} could not be started: the router is shutting down")

    def _start_child(self, target: CallTarget) -> _ChildProcess:
        assert self._task_group is not None
        self._children.pop(target.root, None)
        self._make_room_for_another_child()
        child = _ChildProcess(
            target.root, self._options, target.trusted, self._inspector, self._clock.now(), self._publish, self._answer_limits
        )
        self._children[target.root] = child
        self._publish()
        self._task_group.start_soon(child.run)
        return child
