"""A language server that is stopped before or while its process is launched must leave no process."""

import sys
import threading

import pytest

from solidlsp.ls_config import LanguageServerId
from solidlsp.ls_process import StdioLanguageServer
from solidlsp.lsp_protocol_handler.server import ProcessLaunchInfo
from solidlsp.util.subprocess_util import ManagedSubprocess, ManagedSubprocessLauncher


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[ManagedSubprocess[bytes]]:
    processes: list[ManagedSubprocess[bytes]] = []
    launch = ManagedSubprocessLauncher.launch

    def recording_launch(*args, **kwargs) -> ManagedSubprocess[bytes]:
        processes.append(launch(*args, **kwargs))
        return processes[-1]

    monkeypatch.setattr(ManagedSubprocessLauncher, "launch", recording_launch)
    return processes


def _server() -> StdioLanguageServer:
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    return StdioLanguageServer(ProcessLaunchInfo(cmd=command, cwd="."), LanguageServerId.PYTHON, lambda line: 20)


def test_a_server_stopped_before_its_launch_is_not_launched(launched: list[ManagedSubprocess[bytes]]) -> None:
    server = _server()
    server.stop(timeout=1)

    with pytest.raises(RuntimeError, match="stopped"):
        server.start()

    assert launched == []


def test_a_server_stopped_while_its_process_is_launched_leaves_no_process(
    launched: list[ManagedSubprocess[bytes]], monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server()
    process_exists, launch_may_return = threading.Event(), threading.Event()
    launch = ManagedSubprocessLauncher.launch

    def slow_launch(*args, **kwargs) -> ManagedSubprocess[bytes]:
        process = launch(*args, **kwargs)
        process_exists.set()
        launch_may_return.wait(timeout=10)
        return process

    monkeypatch.setattr(ManagedSubprocessLauncher, "launch", slow_launch)
    start = threading.Thread(target=server.start)
    start.start()
    assert process_exists.wait(timeout=10)
    stop = threading.Thread(target=server.stop, kwargs={"timeout": 1})
    stop.start()
    stop.join(timeout=0.5)
    launch_may_return.set()
    start.join(timeout=10)
    stop.join(timeout=10)

    (process,) = launched
    try:
        assert process.poll() is not None
    finally:
        process.terminate(timeout=1)
