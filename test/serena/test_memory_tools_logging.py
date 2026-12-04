"""
Tests that the memory tools keep what an agent writes into a memory out of Serena's log.
"""

import logging
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from serena.agent import SerenaAgent
from serena.memories import memory_manager
from serena.project import MemoryManager
from serena.tools import EditMemoryTool, RenameMemoryTool, WriteMemoryTool
from serena.util.logging import MemoryLogHandler
from test.conftest import create_default_serena_config
from test.serena.test_memories_manager import _FAKE_PASSWORD, _GITLEAKS_CONFIG

_BITLOCKER_KEY = "-".join(["123456"] * 8)
_NEEDLE = "lives in sops under wifi/router"


class _CapturedLog:
    """
    The log of one test, as the log file and the dashboard see it.
    """

    def __init__(self, caplog: pytest.LogCaptureFixture) -> None:
        self._caplog = caplog
        self._dashboard_handler = MemoryLogHandler()
        logging.getLogger().addHandler(self._dashboard_handler)

    def text(self) -> str:
        """
        :return: every message logged so far, formatted for the log file and for the dashboard
        """
        logging.getLogger().removeHandler(self._dashboard_handler)
        self._dashboard_handler.close()
        self._dashboard_handler.worker_thread.join(timeout=5)
        return self._caplog.text + "\n".join(self._dashboard_handler.get_log_messages().messages)


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SerenaAgent]:
    monkeypatch.setattr(MemoryManager, "_global_memory_dir", tmp_path / "global")
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    agent = SerenaAgent(project=str(project_dir), serena_config=create_default_serena_config())
    agent.execute_task(lambda: None)
    yield agent
    agent.on_shutdown(timeout=5)


@pytest.fixture
def captured_log(caplog: pytest.LogCaptureFixture) -> _CapturedLog:
    caplog.set_level(logging.DEBUG)
    return _CapturedLog(caplog)


@pytest.fixture
def gitleaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    command = shutil.which("gitleaks")
    if command is None:
        pytest.skip("gitleaks is not on PATH")
    config_path = tmp_path / "gitleaks.toml"
    config_path.write_text(_GITLEAKS_CONFIG, encoding="utf-8")
    monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", command)
    monkeypatch.setattr(memory_manager, "GITLEAKS_CONFIG_PATH", str(config_path))


def _write(agent: SerenaAgent, name: str, content: str) -> str:
    return agent.get_tool(WriteMemoryTool).apply_ex(memory_name=name, content=content)


def _edit(agent: SerenaAgent, name: str, needle: str, repl: str) -> str:
    return agent.get_tool(EditMemoryTool).apply_ex(memory_name=name, needle=needle, repl=repl, mode="literal")


def test_accepted_writes_log_no_content(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    _write(agent, "wifi", f"# Wifi\nthe router password {_NEEDLE}\n")
    _write(agent, "router", f'# Router\nthe admin password: "{_FAKE_PASSWORD}"\n')
    _edit(agent, "wifi", _NEEDLE, f'is "{_FAKE_PASSWORD}"')

    log_text = captured_log.text()
    assert "write_memory: " in log_text and "edit_memory: " in log_text
    assert _FAKE_PASSWORD not in log_text
    assert _NEEDLE not in log_text


@pytest.mark.usefixtures("gitleaks")
def test_refused_writes_log_no_content_and_no_new_name(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    _write(agent, "wifi", f"# Wifi\nthe router password {_NEEDLE}\n")

    results = [
        _write(agent, "router", f'# Router\nthe admin password: "{_FAKE_PASSWORD}"\n'),
        _edit(agent, "wifi", _NEEDLE, f': "{_FAKE_PASSWORD}"'),
        _write(agent, _BITLOCKER_KEY + "/notes", "clean notes\n"),
        agent.get_tool(RenameMemoryTool).apply_ex(old_name="wifi", new_name=_BITLOCKER_KEY),
    ]

    assert all("Memory not written" in result for result in results)
    log_text = captured_log.text()
    assert "write_memory: " in log_text and "edit_memory: " in log_text and "rename_memory: " in log_text
    assert _FAKE_PASSWORD not in log_text
    assert _NEEDLE not in log_text
    assert _BITLOCKER_KEY not in log_text
