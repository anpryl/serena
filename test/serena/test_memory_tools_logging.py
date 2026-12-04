"""
Tests that the memory tools keep what an agent writes into a memory out of Serena's log.
"""

import asyncio
import logging
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import pytest

from serena.agent import SerenaAgent
from serena.mcp import SerenaMCPFactory
from serena.memories import memory_manager
from serena.project import MemoryManager
from serena.tools import DeleteMemoryTool, EditMemoryTool, ReadMemoryTool, RenameMemoryTool, Tool, WriteMemoryTool
from serena.util.logging import MemoryLogHandler
from test.conftest import create_default_serena_config
from test.serena.test_memories_manager import _FAKE_PASSWORD, _GITLEAKS_CONFIG

_BITLOCKER_KEY = "-".join(["123456"] * 8)
_OVERLONG_NAME = f"{_BITLOCKER_KEY}-{'n' * 250}"
_NEEDLE = "lives in sops under wifi/router"
_GROUP_NAME = "routerAdminPassHunter2"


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
    serena_config = create_default_serena_config()
    serena_config.read_only_memory_patterns = ["locked/.*"]
    serena_config.ignored_memory_patterns = ["hidden/.*"]
    agent = SerenaAgent(project=str(project_dir), serena_config=serena_config)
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


def _edit(agent: SerenaAgent, name: str, needle: str, repl: str, mode: Literal["literal", "regex"] = "literal") -> str:
    return agent.get_tool(EditMemoryTool).apply_ex(memory_name=name, needle=needle, repl=repl, mode=mode)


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


def test_read_returns_the_whole_memory_and_logs_none_of_it(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    content = f'# Router\nthe admin password: "{_FAKE_PASSWORD}"\n'
    _write(agent, "router", content)

    result = agent.get_tool(ReadMemoryTool).apply_ex(memory_name="router")

    assert result == content
    log_text = captured_log.text()
    assert "read_memory: " in log_text
    assert f"Result: <{len(content)} chars>" in log_text
    assert _FAKE_PASSWORD not in log_text


def test_read_through_mcp_returns_the_whole_memory(agent: SerenaAgent) -> None:
    content = f'# Router\nthe admin password: "{_FAKE_PASSWORD}"\n'
    _write(agent, "router", content)
    mcp_tool = SerenaMCPFactory.make_mcp_tool(agent.get_tool(ReadMemoryTool))

    result = asyncio.run(mcp_tool.run({"memory_name": "router"}, context=None, convert_result=True))

    assert [block.text for block in result.content] == [content]
    assert result.structured_content == {"result": content}


_UNRELATED_CONTENT = "# Router\nthe admin password lives in sops under router-admin\n"


def test_direct_read_leaves_later_records_alone(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    _write(agent, "router", _UNRELATED_CONTENT)

    agent.get_tool(ReadMemoryTool).apply(memory_name="router")
    logging.getLogger(Tool.__module__).info(f"unrelated: {_UNRELATED_CONTENT}")

    assert f"unrelated: {_UNRELATED_CONTENT}" in captured_log.text()


def test_failed_read_leaves_other_records_alone(agent: SerenaAgent, captured_log: _CapturedLog, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(agent, "router", _UNRELATED_CONTENT)

    def log_and_fail(*_args: object) -> None:
        logging.getLogger(Tool.__module__).info(f"unrelated: {_UNRELATED_CONTENT}")
        raise RuntimeError("usage statistics are unavailable")

    monkeypatch.setattr(agent, "record_tool_usage", log_and_fail)

    result = agent.get_tool(ReadMemoryTool).apply_ex(memory_name="router")

    assert "usage statistics are unavailable" in result
    assert f"unrelated: {_UNRELATED_CONTENT}" in captured_log.text()


@pytest.mark.parametrize(
    ("name", "max_chars", "problem"),
    [
        (f"{_BITLOCKER_KEY}//notes", -1, "empty path segments"),
        (f"{_BITLOCKER_KEY}/", -1, "empty path segments"),
        (f"{_BITLOCKER_KEY}/../notes", -1, "'..'"),
        (f"locked/{_BITLOCKER_KEY}", -1, "read_only"),
        (f"hidden/{_BITLOCKER_KEY}", -1, "ignored_memory_patterns"),
        (_BITLOCKER_KEY, 5, "too long"),
    ],
    ids=["empty segment", "trailing slash", "parent segment", "read-only", "ignored", "too long"],
)
def test_refused_write_names_its_problem_without_the_name(
    agent: SerenaAgent, captured_log: _CapturedLog, name: str, max_chars: int, problem: str
) -> None:
    result = agent.get_tool(WriteMemoryTool).apply_ex(memory_name=name, content="clean notes\n", max_chars=max_chars)

    assert problem in result
    assert _BITLOCKER_KEY not in result
    assert _BITLOCKER_KEY not in captured_log.text()


def test_refused_rename_names_its_problem_without_the_new_name(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    _write(agent, "wifi", "# Wifi\n")

    result = agent.get_tool(RenameMemoryTool).apply_ex(old_name="wifi", new_name=f"{_BITLOCKER_KEY}//notes")

    assert "empty path segments" in result
    assert _BITLOCKER_KEY not in result
    assert _BITLOCKER_KEY not in captured_log.text()


def test_edit_of_a_missing_memory_logs_no_name(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    result = _edit(agent, _BITLOCKER_KEY, _NEEDLE, "elsewhere")

    assert "not found" in result
    assert _BITLOCKER_KEY not in result
    log_text = captured_log.text()
    assert "edit_memory: " in log_text
    assert _BITLOCKER_KEY not in log_text


@pytest.mark.parametrize(
    "needle",
    [f"(?P<{_GROUP_NAME}>a)(?P<{_GROUP_NAME}>b)", f"(?P<{_BITLOCKER_KEY}>a)"],
    ids=["duplicate group name", "invalid group name"],
)
def test_invalid_edit_needle_is_reported_without_its_text(agent: SerenaAgent, captured_log: _CapturedLog, needle: str) -> None:
    _write(agent, "wifi", "# Wifi\n")

    result = _edit(agent, "wifi", needle, "b", mode="regex")

    assert "regular expression" in result
    log_text = captured_log.text()
    for value in (_GROUP_NAME, _BITLOCKER_KEY):
        assert value not in result
        assert value not in log_text


@pytest.mark.parametrize(
    ("tool_name", "call"),
    [
        ("read_memory", lambda agent, name: agent.get_tool(ReadMemoryTool).apply_ex(memory_name=name)),
        ("delete_memory", lambda agent, name: agent.get_tool(DeleteMemoryTool).apply_ex(memory_name=name)),
        ("rename_memory", lambda agent, name: agent.get_tool(RenameMemoryTool).apply_ex(old_name=name, new_name="elsewhere")),
    ],
    ids=["read", "delete", "rename"],
)
def test_missing_memory_is_reported_without_its_name(
    agent: SerenaAgent, captured_log: _CapturedLog, tool_name: str, call: Callable[[SerenaAgent, str], str]
) -> None:
    result = call(agent, _BITLOCKER_KEY)

    assert "not found" in result
    assert _BITLOCKER_KEY not in result
    log_text = captured_log.text()
    assert f"{tool_name}: " in log_text
    assert _BITLOCKER_KEY not in log_text


@pytest.mark.parametrize(
    "call",
    [
        lambda agent: _write(agent, _OVERLONG_NAME, "clean notes\n"),
        lambda agent: agent.get_tool(ReadMemoryTool).apply_ex(memory_name=_OVERLONG_NAME),
        lambda agent: agent.get_tool(DeleteMemoryTool).apply_ex(memory_name=_OVERLONG_NAME),
        lambda agent: _edit(agent, _OVERLONG_NAME, _NEEDLE, "elsewhere"),
        lambda agent: agent.get_tool(RenameMemoryTool).apply_ex(old_name=_OVERLONG_NAME, new_name="elsewhere"),
        lambda agent: agent.get_tool(RenameMemoryTool).apply_ex(old_name="wifi", new_name=_OVERLONG_NAME),
    ],
    ids=["write", "read", "delete", "edit", "rename from", "rename to"],
)
def test_name_too_long_for_the_file_system_is_reported_without_the_name(
    agent: SerenaAgent, captured_log: _CapturedLog, call: Callable[[SerenaAgent], str]
) -> None:
    _write(agent, "wifi", "# Wifi\n")

    result = call(agent)

    assert "too long" in result
    assert _BITLOCKER_KEY not in result
    assert _BITLOCKER_KEY not in captured_log.text()


def test_file_system_error_carries_neither_the_name_nor_a_chained_error(tmp_path: Path) -> None:
    manager = MemoryManager(serena_data_folder=tmp_path)

    with pytest.raises(OSError) as raised:
        manager.save_memory(_OVERLONG_NAME, "clean notes\n", is_tool_context=True)

    assert _BITLOCKER_KEY not in str(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


@pytest.mark.usefixtures("gitleaks")
def test_secret_name_too_long_for_the_file_system_is_refused_by_the_scan(agent: SerenaAgent, captured_log: _CapturedLog) -> None:
    result = _write(agent, _OVERLONG_NAME, "clean notes\n")

    assert "Memory not written" in result
    assert _BITLOCKER_KEY not in result
    assert _BITLOCKER_KEY not in captured_log.text()
