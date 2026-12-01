from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from serena.analytics import ReplFacadeMethodUsageStats
from serena.config.context_mode import SerenaAgentContext
from serena.config.serena_config import AgentInterface
from serena.dashboard.dashboard_api import SerenaDashboardAPI
from serena.language_backend import BuiltinLanguageBackend


class _DummyMemoryLogHandler:
    def get_log_messages(self, from_idx: int = 0):  # pragma: no cover - simple stub
        return SimpleNamespace(messages=[], max_idx=-1)

    def clear_log_messages(self) -> None:  # pragma: no cover - simple stub
        pass


@pytest.mark.parametrize("open_on_launch", [True, False, None])
@pytest.mark.parametrize("trusted", [True, False, None])
def test_config_overview_reports_project_trust(monkeypatch: pytest.MonkeyPatch, trusted: bool | None, open_on_launch: bool | None) -> None:
    # isolate background network work and provide the configuration used by the overview
    monkeypatch.setattr(SerenaDashboardAPI, "_fetch_news", lambda self: None)
    monkeypatch.setattr(SerenaDashboardAPI, "_determine_newer_serena_version", lambda self: None)
    agent = MagicMock()
    agent.version = "2.0.0"
    agent.get_context.return_value = SerenaAgentContext.load_default()
    agent.get_active_modes.return_value.get_modes.return_value = []
    agent.get_active_tool_names.return_value = []
    agent.serena_config.projects = []
    agent.serena_config.web_dashboard_open_on_launch = open_on_launch
    agent._all_tools = {}
    usage_stats = ReplFacadeMethodUsageStats()
    usage_stats.record_method_call("fs.read_file")
    usage_stats.record_method_call("fs.read_file")
    usage_stats.record_method_call("edit.replace_content")
    agent.get_repl_facade_method_usage_stats.return_value = usage_stats
    agent.is_tool_function_available.return_value = False
    agent.get_agent_interface.return_value = AgentInterface.TOOLS
    agent.get_language_backend.return_value = BuiltinLanguageBackend.LSP.get_instance()
    agent.get_active_language_server_ids.return_value = []
    project = None
    if trusted is not None:
        project = MagicMock()
        project.project_name = "example"
        project.project_root = "/example"
        project.project_config.encoding = "utf-8"
        project.is_trusted.return_value = trusted
    agent.get_active_project.return_value = project
    dashboard = SerenaDashboardAPI(memory_log_handler=_DummyMemoryLogHandler(), tool_names=[], agent=agent)

    # expose a boolean for active projects and no trust status without a project
    response = dashboard._compute_config_overview().model_dump()
    assert response["repl_stats_summary"] == {"fs.read_file": {"num_calls": 2}, "edit.replace_content": {"num_calls": 1}}
    assert response["web_dashboard_open_on_launch"] is open_on_launch
    assert response["active_project"]["is_trusted"] is trusted
    assert response["active_project"]["name"] == ("example" if project is not None else None)
