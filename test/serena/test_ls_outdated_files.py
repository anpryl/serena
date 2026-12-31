"""
Files that change outside Serena in unusual ways are noticed, and outdated answers about them do no harm.
"""

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from serena.agent import SerenaAgent
from serena.tools import FindReferencingSymbolsTool
from solidlsp.ls_config import LanguageServerId
from test.conftest import agent_for_project_context, get_repo_path

pytestmark = pytest.mark.python

SERVICES = os.path.join("test_repo", "services.py")


@pytest.fixture
def agent(tmp_path: Path) -> Iterator[SerenaAgent]:
    repo_root = tmp_path / "repo"
    shutil.copytree(get_repo_path(LanguageServerId.PYTHON), repo_root)
    with agent_for_project_context(LanguageServerId.PYTHON, str(repo_root)) as agent:
        yield agent


def test_a_file_replaced_by_one_with_an_earlier_time_is_reported(agent: SerenaAgent) -> None:
    project = agent.get_active_project_or_raise()
    agent.get_tool(FindReferencingSymbolsTool).apply(name_path="create_user", relative_path=SERVICES)
    path = Path(project.project_root) / SERVICES
    path.write_text(path.read_text() + "\n\ndef older_version():\n    pass\n")
    os.utime(path, (1, 1))
    assert project.ls_sync_file_system_changes() == 1


def test_references_behind_the_end_of_a_file_are_left_out(agent: SerenaAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    language_server = agent.get_active_project_or_raise().get_language_server_manager_or_raise().get_language_server(SERVICES)
    request_references = language_server.request_references

    def request_references_with_an_outdated_one(*args, **kwargs):
        references = request_references(*args, **kwargs)
        position = {"line": 100_000, "character": 0}
        return [{**references[0], "range": {"start": position, "end": position}}, *references]

    tool = agent.get_tool(FindReferencingSymbolsTool)
    expected = tool.apply(name_path="create_user", relative_path=SERVICES)
    monkeypatch.setattr(language_server, "request_references", request_references_with_an_outdated_one)
    assert tool.apply(name_path="create_user", relative_path=SERVICES) == expected
