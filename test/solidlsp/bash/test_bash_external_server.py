"""The Bash language server when an external bash-language-server is configured instead of Serena's installation."""

import shutil
from pathlib import Path
from typing import Any

import pytest

from solidlsp.language_servers.bash_language_server import BashLanguageServer
from solidlsp.ls_config import LanguageServerId
from solidlsp.settings import SolidLSPSettings
from test.conftest import start_ls_context


def _launch_env(ls_resources_dir: Path, custom_settings: dict[str, Any]) -> dict[str, str]:
    settings = SolidLSPSettings(ls_specific_settings={LanguageServerId.BASH: custom_settings})
    provider = BashLanguageServer.DependencyProvider(settings.get_ls_specific_settings(LanguageServerId.BASH), str(ls_resources_dir))
    return provider.create_launch_command_env()


@pytest.mark.parametrize("custom_settings", [{"ls_path": "bash-language-server"}, {"ls_base_cmd": ["bash-language-server", "start"]}])
def test_an_external_server_is_not_pointed_at_the_managed_shellcheck(tmp_path: Path, custom_settings: dict[str, Any]) -> None:
    env = _launch_env(tmp_path, custom_settings)

    assert not env.get("SHELLCHECK_PATH", "").startswith(str(tmp_path))


def test_the_managed_server_uses_the_managed_shellcheck(tmp_path: Path) -> None:
    env = _launch_env(tmp_path, {})

    assert env["SHELLCHECK_PATH"].startswith(str(tmp_path))


@pytest.mark.bash
@pytest.mark.skipif(
    shutil.which("bash-language-server") is None or shutil.which("shellcheck") is None,
    reason="bash-language-server and shellcheck must be on PATH",
)
def test_an_external_server_serves_symbols_without_installing_shellcheck(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "deploy.sh").write_text("#!/bin/bash\n\ngreet() {\n  echo hi\n}\n\ngreet\n")
    solidlsp_dir = tmp_path / "serena-home"

    with start_ls_context(
        LanguageServerId.BASH,
        str(repo),
        ls_specific_settings={LanguageServerId.BASH: {"ls_path": "bash-language-server"}},
        solidlsp_dir=solidlsp_dir,
    ) as ls:
        symbols, _ = ls.request_document_symbols("deploy.sh").get_all_symbols_and_roots()

    assert "greet" in {symbol["name"] for symbol in symbols}
    assert not list(solidlsp_dir.rglob("shellcheck*"))
