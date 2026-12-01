"""
Tests for terraform-ls run from an external installation named by the `ls_path` setting.
"""

import shutil
from pathlib import Path

import pytest

from solidlsp.ls_config import LanguageServerId
from test.conftest import start_ls_context


@pytest.mark.terraform
@pytest.mark.skipif(
    shutil.which("terraform-ls") is None or shutil.which("terraform") is None,
    reason="terraform-ls and terraform must be on PATH",
)
@pytest.mark.parametrize("in_folder_with_space", [False, True], ids=["bare-name", "path-with-space"])
def test_an_external_server_serves_symbols_without_downloading_terraform_ls(tmp_path: Path, in_folder_with_space: bool) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.tf").write_text('variable "region" {\n  default = "eu-west-1"\n}\n')
    solidlsp_dir = tmp_path / "serena-home"
    ls_path = "terraform-ls"
    if in_folder_with_space:
        tools_dir = tmp_path / "Terraform Tools"
        tools_dir.mkdir()
        external_executable = Path(str(shutil.which("terraform-ls")))
        ls_path = str(shutil.copy2(external_executable, tools_dir / external_executable.name))

    with start_ls_context(
        LanguageServerId.TERRAFORM,
        str(repo),
        ls_specific_settings={LanguageServerId.TERRAFORM: {"ls_path": ls_path}},
        solidlsp_dir=solidlsp_dir,
    ) as ls:
        symbols, _ = ls.request_document_symbols("main.tf").get_all_symbols_and_roots()

    assert any("region" in symbol["name"] for symbol in symbols)
    assert not list(solidlsp_dir.rglob("terraform-ls*"))
