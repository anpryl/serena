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
def test_an_external_server_serves_symbols_without_downloading_terraform_ls(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.tf").write_text('variable "region" {\n  default = "eu-west-1"\n}\n')
    solidlsp_dir = tmp_path / "serena-home"

    with start_ls_context(
        LanguageServerId.TERRAFORM,
        str(repo),
        ls_specific_settings={LanguageServerId.TERRAFORM: {"ls_path": "terraform-ls"}},
        solidlsp_dir=solidlsp_dir,
    ) as ls:
        symbols, _ = ls.request_document_symbols("main.tf").get_all_symbols_and_roots()

    assert any("region" in symbol["name"] for symbol in symbols)
    assert not list(solidlsp_dir.rglob("terraform-ls*"))
