"""
A module that is created while the language server runs has symbols as soon as the cabal file lists it.
"""

import subprocess
from pathlib import Path

import pytest

from serena.tools import GetSymbolsOverviewTool
from solidlsp.ls_config import LanguageServerId
from test.conftest import agent_for_project_context

pytestmark = pytest.mark.haskell

CABAL_FILE = """\
cabal-version: 2.4
name: p
version: 0.1
build-type: Simple
library
  exposed-modules: {}
  hs-source-dirs: src
  build-depends: base
  default-language: Haskell2010
"""


@pytest.mark.parametrize("is_cabal_file_ignored", [False, True])
def test_a_created_module_has_symbols_once_the_cabal_file_lists_it(tmp_path: Path, is_cabal_file_ignored: bool) -> None:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text("*.cabal\n" if is_cabal_file_ignored else "")
    (root / "hie.yaml").write_text("cradle:\n  cabal:\n")
    (root / "cabal.project").write_text("packages: .\n")
    (root / "p.cabal").write_text(CABAL_FILE.format("A"))
    (root / "src" / "A.hs").write_text("module A where\n\nay :: Int\nay = 1\n")

    with agent_for_project_context(LanguageServerId.HASKELL, str(root)) as agent:
        overview = agent.get_tool(GetSymbolsOverviewTool)
        assert "ay" in overview.apply("src/A.hs", depth=1)

        # the server fails to load the module, as no cabal file lists it
        (root / "src" / "B.hs").write_text("module B where\n\nbee :: Int\nbee = 2\n")
        assert "bee" not in overview.apply("src/B.hs", depth=1)

        (root / "p.cabal").write_text(CABAL_FILE.format("A B"))
        assert "bee" in overview.apply("src/B.hs", depth=1)
