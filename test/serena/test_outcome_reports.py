"""
Tests of the messages that tool results carry about what a rename or a lookup actually did.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from serena.agent import SerenaAgent
from serena.outcome_reports import RenameOutcome, SymbolLookupOutcome, UsesLeft
from serena.tools import FindSymbolTool, RenameSymbolTool
from solidlsp.ls_config import LanguageServerId
from test.conftest import agent_for_project_context, get_repo_path


class TestRenameOutcome:
    @staticmethod
    def _outcome(changed_files: tuple[str, ...], n_changes: int, uses_left: UsesLeft = UsesLeft()) -> RenameOutcome:
        return RenameOutcome("C/f", "f", "g", changed_files, n_changes, uses_left)

    def test_message_names_the_changed_files(self) -> None:
        message = self._outcome(("a.js", "b.js"), 2).message()
        assert "a.js" in message and "b.js" in message
        assert "Warning" not in message

    @pytest.mark.parametrize("changed_files, n_changes", [(("a.js",), 1), (("a.js", "b.js"), 4)])
    def test_uses_left_warn(self, changed_files: tuple[str, ...], n_changes: int) -> None:
        message = self._outcome(changed_files, n_changes, UsesLeft(n_references=3)).message()
        assert "3 reference(s) to 'C/f' were left unchanged" in message
        assert "rename the remaining uses by hand" in message

    def test_files_that_hold_the_name_are_reported_as_a_guess(self) -> None:
        message = self._outcome(("a.js",), 1, UsesLeft(n_files_with_name=2)).message()
        assert "2 other file(s) hold the name 'f'" in message
        assert "may not know whether they use the symbol" in message

    def test_no_uses_left_do_not_warn(self) -> None:
        assert "Warning" not in self._outcome(("a.js",), 1).message()


class TestSymbolLookupOutcome:
    @pytest.mark.parametrize(
        "pattern, relative_path, n_matches, expected_hint",
        [
            ("Calculator/Add", "calc.go", 0, "try `Add`"),
            ("/Calculator/Add", "calc.go", 0, "try `Add`"),
            ("Add", "calc.go", 0, None),
            ("Calculator/Add", "calc.go", 1, None),
            ("Calculator/Add", "calc.py", 0, None),
            ("Calculator/Add", "", 0, None),
        ],
    )
    def test_go_hint(self, pattern: str, relative_path: str, n_matches: int, expected_hint: str | None) -> None:
        hint = SymbolLookupOutcome(pattern, relative_path, n_matches).hint()
        if expected_hint is None:
            assert hint == ""
        else:
            assert "Go methods are top-level symbols" in hint
            assert expected_hint in hint


@pytest.fixture
def renaming_agent(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[SerenaAgent]:
    """
    An agent on a copy of the repo of a language, to which files are added; ``request.param`` is the pair of
    the language and a mapping from relative paths to the contents of the added files.
    """
    language, added_files = request.param
    root = tmp_path / "project"
    shutil.copytree(get_repo_path(language), root)
    for name, content in added_files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content, encoding="utf-8")
    with agent_for_project_context(language, repo_root_override=str(root)) as agent:
        yield agent


@pytest.mark.python
@pytest.mark.parametrize(
    "renaming_agent",
    [
        (
            LanguageServerId.PYTHON,
            {
                "test_repo/rename_def.py": "def renamable_function() -> int:\n    return 1\n",
                "test_repo/rename_use.py": "from test_repo.rename_def import renamable_function\n\nVALUE = renamable_function()\n",
            },
        )
    ],
    indirect=True,
)
def test_rename_result_names_the_changed_files(renaming_agent: SerenaAgent) -> None:
    result = renaming_agent.get_tool(RenameSymbolTool).apply("renamable_function", "test_repo/rename_def.py", "renamed_function")
    assert "test_repo/rename_def.py" in result
    assert "test_repo/rename_use.py" in result
    assert "Warning" not in result


@pytest.mark.typescript
@pytest.mark.parametrize(
    "renaming_agent",
    [
        (
            LanguageServerId.TYPESCRIPT,
            {
                "plain_js/def.js": "export function renamable() { return 1; }\nexport const own = renamable();\n",
                "plain_js/use.js": "import { renamable } from './def.js';\nexport const value = renamable();\n",
                "plain_js/App.jsx": "import { renamable } from './def.js';\nexport const app = renamable();\n",
            },
        )
    ],
    indirect=True,
)
def test_rename_in_js_without_config_reports_the_use_in_the_other_file(renaming_agent: SerenaAgent) -> None:
    result = renaming_agent.get_tool(RenameSymbolTool).apply("renamable", "plain_js/def.js", "renamed")
    use_js = (Path(renaming_agent.get_active_project_or_raise().project_root) / "plain_js/use.js").read_text()
    if "renamed" in use_js:
        pytest.skip("the TypeScript server renamed the use as well; the declaration-only case did not occur")
    assert "2 other file(s) hold the name 'renamable'" in result


@pytest.mark.go
@pytest.mark.parametrize(
    "renaming_agent",
    [(LanguageServerId.GO, {"renamable/f.go": "package renamable\n\nfunc F() int { return 1 }\n\nfunc G() int { return F() }\n"})],
    indirect=True,
)
def test_rename_within_one_file_reports_no_uses_left(renaming_agent: SerenaAgent) -> None:
    result = renaming_agent.get_tool(RenameSymbolTool).apply("F", "renamable/f.go", "Five")
    assert "2 changes applied in: renamable/f.go" in result
    assert "Warning" not in result


@pytest.mark.typescript
@pytest.mark.parametrize(
    "renaming_agent",
    [
        (
            LanguageServerId.TYPESCRIPT,
            {
                "renamable.ts": "export function plusOne(n: number) { return n + 1; }\nexport default function fetchAll() { return 1; }\n",
                "renamable_use.ts": "import load, { plusOne as inc } from './renamable';\nexport const [a, b] = ['😀', inc(load())];\n",
                "index.ts": "export { plusOne } from './renamable';\n",
                "index_use.ts": "import { plusOne } from './index';\nexport const c = plusOne(1);\n",
            },
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize("name", ["plusOne", "fetchAll"])
def test_rename_does_not_warn_about_uses_under_another_name(renaming_agent: SerenaAgent, name: str) -> None:
    result = renaming_agent.get_tool(RenameSymbolTool).apply(name, "renamable.ts", "renamed")

    assert result.startswith("Successfully renamed")
    assert "Warning" not in result


def _text_edit(start: tuple[int, int], end: tuple[int, int], new_text: str) -> dict:
    return {
        "range": {"start": {"line": start[0], "character": start[1]}, "end": {"line": end[0], "character": end[1]}},
        "newText": new_text,
    }


RENAMABLE_PY = "test_repo/renamable.py"
renaming_agent_on_one_file = pytest.mark.parametrize(
    "renaming_agent", [(LanguageServerId.PYTHON, {RENAMABLE_PY: "def f(): return 1\nx = f()\ny = f()  # f\n"})], indirect=True
)


@pytest.mark.python
@pytest.mark.parametrize(
    "edits, n_uses_left",
    [
        ([_text_edit((0, 0), (3, 0), "def g(): return 1\nx = g()\ny = g()  # f\n")], 0),
        ([_text_edit((0, 4), (0, 5), "g"), _text_edit((1, 4), (1, 5), "g")], 1),
        ([_text_edit((0, 4), (0, 5), "g")], 2),
        ([_text_edit((line, 5), (line, 5), "g") for line in range(3)], 0),
        ([_text_edit((line, 5), (line, 5), "g") for line in range(2)], 1),
    ],
    ids=["one edit of all", "one use left", "declaration only", "insertions", "insertions with one use left"],
)
@renaming_agent_on_one_file
def test_rename_warns_about_the_uses_no_edit_changes(
    renaming_agent: SerenaAgent, monkeypatch: pytest.MonkeyPatch, edits: list[dict], n_uses_left: int
) -> None:
    uri = (Path(renaming_agent.get_active_project_or_raise().project_root) / RENAMABLE_PY).as_uri()
    language_server = renaming_agent.get_language_server_manager_or_raise().get_language_server(RENAMABLE_PY)
    monkeypatch.setattr(language_server, "request_rename_symbol_edit", lambda **_: {"changes": {uri: edits}})

    result = renaming_agent.get_tool(RenameSymbolTool).apply("f", RENAMABLE_PY, "g")

    if n_uses_left:
        assert f"{n_uses_left} reference(s) to 'f' were left unchanged" in result
    else:
        assert "Warning" not in result


@pytest.mark.typescript
@pytest.mark.parametrize(
    "renaming_agent, name, n_references",
    [
        # the accent is a character of its own, so that both names begin alike
        (
            (
                LanguageServerId.TYPESCRIPT,
                {
                    "n.ts": "export function cafe\u0301() { return 1; }\n",
                    "u.ts": "import { cafe\u0301 as cafe } from './n';\nexport const x = cafe();\n",
                },
            ),
            "cafe\u0301",
            1,
        ),
        ((LanguageServerId.TYPESCRIPT, {"n.ts": "export class C {\n    #f = 1;\n    g() { return this.#f + this.#f; }\n}\n"}), "C/#f", 2),
    ],
    indirect=["renaming_agent"],
    ids=["alias that begins like the name", "name with a special character"],
)
def test_rename_compares_whole_names(renaming_agent: SerenaAgent, monkeypatch: pytest.MonkeyPatch, name: str, n_references: int) -> None:
    language_server = renaming_agent.get_language_server_manager_or_raise().get_language_server("n.ts")
    request_edit = language_server.request_rename_symbol_edit

    def request_edit_of_declaration_only(**kwargs):
        edit = request_edit(**kwargs)
        changes = {uri: edits for uri, edits in edit["changes"].items() if uri.endswith("/n.ts")}
        return {"changes": {uri: sorted(edits, key=lambda e: e["range"]["start"]["line"])[:1] for uri, edits in changes.items()}}

    monkeypatch.setattr(language_server, "request_rename_symbol_edit", request_edit_of_declaration_only)
    result = renaming_agent.get_tool(RenameSymbolTool).apply(name, "n.ts", "renamed")
    assert f"{n_references} reference(s) to '{name}' were left unchanged" in result


@pytest.mark.python
@renaming_agent_on_one_file
def test_rename_that_moves_the_file_warns_about_the_use_left_in_it(renaming_agent: SerenaAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(renaming_agent.get_active_project_or_raise().project_root) / RENAMABLE_PY
    moved_path = path.with_name("moved.py")
    edits = [_text_edit((0, 4), (0, 5), "g"), _text_edit((1, 4), (1, 5), "g")]
    changes = [
        {"kind": "rename", "oldUri": path.as_uri(), "newUri": moved_path.as_uri()},
        {"textDocument": {"uri": moved_path.as_uri(), "version": None}, "edits": edits},
    ]
    language_server = renaming_agent.get_language_server_manager_or_raise().get_language_server(RENAMABLE_PY)
    monkeypatch.setattr(language_server, "request_rename_symbol_edit", lambda **_: {"documentChanges": changes})

    result = renaming_agent.get_tool(RenameSymbolTool).apply("f", RENAMABLE_PY, "g")
    assert "1 reference(s) to 'f' were left unchanged" in result
    assert moved_path.read_text() == "def g(): return 1\nx = g()\ny = f()  # f\n"


@pytest.mark.python
@pytest.mark.parametrize("failing", ["references", "files"])
@renaming_agent_on_one_file
def test_rename_is_done_though_its_uses_cannot_be_determined(
    renaming_agent: SerenaAgent, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    project = renaming_agent.get_active_project_or_raise()
    language_server = renaming_agent.get_language_server_manager_or_raise().get_language_server(RENAMABLE_PY)

    def fail(*_: object, **__: object) -> None:
        raise PermissionError

    if failing == "references":
        monkeypatch.setattr(language_server, "request_references", fail)
    else:
        monkeypatch.setattr(project, "read_file", fail)
    result = renaming_agent.get_tool(RenameSymbolTool).apply("f", RENAMABLE_PY, "g")

    assert result.startswith("Successfully renamed")
    assert "Warning" not in result
    assert (Path(project.project_root) / RENAMABLE_PY).read_text() == "def g(): return 1\nx = g()\ny = g()  # f\n"


@pytest.mark.go
@pytest.mark.parametrize("renaming_agent", [(LanguageServerId.GO, {})], indirect=True)
def test_find_symbol_hints_at_top_level_go_methods(renaming_agent: SerenaAgent) -> None:
    find_symbol = renaming_agent.get_tool(FindSymbolTool)
    nested = find_symbol.apply(name_path_pattern="DemoStruct/Value", relative_path="main.go")
    assert "try `Value`" in nested
    assert "Go methods are top-level symbols" not in find_symbol.apply(name_path_pattern="Value", relative_path="main.go")
