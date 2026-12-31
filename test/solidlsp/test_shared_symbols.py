"""
The symbols of a file are shared between checkouts only if the language server's answer is certain to be right in each of them.
"""

import json
import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from solidlsp.ls import SolidLanguageServer
from solidlsp.ls_config import LanguageServerConfig, LanguageServerId
from solidlsp.settings import SolidLSPSettings
from solidlsp.shared_symbols import HaskellSharedSymbolPolicy, SharedSymbolPolicy, SharedSymbols, SharedSymbolStore

SERVERS = {
    LanguageServerId.GO: "/nix/store/abc-gopls/bin/gopls",
    LanguageServerId.HASKELL: "/nix/store/abc-hls/bin/.haskell-language-server-9.12.4-unwrapped",
}
CABAL_FILE = """\
cabal-version: 2.4
name:          p
version:       0.1
description:   Not about CPP
library
  exposed-modules:
      A
      B
  build-depends: base
  default-extensions: LambdaCase
  ghc-options: -Wall -threaded
"""


@pytest.fixture
def database(tmp_path: Path) -> Path:
    return tmp_path / "home" / "shared_symbols" / "symbols.sqlite3"


@pytest.fixture
def share(tmp_path: Path, database: Path) -> Callable[..., SharedSymbols]:
    """
    Creates the shared symbols of a server on a checkout, which is created if it does not exist.
    """

    def create(checkout: str, ls_id: LanguageServerId = LanguageServerId.GO, executable: str | None = "", version: object = 1):
        root = tmp_path / checkout
        root.mkdir(exist_ok=True)
        started_in_ns = 60 * 10**9  # such that the checkout's files count as older than the server
        get_executable = lambda: SERVERS[ls_id] if executable == "" else executable
        symbols = SharedSymbols(ls_id, root, database, version, get_executable, time.time_ns() + started_in_ns)
        put = symbols.put

        def put_for_existing_file(path: str, contents: str, answer: list) -> None:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).touch()
            put(path, contents, answer)

        symbols.put = put_for_existing_file
        return symbols

    return create


@pytest.fixture
def haskell_checkouts(tmp_path: Path) -> Callable[..., None]:
    def create(*names: str, cabal_file: str = CABAL_FILE, hie: str = "cradle:\n  cabal:\n", cabal_project: str = "packages: .\n") -> None:
        for name in names:
            root = tmp_path / name
            (root / "src").mkdir(parents=True, exist_ok=True)
            (root / "p.cabal").write_text(cabal_file)
            (root / "hie.yaml").write_text(hie)
            (root / "cabal.project").write_text(cabal_project)
            (root / "src" / "A.hs").write_text("module A where\n")

    return create


def _answer(name: str = "f") -> list[dict]:
    return [{"name": name, "kind": 12, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 2147483647, "character": 0}}}]


def test_an_answer_is_found_in_another_checkout(share) -> None:
    first = share("first")
    first.put("a/b.go", "package b // 😀", _answer("ф😀"))
    first.close()

    assert share("second").get("a/b.go", "package b // 😀") == _answer("ф😀")


@pytest.mark.parametrize(
    ("path", "contents", "other"),
    [
        ("a.go", "package a ", {}),
        ("b.go", "package a", {}),
        ("a.go", "package a", {"executable": "/nix/store/def-gopls/bin/gopls"}),
        ("a.go", "package a", {"version": 2}),
    ],
    ids=["contents", "path", "server", "settings"],
)
def test_an_answer_is_not_found_for_anything_else(share, path: str, contents: str, other: dict) -> None:
    first = share("first")
    first.put("a.go", "package a", _answer())
    first.close()

    assert share("second", **other).get(path, contents) is None


@pytest.mark.parametrize("executable", ["/usr/bin/gopls", "/nix/store/abc-bash/bin/bash", None])
def test_a_server_that_its_path_does_not_identify_shares_nothing(share, database: Path, executable: str | None) -> None:
    symbols = share("first", executable=executable)
    symbols.put("a.go", "package a", _answer())
    symbols.close()

    assert not database.exists()


def test_an_answer_that_names_a_path_is_not_shared(share, tmp_path: Path) -> None:
    for text in ("file:///x", str(tmp_path / "first" / "a.go")):
        first = share("first")
        first.put("a.go", text, _answer(text))
        first.close()

        assert share("second").get("a.go", text) is None


def test_a_damaged_entry_or_database_costs_only_the_answer(share, database: Path) -> None:
    first = share("first")
    first.put("a.go", "package a", _answer())
    first.close()
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE entry SET symbols = x'00'")
    connection.close()
    assert share("second").get("a.go", "package a") is None

    database.write_bytes(b"no database" * 1000)
    third = share("third")
    assert third.get("a.go", "package a") is None
    third.put("a.go", "package a", _answer())
    third.close()


def test_a_database_that_another_process_locks_for_a_while_is_used_again(share, database: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SharedSymbolStore, "_LOCK_TIMEOUT", 0.01)
    first = share("first")
    first.put("a.go", "package a", _answer())
    first.flush()

    other_process = sqlite3.connect(database, isolation_level=None)
    other_process.execute("BEGIN EXCLUSIVE")
    first.put("b.go", "package a", _answer())
    first.flush()
    other_process.execute("ROLLBACK")
    other_process.close()
    first.put("c.go", "package a", _answer())
    first.close()

    second = share("second")
    assert [second.get(path, "package a") is not None for path in ("a.go", "b.go", "c.go")] == [True, False, True]


def test_entries_unused_for_long_are_removed(share, database: Path) -> None:
    first = share("first")
    first.put("used.go", "package a", _answer())
    first.put("unused.go", "package a", _answer())
    first.close()

    def age(days: int) -> None:
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE entry SET last_used = last_used - ?", (days,))
        connection.close()

    age(40)
    second = share("second")
    assert second.get("used.go", "package a")
    second.close()
    age(30)
    third = share("third")
    third.put("other.go", "package a", _answer())
    third.close()
    fourth = share("fourth")
    assert fourth.get("used.go", "package a")
    assert fourth.get("unused.go", "package a") is None


def test_the_database_is_readable_by_its_user_only(share, database: Path) -> None:
    first = share("first")
    first.put("a.go", "package a", _answer())
    first.flush()

    assert database.parent.stat().st_mode & 0o777 == 0o700
    assert {path.stat().st_mode & 0o777 for path in database.parent.iterdir()} == {0o600}


def test_haskell_answers_are_shared_between_checkouts_whose_module_lists_and_dependencies_differ(share, haskell_checkouts) -> None:
    haskell_checkouts("first")
    haskell_checkouts(
        "second", cabal_file=CABAL_FILE.replace("      B\n", "      B\n      C\n").replace("base", "base, text").replace("0.1", "0.2")
    )
    first = share("first", LanguageServerId.HASKELL)
    first.put("src/A.hs", "module A where\n", _answer())
    first.close()

    assert share("second", LanguageServerId.HASKELL).get("src/A.hs", "module A where\n") == _answer()


@pytest.mark.parametrize(
    "other",
    [
        {"cabal_file": CABAL_FILE.replace("LambdaCase", "MagicHash")},
        {"cabal_file": CABAL_FILE.replace("-threaded", "-XMagicHash")},
        {"cabal_file": CABAL_FILE.replace("      A\n", "") + "library other\n  other-modules:\n      A\n"},
        {"cabal_file": "flag f\n" + CABAL_FILE.replace("base", "base, text")},
        {"cabal_project": "packages: .\npackage p\n  ghc-options: -XMagicHash\n"},
        {"cabal_file": CABAL_FILE + "  if flag(x)\n    default-extensions: MagicHash\n"},
    ],
)
def test_haskell_answers_are_not_found_under_another_configuration(share, haskell_checkouts, other: dict) -> None:
    haskell_checkouts("first")
    haskell_checkouts("second", **other)
    first = share("first", LanguageServerId.HASKELL)
    first.put("src/A.hs", "module A where\n", _answer())
    first.close()

    assert share("second", LanguageServerId.HASKELL).get("src/A.hs", "module A where\n") is None


@pytest.mark.parametrize(
    ("contents", "configuration"),
    [
        ("{-# LANGUAGE CPP #-}\nmodule A where\n", {}),
        ("{-# language LambdaCase, CPP #-}\nmodule A where\n", {}),
        ("{-# OPTIONS_GHC -F -pgmF autoexporter #-}\n", {}),
        ("{-# OPTIONS_GHC -Wall -fplugin=P #-}\nmodule A where\n", {}),
        ("{-# OPTIONS -XCPP #-}\nmodule A where\n", {}),
        ("{-# OPTIONS_GHC-cpp #-}\nmodule A where\n", {}),
        ("{-# LANGUAGE{-x-}CPP #-}\nmodule A where\n", {}),
        ("{-# LANGUAGE--x\nCPP #-}\nmodule A where\n", {}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("-threaded", '"-cpp"')}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("library", "build-type: Custom\nlibrary")}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("LambdaCase", "CPP")}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("-threaded", "-fplugin=P")}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("-threaded", "-XCPP")}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("-threaded", '"@options"')}),
        ("module A where\n", {"cabal_file": "library {\n  exposed-modules: A\n}\n"}),
        ("module A where\n", {"cabal_project": "packages: .\nimport: other.project\n"}),
        ("module A where\n", {"cabal_project": "packages: .\n  ../other\n"}),
        ("module A where\n", {"cabal_project": "packages: ./.hidden\n"}),
        ("module A where\n", {"cabal_project": "packages: .\nprogram-options\n  ghc-options: -pgmL x\n"}),
        ("module A where\n", {"hie": "cradle:\n  cabal:\n    cabalProject: config/cabal.project\n"}),
        ("module A where\n", {"hie": "cradle:\n  cabal:\n    cabalProject: cabal.project.missing\n"}),
        ("module A where\n", {"hie": "cradle:\n  cabal:\n    component: x\n"}),
        ("module A where\n", {"cabal_file": CABAL_FILE.replace("-threaded", "-F -pgmF x")}),
        ("module A where\n", {"hie": "cradle:\n  bios:\n    program: ./flags\n"}),
        ("module A where\n", {"hie": "cradle:\n  multi:\n    - path: ./\n      config: {cradle: {stack: }}\n"}),
        ("module A where\n", {"hie": "cradle: {cabal: }\ndependencies: [x]\n"}),
    ],
)
def test_haskell_answers_that_depend_on_something_else_are_not_shared(
    share, haskell_checkouts, database: Path, contents: str, configuration: dict
) -> None:
    haskell_checkouts("first", **configuration)
    symbols = share("first", LanguageServerId.HASKELL)
    symbols.put("src/A.hs", contents, _answer())
    symbols.close()

    assert not database.exists()


def test_warning_options_of_a_haskell_file_do_not_matter(share, haskell_checkouts) -> None:
    haskell_checkouts("first", "second")
    contents = (
        "{-# LANGUAGE LambdaCase,\n    MagicHash #-}\n{-# OPTIONS_GHC -Wno-orphans -fno-warn-unused-imports #-}\n"
        "{-# OPTIONS_HADDOCK hide #-}\nmodule A where\n"
    )
    first = share("first", LanguageServerId.HASKELL)
    first.put("src/A.hs", contents, _answer())
    first.close()

    assert share("second", LanguageServerId.HASKELL).get("src/A.hs", contents) == _answer()


@pytest.mark.parametrize("changed", ["src/A.hs", "p.cabal", "src/new.cabal"])
@pytest.mark.parametrize("is_changed_before_answer", [True, False])
def test_haskell_answers_are_not_shared_after_a_change_since_the_server_started(
    share, haskell_checkouts, tmp_path: Path, database: Path, changed: str, is_changed_before_answer: bool
) -> None:
    if changed == "src/A.hs" and not is_changed_before_answer:
        pytest.skip("an answer describes the contents it was given for")
    haskell_checkouts("first")
    past = time.time() - 60
    for path in [tmp_path / "first", *(tmp_path / "first").rglob("*")]:
        os.utime(path, (past, past))
    symbols = SharedSymbols(
        LanguageServerId.HASKELL, tmp_path / "first", database, 1, lambda: SERVERS[LanguageServerId.HASKELL], time.time_ns() + 2 * 10**9
    )

    def change() -> None:
        time.sleep(1.1)  # beyond the tolerance for the clocks of the file system
        path = tmp_path / "first" / changed
        path.write_text(path.read_text() if path.exists() else CABAL_FILE)

    if is_changed_before_answer:
        change()
    symbols.put("src/A.hs", "module A where\n", _answer())
    if not is_changed_before_answer:
        change()
    symbols.close()

    if database.exists():
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT count(*) FROM entry").fetchone() == (0,)
        connection.close()


def test_answers_are_stored_as_they_were_given(share) -> None:
    answer = _answer()
    first = share("first")
    first.put("a.go", "package a", answer)
    given = json.loads(json.dumps(answer))
    answer[0]["name"] = "changed by the caller"
    first.close()

    assert share("second").get("a.go", "package a") == given


def test_an_unexpected_error_costs_only_the_sharing(share) -> None:
    symbols = share("first")

    def fail() -> str:
        raise RuntimeError("unexpected")

    symbols._get_executable = fail

    assert symbols.get("a.go", "package a") is None
    symbols.put("a.go", "package a", _answer())
    symbols.close()


@pytest.mark.go
def test_the_answers_of_a_running_server_are_shared_between_checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SharedSymbols, "_IMMUTABLE_FOLDER", "/")
    monkeypatch.setattr(SharedSymbolPolicy, "_CLOCK_TOLERANCE_NS", -(10**9))  # the files are created just before the server starts
    requests = []

    def get_symbols(checkout: str) -> list[tuple[str, str]]:
        root = tmp_path / checkout
        root.mkdir()
        (root / "go.mod").write_text("module m\n\ngo 1.21\n")
        (root / "a.go").write_text('package m\n\nfunc F() string { return "😀" }; type T struct{ X int }\n')
        settings = SolidLSPSettings(
            solidlsp_dir=str(tmp_path / "home"),
            project_data_path=str(root / ".serena"),
            ls_specific_settings={LanguageServerId.GO: {"shared_symbol_store": True}},
        )
        server = SolidLanguageServer.create(LanguageServerConfig(ls_id=LanguageServerId.GO), str(root), solidlsp_settings=settings)
        request = server._request_raw_document_symbols
        monkeypatch.setattr(server, "_request_raw_document_symbols", lambda *a, **k: requests.append(checkout) or request(*a, **k))
        with server.start_server_context():
            symbols, _ = server.request_document_symbols("a.go").get_all_symbols_and_roots()
            return [(symbol["name"], symbol["body"].get_text()) for symbol in symbols]

    first, second = get_symbols("first"), get_symbols("second")

    assert requests == ["first"]
    assert first == second
    assert ("F", 'func F() string { return "😀" }') in first


@pytest.mark.parametrize("path", ["a.tmpl", "src/A.lhs", "../a.go"])
def test_only_ordinary_source_files_of_the_project_are_shared(share, haskell_checkouts, database: Path, path: str) -> None:
    haskell_checkouts("first")
    for ls_id in (LanguageServerId.GO, LanguageServerId.HASKELL):
        symbols = share("first", ls_id)
        symbols.put(path, "contents", _answer())
        symbols.close()

    assert not database.exists()


def test_a_go_file_that_changed_since_the_server_started_is_not_shared(tmp_path: Path, database: Path) -> None:
    (tmp_path / "a.go").write_text("package a")
    symbols = SharedSymbols(
        LanguageServerId.GO, tmp_path, database, 1, lambda: SERVERS[LanguageServerId.GO], (tmp_path / "a.go").stat().st_ctime_ns - 1
    )
    symbols.put("a.go", "package a", _answer())
    symbols.close()

    assert not database.exists()


def test_a_changed_haskell_configuration_applies_to_the_next_lookup(share, haskell_checkouts, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(HaskellSharedSymbolPolicy, "_CHECK_INTERVAL", 0)
    haskell_checkouts("first", "second")
    first = share("first", LanguageServerId.HASKELL)
    first.put("src/A.hs", "module A where\n", _answer())
    first.close()
    second = share("second", LanguageServerId.HASKELL)
    assert second.get("src/A.hs", "module A where\n") == _answer()

    (tmp_path / "second" / "src" / "hie.yaml").write_text("cradle:\n  cabal:\n")
    assert second.get("src/A.hs", "module A where\n") is None


def test_a_configuration_in_a_folder_with_the_name_of_a_build_folder_counts(
    share, haskell_checkouts, tmp_path: Path, database: Path
) -> None:
    haskell_checkouts("first", cabal_project="packages: .\n")
    (tmp_path / "first" / "distributed").mkdir()
    (tmp_path / "first" / "distributed" / "hie.yaml").write_text("cradle:\n  bios:\n    program: ./flags\n")
    symbols = share("first", LanguageServerId.HASKELL)
    symbols.put("src/A.hs", "module A where\n", _answer())
    symbols.close()

    assert not database.exists()


def test_files_behind_a_link_or_with_an_undecodable_name_are_not_shared(share, tmp_path: Path, database: Path) -> None:
    (tmp_path / "first" / "real").mkdir(parents=True)
    (tmp_path / "first" / "link").symlink_to(tmp_path / "first" / "real")
    symbols = share("first")
    symbols.put("link/a.go", "package a", _answer())
    symbols.put("a\udcff.go", "package a", _answer())
    symbols.flush()
    assert not database.exists()

    symbols.put("real/a.go", "package a", _answer())
    symbols.close()
    assert share("second").get("real/a.go", "package a") == _answer()


def test_a_folder_moved_in_place_of_another_one_counts_as_changed(tmp_path: Path, database: Path) -> None:
    root = tmp_path / "first"
    for folder in ("src", "other"):
        (root / folder).mkdir(parents=True)
        (root / folder / "a.go").write_text("package a")
    time.sleep(1.2)  # beyond the tolerance for the clocks of the file system
    symbols = SharedSymbols(LanguageServerId.GO, root, database, 1, lambda: SERVERS[LanguageServerId.GO], time.time_ns())
    (root / "src").rename(root / "old")
    (root / "other").rename(root / "src")
    symbols.put("src/a.go", "package a", _answer())
    symbols.close()

    assert not database.exists()
