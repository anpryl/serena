"""
The symbols of a file are shared between checkouts only if the language server's answer is certain to be right in each of them.
"""

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from solidlsp.ls import SolidLanguageServer
from solidlsp.ls_config import LanguageServerConfig, LanguageServerId
from solidlsp.settings import SolidLSPSettings
from solidlsp.shared_symbols import GoSharedSymbols, HaskellSharedSymbols, SharedSymbols, SharedSymbolStore

GOPLS = "/nix/store/abc-gopls/bin/gopls"


@pytest.fixture
def database(tmp_path: Path) -> Path:
    return tmp_path / "home" / "shared_symbols" / "symbols.sqlite3"


@pytest.fixture
def share(tmp_path: Path, database: Path) -> Callable[..., SharedSymbols]:
    """
    Creates the shared symbols of a server on a checkout, which is created if it does not exist.
    """

    def create(checkout: str, executable: str | None = GOPLS, version: object = 1, symbols_class: type = GoSharedSymbols) -> SharedSymbols:
        root = tmp_path / checkout
        root.mkdir(exist_ok=True)
        started_in_ns = 60 * 10**9  # such that the checkout's files count as older than the server
        symbols = symbols_class(root, database, version, lambda: executable, time.time_ns() + started_in_ns)
        put = symbols.put

        def put_for_existing_file(path: str, contents: str, answer: list) -> None:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).touch()
            put(path, contents, answer)

        symbols.put = put_for_existing_file
        return symbols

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


@pytest.mark.parametrize("damaged_column", ["path", "content", "context_id"])
def test_an_entry_of_another_file_is_not_taken_for_the_requested_one(share, database: Path, damaged_column: str) -> None:
    first = share("first")
    first.put("a.go", "package a", _answer())
    first.close()
    requested = {
        "path": ("b.go", "package a", {}),
        "content": ("a.go", "package b", {}),
        "context_id": ("a.go", "package a", {"version": 2}),
    }
    path, contents, other = requested[damaged_column]
    second = share("second", **other)
    second.put(path, contents, _answer("g"))
    second.close()
    with sqlite3.connect(database) as connection:
        ((first_answer,), _) = connection.execute("SELECT symbols FROM entry ORDER BY rowid").fetchall()
        connection.execute("UPDATE entry SET symbols = ?", (first_answer,))
    connection.close()

    assert share("third").get("a.go", "package a") == _answer()
    assert share("third", **other).get(path, contents) is None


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
    monkeypatch.setattr(SharedSymbols, "_CLOCK_TOLERANCE_NS", -(10**9))  # the files are created just before the server starts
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


@pytest.mark.parametrize("path", ["a.tmpl", "../a.go"])
def test_only_go_files_of_the_project_are_shared(share, database: Path, path: str) -> None:
    symbols = share("first")
    symbols.put(path, "contents", _answer())
    symbols.close()

    assert not database.exists()


def test_a_go_file_that_changed_since_the_server_started_is_not_shared(tmp_path: Path, database: Path) -> None:
    (tmp_path / "a.go").write_text("package a")
    symbols = GoSharedSymbols(tmp_path, database, 1, lambda: GOPLS, (tmp_path / "a.go").stat().st_ctime_ns - 1)
    symbols.put("a.go", "package a", _answer())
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


def test_a_file_that_disappears_costs_only_its_own_entry(share, tmp_path: Path) -> None:
    first = share("first")
    first.put("a.go", "package a", _answer())
    SharedSymbols.put(first, "deleted.go", "package a", _answer())
    first.put("b.go", "package a", _answer())
    first.close()

    second = share("second")
    assert [second.get(path, "package a") is not None for path in ("a.go", "deleted.go", "b.go")] == [True, False, True]


def test_a_folder_moved_in_place_of_another_one_counts_as_changed(tmp_path: Path, database: Path) -> None:
    root = tmp_path / "first"
    for folder in ("src", "other"):
        (root / folder).mkdir(parents=True)
        (root / folder / "a.go").write_text("package a")
    time.sleep(1.2)  # beyond the tolerance for the clocks of the file system
    symbols = GoSharedSymbols(root, database, 1, lambda: GOPLS, time.time_ns())
    (root / "src").rename(root / "old")
    (root / "other").rename(root / "src")
    symbols.put("src/a.go", "package a", _answer())
    symbols.close()

    assert not database.exists()


HLS = "/nix/store/abc-hls/bin/.haskell-language-server-9.12.4-unwrapped"
CABAL_FILE = """\
cabal-version: 2.4
name: p
version: 0.1
build-type: Simple
library
  exposed-modules:
      A
  hs-source-dirs: src
  build-depends: base
  default-extensions: LambdaCase
  default-language: GHC2021
"""


@pytest.fixture
def share_haskell(share, tmp_path: Path) -> Callable[..., SharedSymbols]:
    """
    Creates the shared symbols of HLS on a checkout of a cabal project with the given cabal file.
    """

    def create(checkout: str, cabal_file: str = CABAL_FILE) -> SharedSymbols:
        root = tmp_path / checkout
        (root / "src").mkdir(parents=True, exist_ok=True)
        (root / "hie.yaml").write_text("cradle:\n  cabal:\n")
        (root / "cabal.project").write_text("packages: .\n")
        (root / "p.cabal").write_text(cabal_file)
        return share(checkout, executable=HLS, symbols_class=HaskellSharedSymbols)

    return create


def test_haskell_answers_are_shared_between_checkouts_with_the_same_parse_options(share_haskell) -> None:
    first = share_haskell("first")
    first.put("src/A.hs", "module A where", _answer())
    first.close()

    other_modules = CABAL_FILE.replace("      A\n", "      A\n      B\n").replace("base", "base, text").replace("0.1", "0.2")
    assert share_haskell("second", other_modules).get("src/A.hs", "module A where") == _answer()


@pytest.mark.parametrize(
    "change",
    [("LambdaCase", "MagicHash"), ("GHC2021", "Haskell2010"), ("cabal-version: 2.4", "cabal-version: 3.0")],
    ids=["extension", "language", "cabal version"],
)
def test_haskell_answers_are_not_found_under_other_parse_options(share_haskell, change: tuple[str, str]) -> None:
    first = share_haskell("first")
    first.put("src/A.hs", "module A where", _answer())
    first.close()

    assert share_haskell("second", CABAL_FILE.replace(*change)).get("src/A.hs", "module A where") is None


@pytest.mark.parametrize(
    ("path", "contents", "cabal_file"),
    [
        ("src/A.hs", "{-# LANGUAGE CPP #-}\nmodule A where", CABAL_FILE),
        ("src/A.hs", "module A where", CABAL_FILE.replace("LambdaCase", "CPP")),
        ("Setup.hs", "module Main where", CABAL_FILE),
    ],
    ids=["file", "package", "outside the package"],
)
def test_haskell_answers_that_may_depend_on_something_else_are_not_shared(
    share_haskell, database: Path, path: str, contents: str, cabal_file: str
) -> None:
    symbols = share_haskell("first", cabal_file)
    symbols.put(path, contents, _answer())
    symbols.close()

    assert not database.exists()


def _touch(path: Path) -> None:
    path.write_text(path.read_text())


@pytest.mark.parametrize(
    ("extra_file", "change"),
    [
        (None, lambda root: _touch(root / "hie.yaml")),
        (None, lambda root: _touch(root / "cabal.project")),
        (None, lambda root: _touch(root / "p.cabal")),
        (None, lambda root: _touch(root / "src" / "A.hs")),
        ("cabal.project.local", lambda root: (root / "cabal.project.local").unlink()),
        ("src/hie.yaml", lambda root: (root / "src" / "hie.yaml").unlink()),
    ],
    ids=["hie.yaml", "cabal project", "cabal file", "source file", "removed beside the project file", "removed beside the source file"],
)
def test_haskell_answers_are_not_shared_after_a_change_since_the_server_started(
    share_haskell, tmp_path: Path, database: Path, extra_file: str | None, change: Callable[[Path], object]
) -> None:
    share_haskell("first").close()
    root = tmp_path / "first"
    for name in ("src/A.hs", extra_file):
        if name is not None:
            (root / name).write_text("module A where")
    time.sleep(1.2)  # beyond the tolerance for the clocks of the file system

    def put_answer() -> None:
        symbols = HaskellSharedSymbols(root, database, 1, lambda: HLS, time.time_ns())
        if not is_changed:
            change(root)
        symbols.put("src/A.hs", "module A where", _answer())
        symbols.close()

    is_changed = False
    put_answer()
    assert not database.exists()

    # a server that is started after the change
    time.sleep(1.2)
    is_changed = True
    put_answer()
    assert database.exists()
