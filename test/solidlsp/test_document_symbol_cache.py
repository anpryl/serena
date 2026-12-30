# SPDX-License-Identifier: MIT

import os
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from solidlsp.ls import LSPFileBuffer
from solidlsp.ls_config import LanguageServerId
from test.conftest import get_repo_path, start_ls_context
from test.solidlsp.conftest import document_symbol_names


@pytest.mark.parametrize(
    "ls_id, filename, changed_settings",
    [
        pytest.param(LanguageServerId.CPP, "a.cpp", {"compile_commands_dir": ".serena-alt"}, marks=pytest.mark.cpp),
        pytest.param(LanguageServerId.GO, "main.go", {"gopls_settings": {"buildFlags": ["-tags=foo"]}}, marks=pytest.mark.go),
    ],
)
def test_document_symbol_cache_respects_build_context(
    tmp_path: Path, ls_id: LanguageServerId, filename: str, changed_settings: dict[str, Any]
) -> None:
    """Persisted symbols can be reused across restarts only in the same build context."""
    repo = shutil.copytree(get_repo_path(ls_id), tmp_path / "test_repo", ignore=shutil.ignore_patterns(".serena"))

    # populate the cache in the default build context
    with start_ls_context(ls_id, repo_path=str(repo)) as ls:
        assert "main" in document_symbol_names(ls, filename)
        ls.save_cache()

    # reuse the persisted symbols without another language server request
    with start_ls_context(ls_id, repo_path=str(repo)) as ls:
        with patch.object(ls.server.send, "document_symbol", wraps=ls.server.send.document_symbol) as request:
            assert "main" in document_symbol_names(ls, filename)
            request.assert_not_called()

    # fetch fresh symbols for the unchanged file under different build settings
    with start_ls_context(ls_id, repo_path=str(repo), ls_specific_settings={ls_id: changed_settings}) as ls:
        with patch.object(ls.server.send, "document_symbol", wraps=ls.server.send.document_symbol) as request:
            assert "main" in document_symbol_names(ls, filename)
            request.assert_called()


@pytest.mark.msl
def test_full_symbol_tree_prunes_only_deleted_files(tmp_path: Path) -> None:
    """A full traversal evicts deleted files but preserves cached symbols outside the scanned folders."""
    removed = tmp_path / "src" / "removed.mrc"
    removed.parent.mkdir()
    contents = "alias removed { echo -a removed }\n"
    removed.write_text(contents, encoding="utf-8")
    (tmp_path / "retained.mrc").write_text("alias retained { echo -a retained }\n", encoding="utf-8")

    with start_ls_context(LanguageServerId.MSL, repo_path=str(tmp_path), workspace_folders=["src"]) as ls:
        # persist both files before the deletion
        assert document_symbol_names(ls, "src/removed.mrc") == ["removed"]
        assert document_symbol_names(ls, "retained.mrc") == ["retained"]
        ls.save_cache()

        # save the result of a traversal with no new symbols
        removed.unlink()
        ls.request_full_symbol_tree()
        ls.save_cache()

    # restore identical contents so that only eviction can account for a cache miss
    removed.write_text(contents, encoding="utf-8")
    with start_ls_context(LanguageServerId.MSL, repo_path=str(tmp_path), workspace_folders=["src"]) as ls:
        with patch.object(ls.server.send, "document_symbol", wraps=ls.server.send.document_symbol) as request:
            assert document_symbol_names(ls, "retained.mrc") == ["retained"]
            request.assert_not_called()
            assert document_symbol_names(ls, "src/removed.mrc") == ["removed"]
            request.assert_called()


@pytest.mark.msl
@pytest.mark.parametrize("save_after_answer", [False, True], ids=["before_opening", "after_answer"])
def test_file_saved_during_the_request_does_not_change_the_symbols_of_its_earlier_contents(tmp_path: Path, save_after_answer: bool) -> None:
    """A file that is saved while its symbols are requested, and then restored, has the symbols of the restored contents."""
    source = tmp_path / "a.mrc"
    original, saved = "alias original { echo -a 1 }\n", "\n\nalias saved { echo -a 2 }\n"
    source.write_text(original, encoding="utf-8")

    def write(contents: str) -> None:
        # a distinctly later modification time makes the change visible whatever the file system's resolution
        modification_time = source.stat().st_mtime + 10
        source.write_text(contents, encoding="utf-8")
        os.utime(source, (modification_time, modification_time))

    with start_ls_context(LanguageServerId.MSL, repo_path=str(tmp_path)) as ls:
        # save the file once during the request, before or after the language server learns its contents
        request, can_open = ls.server.send.document_symbol, ls.can_open_in_ls

        def request_then_save(params: Any) -> Any:
            response = request(params)
            write(saved)
            return response

        def save_then_open(file_buffer: LSPFileBuffer) -> bool:
            write(saved)
            return can_open(file_buffer)

        with (
            patch.object(ls.server.send, "document_symbol", request_then_save)
            if save_after_answer
            else patch.object(ls, "can_open_in_ls", save_then_open)
        ):
            ls.request_document_symbols("a.mrc")

        write(original)
        (symbol,) = ls.request_document_symbols("a.mrc").root_symbols
        assert symbol["name"] == "original"
        assert symbol["body"].get_text() == original.strip()


@pytest.mark.msl
def test_file_saved_and_restored_during_the_request_has_the_symbols_of_the_restored_contents(tmp_path: Path) -> None:
    source = tmp_path / "a.mrc"
    original, saved = "alias original { echo -a 1 }\n", "\n\nalias saved { echo -a 2 }\n"
    source.write_text(original, encoding="utf-8")

    def write(contents: str) -> None:
        modification_time = source.stat().st_mtime + 10
        source.write_text(contents, encoding="utf-8")
        os.utime(source, (modification_time, modification_time))

    with start_ls_context(LanguageServerId.MSL, repo_path=str(tmp_path)) as ls:
        # the language server learns the saved contents, and the original ones are back when it has answered
        request, can_open = ls.server.send.document_symbol, ls.can_open_in_ls

        def request_then_restore(params: Any) -> Any:
            response = request(params)
            write(original)
            return response

        def save_then_open(file_buffer: LSPFileBuffer) -> bool:
            write(saved)
            return can_open(file_buffer)

        with patch.object(ls.server.send, "document_symbol", request_then_restore), patch.object(ls, "can_open_in_ls", save_then_open):
            ls.request_document_symbols("a.mrc")

        (symbol,) = ls.request_document_symbols("a.mrc").root_symbols
        assert symbol["name"] == "original"
        assert symbol["body"].get_text() == original.strip()


@pytest.mark.msl
@pytest.mark.skipif(sys.platform != "win32", reason="Windows accepts both path separators")
def test_windows_path_separators_share_document_symbols(tmp_path: Path) -> None:
    """Changing path separators reuses symbols without reopening the document in the language server."""
    source = tmp_path / "src" / "greet.mrc"
    source.parent.mkdir()
    source.write_text("alias greet { echo -a Hi }\n", encoding="utf-8")

    with start_ls_context(LanguageServerId.MSL, repo_path=str(tmp_path)) as ls:
        with (
            patch.object(ls.server.notify, "did_open_text_document", wraps=ls.server.notify.did_open_text_document) as did_open,
            patch.object(ls.server.send, "document_symbol", wraps=ls.server.send.document_symbol) as request,
            patch.object(ls.server.notify, "did_close_text_document", wraps=ls.server.notify.did_close_text_document) as did_close,
        ):
            assert document_symbol_names(ls, "src/greet.mrc") == ["greet"]
            assert document_symbol_names(ls, r"src\greet.mrc") == ["greet"]
            did_open.assert_called_once()
            request.assert_called_once()
            did_close.assert_called_once()
