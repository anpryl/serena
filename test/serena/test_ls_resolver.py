import os
from pathlib import Path

import pytest

from serena.config.serena_config import SerenaConfig
from serena.ls_resolver import LanguageServerResolver
from solidlsp.ls_config import LanguageServerId, LanguageServerRegistry


def _resolver(ls_priorities: dict[str, int] | None = None, ls_specific_settings: dict | None = None) -> LanguageServerResolver:
    return LanguageServerResolver(LanguageServerRegistry.get_instance(), SerenaConfig(ls_priorities=ls_priorities), ls_specific_settings)


@pytest.mark.parametrize(
    ("relative_path", "expected"),
    [
        ("src/pkg/module.py", LanguageServerId.PYTHON),
        ("web/index.ts", LanguageServerId.TYPESCRIPT),
        ("web/App.vue", LanguageServerId.VUE),
        ("cmd/main.go", LanguageServerId.GO),
        ("flake.nix", LanguageServerId.NIX),
        ("scripts/deploy.sh", LanguageServerId.BASH),
        ("src/Main.CPP", LanguageServerId.CPP),
        ("ebin/app.app.src", LanguageServerId.ERLANG),
    ],
)
def test_a_file_is_served_by_the_highest_priority_server_accepting_its_name(relative_path: str, expected: LanguageServerId) -> None:
    assert _resolver().resolve(relative_path) == expected


@pytest.mark.parametrize("relative_path", ["README.md", "package.json", "docs/notes.txt", "Makefile", "src"])
def test_a_file_no_programming_language_server_accepts_resolves_to_nothing(relative_path: str) -> None:
    assert _resolver().resolve(relative_path) is None


def test_servers_of_equal_priority_are_chosen_in_registry_order() -> None:
    assert _resolver().resolve("src/view.m") == LanguageServerId.CPP


@pytest.mark.parametrize(
    ("ls_priorities", "relative_path", "expected"),
    [
        ({"python_jedi": 5}, "module.py", LanguageServerId.PYTHON_JEDI),
        ({"vue": 3}, "index.ts", LanguageServerId.VUE),
        ({"matlab": 3}, "view.m", LanguageServerId.MATLAB),
    ],
)
def test_configured_priorities_change_the_chosen_server(
    ls_priorities: dict[str, int], relative_path: str, expected: LanguageServerId
) -> None:
    assert _resolver(ls_priorities).resolve(relative_path) == expected


def test_a_server_with_priority_zero_serves_no_file() -> None:
    assert _resolver({"go": 0}).resolve("main.go") is None


def test_code_extensions_cover_the_files_that_resolve() -> None:
    extensions = _resolver().code_extensions()

    assert {".py", ".go", ".nix", ".sh", ".ts", ".vue"} <= set(extensions)
    assert ".md" not in extensions


def test_extensions_configured_in_a_servers_file_filter_resolve_to_it_before_it_starts() -> None:
    resolver = _resolver(ls_specific_settings={"perl": {"file_filter": [".cgi"]}, "php": {"file_filter": [".module"]}})

    assert resolver.resolve("bin/run.cgi") == LanguageServerId.PERL
    assert resolver.resolve("modules/views.module") == LanguageServerId.PHP
    assert {".cgi", ".module"} <= set(resolver.code_extensions())


def test_a_script_without_an_extension_is_served_by_the_server_of_its_shebang_line(tmp_path: Path) -> None:
    (tmp_path / "deploy").write_text("#!/usr/bin/env bash\n")
    (tmp_path / "check").write_text("#!/usr/bin/env python3\n")
    (tmp_path / "LICENSE").write_text("Just prose.\n")
    (tmp_path / "notes.txt").write_text("#!/bin/bash\n")
    resolver = LanguageServerResolver(LanguageServerRegistry.get_instance(), SerenaConfig(), project_root=str(tmp_path))

    assert resolver.resolve("deploy") == LanguageServerId.BASH
    assert resolver.resolve(str(tmp_path / "check")) == LanguageServerId.PYTHON
    assert resolver.resolve("LICENSE") is None
    assert resolver.resolve("notes.txt") is None


def test_a_replaced_script_is_served_by_the_server_of_its_present_shebang_line(tmp_path: Path) -> None:
    script = tmp_path / "deploy"
    script.write_text("#!/usr/bin/env bash\n")
    resolver = LanguageServerResolver(LanguageServerRegistry.get_instance(), SerenaConfig(), project_root=str(tmp_path))
    assert resolver.resolve("deploy") == LanguageServerId.BASH
    assert not LanguageServerId.PYTHON.get_source_fn_matcher().is_relevant_file(str(script))

    # a replacement that keeps the modification time, as `cp -p` and `rsync -t` do
    modification_time = script.stat().st_mtime_ns
    replacement = tmp_path / "replacement"
    replacement.write_text("#!/usr/bin/env python3\n")
    os.utime(replacement, ns=(modification_time, modification_time))
    replacement.replace(script)

    assert resolver.resolve("deploy") == LanguageServerId.PYTHON
    assert LanguageServerId.PYTHON.get_source_fn_matcher().is_relevant_file(str(script))
