"""
Unit tests for :class:`serena.project.MemoriesManager` helpers that do not
require touching the filesystem (in particular, :meth:`rename_references_to_memory`
and :meth:`_prepare_name`).
"""

import contextlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from serena.memories import memory_manager
from serena.memories.memory_manager import MemorySecretFoundError, MemorySecretScanError
from serena.memories.memory_reference_analysis import (
    HIGH_CONFIDENCE_NAME_LENGTH,
    MAX_STALE_REFERENCE_CANDIDATES,
    NAME_SIMILARITY_THRESHOLD,
    compute_name_similarity,
    find_stale_reference_candidates,
)
from serena.project import MemoryManager
from serena.util import file_system


@pytest.fixture
def manager() -> MemoryManager:
    # serena_data_folder=None: the tested helpers do not access the filesystem
    return MemoryManager(serena_data_folder=None)


class TestPrepareName:
    @pytest.mark.parametrize(
        "name",
        [
            "memory",
            "emergency",
            "meeting_notes",
            "em-dash",
            "ml_notes",
            "embedding",
            "e",
            "m",
            "mem",
            ":colon_prefixed_unlikely",
        ],
    )
    def test_does_not_strip_partial_prefix_chars_from_real_names(self, manager: MemoryManager, name: str) -> None:
        """A regression guard: previously used ``str.lstrip("mem:")`` which strips any leading m/e/:."""
        assert manager._sanitize_name(name) == name

    @pytest.mark.parametrize(
        ("input_name", "expected"),
        [
            ("mem:foo", "foo"),
            ("mem:foo/bar", "foo/bar"),
            ("mem:memory", "memory"),  # prefix is removed only once, not greedily
            ("mem:", ""),
        ],
    )
    def test_strips_mem_prefix_only_when_actually_a_prefix(self, manager: MemoryManager, input_name: str, expected: str) -> None:
        assert manager._sanitize_name(input_name) == expected

    @pytest.mark.parametrize(
        ("input_name", "expected"),
        [
            ("foo.md", "foo"),
            ("topic/foo.md", "topic/foo"),
            ("a.md.notes", "a.md.notes"),  # ".md" must only be stripped as trailing extension
            ("foo.markdown", "foo.markdown"),
            (".md", ""),
        ],
    )
    def test_strips_md_only_as_suffix(self, manager: MemoryManager, input_name: str, expected: str) -> None:
        assert manager._sanitize_name(input_name) == expected

    def test_normalizes_os_separator(self, manager: MemoryManager) -> None:
        assert manager._sanitize_name(f"topic{os.sep}sub{os.sep}name") == "topic/sub/name"

    def test_combined_normalizations(self, manager: MemoryManager) -> None:
        assert manager._sanitize_name(f"mem:topic{os.sep}foo.md") == "topic/foo"


class TestRenameReferencesToMemory:
    @pytest.mark.parametrize(
        ("content", "old_name", "new_name", "expected_content", "expected_count"),
        [
            # simple cases
            pytest.param("see mem:foo for details", "foo", "bar", "see mem:bar for details", 1, id="simple"),
            pytest.param("nothing to see here", "foo", "bar", "nothing to see here", 0, id="no_match"),
            pytest.param(
                "mem:foo and mem:foo and `mem:foo`",
                "foo",
                "bar",
                "mem:bar and mem:bar and `mem:bar`",
                3,
                id="multiple_occurrences",
            ),
            # boundaries
            pytest.param("mem:foo rest", "foo", "bar", "mem:bar rest", 1, id="start_of_string"),
            pytest.param("prefix mem:foo", "foo", "bar", "prefix mem:bar", 1, id="end_of_string"),
            pytest.param("mem:foo", "foo", "bar", "mem:bar", 1, id="entire_string"),
            # must NOT match: embedded in longer name
            pytest.param("`mem:foobar`", "foo", "bar", "`mem:foobar`", 0, id="longer_suffix"),
            pytest.param("`mem:foo/sub`", "foo", "bar", "`mem:foo/sub`", 0, id="subtopic"),
            pytest.param("mem:foo-extra", "foo", "bar", "mem:foo-extra", 0, id="hyphen_suffix"),
            pytest.param("mem:foo_extra", "foo", "bar", "mem:foo_extra", 0, id="underscore_suffix"),
            pytest.param("xmem:foo", "foo", "bar", "xmem:foo", 0, id="preceded_by_name_char"),
            # boundaries on non-name characters
            pytest.param("see `mem:foo.md`", "foo", "bar", "see `mem:bar.md`", 1, id="md_extension_suffix"),
            # topic renames
            pytest.param("`mem:foo/bar`", "foo/bar", "baz", "`mem:baz`", 1, id="topic_to_flat"),
            pytest.param("`mem:foo`", "foo/bar", "baz", "`mem:foo`", 0, id="parent_does_not_match_topic"),
            pytest.param("`mem:foo`", "foo", "topic/bar", "`mem:topic/bar`", 1, id="flat_to_topic"),
            # regex-meta safety
            pytest.param("`mem:a.b`", "a.b", "c", "`mem:c`", 1, id="dot_in_old_name_literal"),
            pytest.param("`mem:axb`", "a.b", "c", "`mem:axb`", 0, id="dot_in_old_name_not_wildcard"),
            # mixed
            pytest.param(
                "valid `mem:foo`, embedded mem:foobar, subtopic mem:foo/x, and another `mem:foo`.",
                "foo",
                "bar",
                "valid `mem:bar`, embedded mem:foobar, subtopic mem:foo/x, and another `mem:bar`.",
                2,
                id="mixed_matching_and_nonmatching",
            ),
            # input names that previously broke due to lstrip("mem:") in _add_reference_prefix
            pytest.param("see `mem:memory`", "memory", "diary", "see `mem:diary`", 1, id="old_name_starts_with_m"),
            pytest.param("see `mem:emergency`", "emergency", "incident", "see `mem:incident`", 1, id="old_name_starts_with_e"),
            pytest.param("see `mem:foo`", "foo", "memory", "see `mem:memory`", 1, id="new_name_starts_with_m"),
        ],
    )
    def test_rename(
        self,
        manager: MemoryManager,
        content: str,
        old_name: str,
        new_name: str,
        expected_content: str,
        expected_count: int,
    ) -> None:
        result, n = manager.rename_references_to_memory(content, old_name, new_name)
        assert result == expected_content
        assert n == expected_count

    @pytest.mark.parametrize(
        "delimiter_pair",
        [
            # one case per structural class of surrounding character (asymmetric pair, whitespace,
            # punctuation, none); the boundary regex only distinguishes "name char" vs "non-name char",
            # so further variants exercise the same code path.
            ("`", "`"),
            ("(", ")"),
            (" ", " "),
            ("", ""),  # raw, no delimiters
        ],
    )
    def test_replacement_inside_various_delimiters(self, manager: MemoryManager, delimiter_pair: tuple[str, str]) -> None:
        left, right = delimiter_pair
        content = f"{left}mem:foo{right}"
        result, n = manager.rename_references_to_memory(content, "foo", "bar")
        assert result == f"{left}mem:bar{right}"
        assert n == 1


class TestNameSimilarity:
    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            # exact match (and case-insensitive) -> 1.0
            pytest.param("foo", "foo", 1.0, id="identical"),
            pytest.param("Foo", "foo", 1.0, id="case_insensitive"),
            # version-suffix renames are normalized away -> 1.0
            pytest.param("auth_v1", "auth_v2", 1.0, id="version_suffix_rename"),
            pytest.param("auth_old", "auth", 1.0, id="old_suffix_normalized"),
            pytest.param("auth_legacy", "auth", 1.0, id="legacy_suffix_normalized"),
            # flat <-> topic basename move: canonical rename, fully confident
            pytest.param("a/b/c/login", "login", 1.0, id="topic_move_to_flat"),
            pytest.param("login", "auth/login", 1.0, id="flat_to_topic_move"),
            # both sides share a prefix token AND basename: high confidence
            pytest.param("auth/login", "auth/v2/login", 0.75, id="basename_match_shared_prefix"),
        ],
    )
    def test_high_similarity_cases(self, manager: MemoryManager, a: str, b: str, expected: float) -> None:
        assert compute_name_similarity(a, b) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            # completely unrelated names should be below threshold
            pytest.param("authentication", "database", id="unrelated_long"),
            pytest.param("api/users", "logging/handlers", id="unrelated_topic_paths"),
            # short names without strong token signals must hit the short-name floor
            pytest.param("foo", "bar", id="short_names_unrelated"),
            pytest.param("foo", "for", id="short_names_typo_distance"),
            # IMPORTANT: same basename under unrelated topic prefixes is NOT a rename.
            # `auth/login` and `security/login` are two different login flows in different
            # subsystems; `topic1/topic2/core` and `topic3/topic5/core` are unrelated.
            pytest.param("auth/login", "security/login", id="same_basename_unrelated_prefixes"),
            pytest.param("topic1/topic2/core", "topic3/topic5/core", id="same_basename_disjoint_prefix_tokens"),
        ],
    )
    def test_below_threshold_cases(self, manager: MemoryManager, a: str, b: str) -> None:
        assert compute_name_similarity(a, b) < NAME_SIMILARITY_THRESHOLD

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            # prefix/suffix extensions: caught by sequence ratio / containment, even though Jaccard is 0
            pytest.param("auth", "authentication", id="prefix_extension"),
            pytest.param("login", "user_login", id="token_extension"),
            # typos on longer names: caught by sequence ratio
            pytest.param("authentication", "autentication", id="typo_in_long_name"),
            # token reorder / partial overlap
            pytest.param("user_login_flow", "login_flow", id="partial_token_overlap"),
        ],
    )
    def test_above_threshold_cases(self, manager: MemoryManager, a: str, b: str) -> None:
        assert compute_name_similarity(a, b) >= NAME_SIMILARITY_THRESHOLD

    def test_symmetry(self, manager: MemoryManager) -> None:
        # similarity is order-independent
        assert compute_name_similarity("auth/login", "security/login") == compute_name_similarity("security/login", "auth/login")

    def test_cross_topic_suffix_coincidence_is_rejected(self, manager: MemoryManager) -> None:
        """
        Regression: when two long names live under *different* topic prefixes and share
        only a single trailing token (e.g. ``-subtleties``), the score must collapse to
        zero. Without the cross-topic gate, SequenceMatcher returns ~0.55+ on these
        purely on shared characters, flooding stale-reference candidate lists with
        unrelated memories from neighbouring subsystems.
        """
        target = "frontend/plugin-api-runtime-subtleties"
        # different topic prefix + only the generic "subtleties" trailing token shared -> 0
        for other in (
            "backend/rpc-db-worker-subtleties",
            "render-wasm/ffi-rendering-subtleties",
            "common/grid-layout-subtleties",
        ):
            assert compute_name_similarity(target, other) == 0.0, f"cross-topic suffix coincidence with {other} must be rejected"
        # contrast: *same* prefix is treated leniently — the gate must not apply, so the
        # score is non-zero even if it still falls under the similarity threshold
        same_prefix_score = compute_name_similarity(target, "frontend/routing-app-shell-subtleties")
        assert same_prefix_score > 0.0

    def test_find_candidates_ranks_by_descending_similarity(self, manager: MemoryManager) -> None:
        existing = ["auth/login", "security/login", "database", "authentication"]
        candidates = find_stale_reference_candidates("login", existing)
        # both auth/login and security/login share basename `login` -> tied at 1.0; expect them first, alphabetical tiebreak
        assert candidates[:2] == ["auth/login", "security/login"]
        # `database` is unrelated and must not appear
        assert "database" not in candidates

    def test_find_candidates_returns_empty_below_threshold(self, manager: MemoryManager) -> None:
        existing = ["completely_unrelated", "another_thing"]
        assert find_stale_reference_candidates("foo", existing) == []

    def test_find_candidates_custom_threshold(self, manager: MemoryManager) -> None:
        # raising the threshold filters out borderline matches
        existing = ["authentication"]
        loose = find_stale_reference_candidates("auth", existing, threshold=0.2)
        strict = find_stale_reference_candidates("auth", existing, threshold=0.95)
        assert loose == ["authentication"]
        assert strict == []


@pytest.fixture
def fs_manager(tmp_path) -> MemoryManager:
    """A MemoriesManager backed by tmp_path with no read-only patterns."""
    return MemoryManager(serena_data_folder=tmp_path)


def _write(manager: MemoryManager, name: str, content: str) -> None:
    manager.save_memory(name, content, is_tool_context=False)


class TestSaveAndEditMemoryAreAtomic:
    """Regression for issue #1958: ``save_memory``/``edit_memory`` used a plain
    ``open(path, "w")``, which truncates the file before the new content is written. An
    interrupted write (crash, OOM kill, disk full) then loses the previous content entirely.
    """

    @staticmethod
    def _install_crashing_fdopen(monkeypatch) -> None:
        real_fdopen = os.fdopen

        def crashing_fdopen(fd, *args, **kwargs):
            f = real_fdopen(fd, *args, **kwargs)
            real_write = f.write

            def crashing_write(data):
                real_write(data[: len(data) // 4])
                f.flush()
                raise RuntimeError("simulated crash mid-write")

            f.write = crashing_write
            return f

        monkeypatch.setattr(file_system.os, "fdopen", crashing_fdopen)

    def test_save_memory_preserves_prior_content_on_interrupted_write(self, fs_manager: MemoryManager, monkeypatch) -> None:
        _write(fs_manager, "notes", "original notes" * 20)
        self._install_crashing_fdopen(monkeypatch)

        with pytest.raises(RuntimeError, match="simulated crash mid-write"):
            fs_manager.save_memory("notes", "new notes that never fully arrive" * 20, is_tool_context=False)

        assert fs_manager.load_memory("notes") == "original notes" * 20

    def test_edit_memory_preserves_prior_content_on_interrupted_write(self, fs_manager: MemoryManager, monkeypatch) -> None:
        _write(fs_manager, "notes", "the original needle is here" * 20)
        self._install_crashing_fdopen(monkeypatch)

        with pytest.raises(RuntimeError, match="simulated crash mid-write"):
            fs_manager.edit_memory(
                "notes",
                needle="original needle",
                repl="replacement needle",
                mode="literal",
                allow_multiple_occurrences=True,
                is_tool_context=False,
            )

        assert fs_manager.load_memory("notes") == "the original needle is here" * 20

    @pytest.mark.skipif(sys.platform == "win32", reason="os.chmod does not set POSIX group/other bits on Windows")
    def test_save_memory_preserves_existing_file_permissions(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "notes", "original notes")
        path = fs_manager.get_memory_file_path("notes")
        os.chmod(path, 0o644)

        fs_manager.save_memory("notes", "updated notes", is_tool_context=False)

        assert stat.S_IMODE(os.stat(path).st_mode) == 0o644

    @pytest.mark.skipif(sys.platform == "win32", reason="os.chmod does not set POSIX group/other bits on Windows")
    def test_edit_memory_preserves_existing_file_permissions(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "notes", "the original needle is here")
        path = fs_manager.get_memory_file_path("notes")
        os.chmod(path, 0o644)

        fs_manager.edit_memory(
            "notes",
            needle="original needle",
            repl="replacement needle",
            mode="literal",
            allow_multiple_occurrences=True,
            is_tool_context=False,
        )

        assert stat.S_IMODE(os.stat(path).st_mode) == 0o644


_GITLEAKS_CONFIG = """
[extend]
useDefault = true

[[allowlists]]
description = "age public keys are public"
regexTarget = "match"
regexes = ['''age1[02-9ac-hj-np-z]{58}''']

[[rules]]
id = "prose-password"
description = "A quoted credential after a password word"
regex = '''(?i)(?:password|passwd|passphrase|пароль|psk)["']?\\s*(?:\\([^)\\n]{0,40}\\))?\\s*[:=]\\s*[`"']([^`"'\\s$<{][^`"'\\s]{3,63})[`"']'''
secretGroup = 1
keywords = ["password", "passwd", "passphrase", "пароль", "psk"]
\t[[rules.allowlists]]
\tdescription = "documented defaults, matched whole"
\tregexes = ['''^(?i:admin|changeme)$''']

[[rules]]
id = "bitlocker-recovery-key"
description = "A BitLocker recovery password"
regex = '''\\b\\d{6}(?:-\\d{6}){7}\\b'''

[[rules]]
id = "telegram-bot-token-bare"
description = "A Telegram bot token without the word telegram next to it (URLs, prose)"
regex = '''(?:^|[^0-9A-Za-z]|bot)(\\d{5,16}:AA[A-Za-z0-9_-]{33})(?:[^A-Za-z0-9_-]|$)'''
secretGroup = 1
keywords = [":aa"]

[[rules]]
id = "gotify-token"
description = "A Gotify 3.x application or client token"
regex = '''\\b(gtfy[ac]\\.[A-Za-z0-9_-]{43})(?:[^A-Za-z0-9_-]|$)'''
keywords = ["gtfy"]
"""

_FAKE_PASSWORD = "fake-not-a-secret-0000"
_FAKE_API_KEY = "Zk3pQ9vL2mX8rT5wY7nB4cJ6hD1sF0gA"
_FAKE_TEAMS_WEBHOOK = (
    "https://acme.webhook.office.com/webhookb2/1a2b3c4d-1a2b-1a2b-1a2b-1a2b3c4d5e6f@9f8e7d6c-9f8e-9f8e-9f8e-9f8e7d6c5b4a"
    "/IncomingWebhook/{token}/5a6b7c8d-5a6b-5a6b-5a6b-5a6b7c8d9e0f"
)
# built from pieces, so that the source holds no token for a commit hook to find
_FAKE_GOTIFY_TOKEN = "gtfya." + "fakeNotAToken0" * 3 + "A"
_FAKE_TELEGRAM_TOKEN = "123456789:AA" + "fakeNotAToken0" * 2 + "fakeN"
_FAKE_PRIVATE_KEY_LINES = ["-----BEGIN PRIVATE KEY-----", *["fakeNotAKey0" * 5 + "AAAA"] * 3, "-----END PRIVATE KEY-----"]

_FINDING_REPORT = (
    f'[{{"RuleID": "prose-password", "Match": "password: \\"{_FAKE_PASSWORD}\\"", "Secret": "{_FAKE_PASSWORD}", "StartLine": 2}}]'
)


@dataclass
class _FakeGitleaks:
    """
    A stand-in for ``subprocess.run`` that plays a gitleaks run without starting a process, so that it works on every platform.
    """

    returncode: int = 0
    report: str | bytes | None = "[]"
    """the report to write, also before a timeout; None removes the report file"""
    stderr: bytes = b""
    times_out: bool = False
    fails_when_input_contains: bytes | None = None
    """makes a run whose input holds these bytes exit with 2"""
    report_is_unreadable: bool = False
    """puts a directory where the report belongs, so that reading the report fails"""
    leaves_undeletable_file: bool = False
    """leaves a file in a read-only subdirectory of the report's directory, so that removing that directory fails"""
    report_dir_modes: list[int] = field(default_factory=list)
    """the permission bits of the directory holding the report, one entry per run"""

    def __call__(self, command: list[str], **kwargs) -> subprocess.CompletedProcess:
        returncode = self.returncode
        if self.fails_when_input_contains is not None and self.fails_when_input_contains in kwargs["input"]:
            returncode = 2
        report_path = command[command.index("--report-path") + 1]
        self.report_dir_modes.append(stat.S_IMODE(os.stat(os.path.dirname(report_path)).st_mode))
        if self.leaves_undeletable_file:
            locked_dir = Path(os.path.dirname(report_path)) / "locked"
            locked_dir.mkdir()
            (locked_dir / "file").write_bytes(b"")
            locked_dir.chmod(0o500)
        if self.report_is_unreadable:
            Path(report_path).mkdir()
        elif self.report is None:
            Path(report_path).unlink(missing_ok=True)
        else:
            Path(report_path).write_bytes(self.report if isinstance(self.report, bytes) else self.report.encode())
        if self.times_out:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, returncode, stdout=None, stderr=self.stderr)


class TestMemoryWritesRejectSecrets:
    @pytest.fixture(autouse=True)
    def _gitleaks_config(self, tmp_path, monkeypatch) -> None:
        config_path = tmp_path / "gitleaks.toml"
        config_path.write_text(_GITLEAKS_CONFIG, encoding="utf-8")
        monkeypatch.setattr(memory_manager, "GITLEAKS_CONFIG_PATH", str(config_path))

    @pytest.fixture
    def gitleaks(self, monkeypatch) -> None:
        command = shutil.which("gitleaks")
        if command is None:
            pytest.skip("gitleaks is not on PATH")
        monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", command)

    @staticmethod
    def _write_unscanned(manager: MemoryManager, name: str, content: str) -> None:
        path = manager.get_memory_file_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    @pytest.mark.usefixtures("gitleaks")
    def test_save_memory_with_password_raises_and_writes_nothing(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2") as exc_info:
            fs_manager.save_memory("wifi", f'# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n', is_tool_context=False)

        assert _FAKE_PASSWORD not in str(exc_info.value)
        assert not fs_manager.get_memory_file_path("wifi").exists()

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.parametrize("scope", ["", "global/"], ids=["project", "global"])
    def test_save_memory_named_like_a_secret_raises_and_writes_nothing(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch, scope: str
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)

        with pytest.raises(MemorySecretFoundError, match="bitlocker-recovery-key at line 1"):
            fs_manager.save_memory(scope + "-".join(["123456"] * 8), "clean notes\n", is_tool_context=False)

        assert fs_manager.list_memories().get_full_list() == []

    @staticmethod
    def _files_under(directory: Path) -> set[Path]:
        return {path.relative_to(directory) for path in directory.rglob("*")}

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.parametrize("scope", ["", "global/"], ids=["project", "global"])
    def test_save_memory_whose_folder_is_named_like_a_secret_creates_no_folder(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch, scope: str
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        files_before = self._files_under(tmp_path)

        with pytest.raises(MemorySecretFoundError, match="bitlocker-recovery-key at line 1"):
            fs_manager.save_memory(scope + "-".join(["123456"] * 8) + "/notes", "clean notes\n", is_tool_context=False)

        assert self._files_under(tmp_path) == files_before

    @pytest.mark.parametrize("scope", ["", "global/"], ids=["project", "global"])
    def test_save_memory_under_a_new_folder_creates_no_folder_when_the_scanner_fails(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch, scope: str
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=2))
        files_before = self._files_under(tmp_path)

        with pytest.raises(MemorySecretScanError):
            fs_manager.save_memory(scope + "topic/notes", "clean notes\n", is_tool_context=False)

        assert self._files_under(tmp_path) == files_before

    @pytest.mark.parametrize("scope", ["", "global/"], ids=["project", "global"])
    def test_save_memory_under_a_new_folder_creates_the_folder(self, fs_manager: MemoryManager, tmp_path, monkeypatch, scope: str) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        self._use_fake_scanner(monkeypatch, _FakeGitleaks())

        fs_manager.save_memory(scope + "topic/sub/notes", "clean notes\n", is_tool_context=False)

        assert fs_manager.load_memory(scope + "topic/sub/notes") == "clean notes\n"

    @pytest.mark.usefixtures("gitleaks")
    def test_edit_memory_adding_password_raises_and_leaves_file_unchanged(self, fs_manager: MemoryManager) -> None:
        original = "# Wifi\nthe router password lives in sops under wifi/router\n"
        _write(fs_manager, "wifi", original)

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.edit_memory(
                "wifi",
                needle="lives in sops under wifi/router",
                repl=f': "{_FAKE_PASSWORD}"',
                mode="literal",
                allow_multiple_occurrences=False,
                is_tool_context=False,
            )

        assert fs_manager.load_memory("wifi") == original

    @pytest.mark.usefixtures("gitleaks")
    def test_finding_reports_its_line_in_the_memory_not_in_the_scanned_lines(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "wifi", "# Wifi\nkept line\n")

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 4"):
            fs_manager.save_memory(
                "wifi",
                f'# Wifi\nadded clean line\nkept line\nthe router password: "{_FAKE_PASSWORD}"\nanother added line\n',
                is_tool_context=False,
            )

    @pytest.mark.usefixtures("gitleaks")
    def test_password_after_a_binary_file_signature_is_found(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", f'%PDF-1.4\nthe router password: "{_FAKE_PASSWORD}"\n', is_tool_context=False)

        assert not fs_manager.get_memory_file_path("wifi").exists()

    @pytest.mark.usefixtures("gitleaks")
    def test_password_after_a_tar_signature_at_any_offset_is_not_written(self, fs_manager: MemoryManager) -> None:
        # gitleaks skips input with `ustar` at byte 257, and where the memory starts in the scanner's input is not
        # fixed; the paddings are tried from the longest, and the first one that gitleaks skips ends the test
        for padding in range(257, -1, -1):
            with pytest.raises((MemorySecretFoundError, MemorySecretScanError)) as exc_info:
                fs_manager.save_memory("wifi", "x" * padding + f'ustar\nthe router password: "{_FAKE_PASSWORD}"\n', is_tool_context=False)

            assert not fs_manager.get_memory_file_path("wifi").exists()
            if exc_info.type is MemorySecretScanError:
                assert "binary" in str(exc_info.value)
                break

    @pytest.mark.usefixtures("gitleaks")
    def test_password_after_a_nul_byte_is_found(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", f'\x00# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n', is_tool_context=False)

    @pytest.mark.usefixtures("gitleaks")
    def test_password_holding_a_nul_byte_is_found(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", '# Wifi\nthe router password: "fake-not\x00-a-secret"\n', is_tool_context=False)

    @pytest.mark.usefixtures("gitleaks")
    def test_password_marked_gitleaks_allow_is_found(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", f'# Wifi\nthe router password: "{_FAKE_PASSWORD}" # gitleaks:allow\n', is_tool_context=False)

        assert not fs_manager.get_memory_file_path("wifi").exists()

    @pytest.mark.usefixtures("gitleaks")
    def test_gitleaksignore_in_the_working_directory_does_not_hide_a_password(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch
    ) -> None:
        # a stdin finding's fingerprint is `:<rule>:<line in the scanner's input>`, so every line near the top is listed
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / ".gitleaksignore").write_text("".join(f":prose-password:{line}\n" for line in range(1, 21)), encoding="utf-8")
        monkeypatch.chdir(work_dir)

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", f'# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n', is_tool_context=False)

        assert not fs_manager.get_memory_file_path("wifi").exists()

    @pytest.mark.usefixtures("gitleaks")
    def test_unicode_line_separator_does_not_shift_the_reported_line(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(MemorySecretFoundError, match="prose-password at line 3"):
            fs_manager.save_memory(
                "wifi", f'# Wifi\nsee below\u2028and here\nthe router password: "{_FAKE_PASSWORD}"\n', is_tool_context=False
            )

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.parametrize("separator", [":", "=", ","])
    def test_first_line_is_not_joined_into_a_finding_at_line_0(self, fs_manager: MemoryManager, separator: str) -> None:
        # with a rule keyword before it, such a line is a generic-api-key finding, as the second line shows
        with pytest.raises(MemorySecretFoundError, match="generic-api-key at line 2"):
            fs_manager.save_memory("notes", f"# Notes\napi {separator} {_FAKE_API_KEY}\n", is_tool_context=False)

        fs_manager.save_memory("notes", f"{separator} {_FAKE_API_KEY}\nmore notes\n", is_tool_context=False)

        assert fs_manager.load_memory("notes") == f"{separator} {_FAKE_API_KEY}\nmore notes\n"

    @pytest.mark.usefixtures("gitleaks")
    def test_edit_memory_keeping_existing_password_and_adding_clean_line_succeeds(self, fs_manager: MemoryManager) -> None:
        self._write_unscanned(fs_manager, "wifi", f'# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n')

        fs_manager.edit_memory(
            "wifi",
            needle="# Wifi\n",
            repl="# Wifi\nThe router is in the hallway.\n",
            mode="literal",
            allow_multiple_occurrences=False,
            is_tool_context=False,
        )

        assert "The router is in the hallway." in fs_manager.load_memory("wifi")

    @pytest.mark.usefixtures("gitleaks")
    def test_save_memory_keeping_existing_password_and_adding_clean_line_succeeds(self, fs_manager: MemoryManager) -> None:
        self._write_unscanned(fs_manager, "wifi", f'# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n')
        content = f'# Wifi\nThe router is in the hallway.\nthe router password: "{_FAKE_PASSWORD}"\n'

        fs_manager.save_memory("wifi", content, is_tool_context=False)

        assert fs_manager.load_memory("wifi") == content

    @pytest.mark.usefixtures("gitleaks")
    def test_clean_crlf_save_over_a_crlf_memory_holding_a_password_succeeds(self, fs_manager: MemoryManager) -> None:
        path = fs_manager.get_memory_file_path("wifi")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f'# Wifi\r\nthe router password:\r\n"{_FAKE_PASSWORD}"\r\n'.encode())

        fs_manager.save_memory(
            "wifi", f'# Wifi\r\nThe router is in the hallway.\r\nthe router password:\r\n"{_FAKE_PASSWORD}"\r\n', is_tool_context=False
        )

        assert "The router is in the hallway." in fs_manager.load_memory("wifi")

    @pytest.mark.usefixtures("gitleaks")
    def test_clean_save_of_the_read_content_over_a_crlf_memory_holding_a_password_succeeds(self, fs_manager: MemoryManager) -> None:
        path = fs_manager.get_memory_file_path("wifi")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f'# Wifi\r\nthe router password:\r\n"{_FAKE_PASSWORD}"\r\n'.encode())

        fs_manager.save_memory("wifi", fs_manager.load_memory("wifi") + "The router is in the hallway.\n", is_tool_context=False)

        assert "The router is in the hallway." in fs_manager.load_memory("wifi")

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.parametrize(
        ("old_line", "new_line"),
        [
            (f"api_key = {_FAKE_API_KEY}", f"api_key = {_FAKE_API_KEY} (old)"),
            (f"my_api_key = {_FAKE_API_KEY}", f"old_api_key = {_FAKE_API_KEY}"),
            (f'the router password: "{_FAKE_PASSWORD}"', f'the old router passphrase: "{_FAKE_PASSWORD}"'),
        ],
        ids=["trailing-comment", "renamed-api-key", "renamed-password-word"],
    )
    def test_editing_the_text_around_an_existing_secret_raises(self, fs_manager: MemoryManager, old_line: str, new_line: str) -> None:
        self._write_unscanned(fs_manager, "notes", f"# Notes\n{old_line}\n")

        with pytest.raises(MemorySecretFoundError, match="at line 2"):
            fs_manager.save_memory("notes", f"# Notes\n{new_line}\n", is_tool_context=False)

        assert fs_manager.load_memory("notes") == f"# Notes\n{old_line}\n"

    @pytest.mark.usefixtures("gitleaks")
    def test_rotating_a_webhook_token_of_the_same_team_raises(self, fs_manager: MemoryManager) -> None:
        original = f"# Teams\nthe alerts hook is {_FAKE_TEAMS_WEBHOOK.format(token='0' * 32)}\n"
        self._write_unscanned(fs_manager, "teams", original)

        with pytest.raises(MemorySecretFoundError, match="microsoft-teams-webhook at line 2"):
            fs_manager.save_memory(
                "teams", f"# Teams\nthe alerts hook is {_FAKE_TEAMS_WEBHOOK.format(token='1' * 32)}\n", is_tool_context=False
            )

        assert fs_manager.load_memory("teams") == original

    @pytest.mark.usefixtures("gitleaks")
    def test_clean_save_of_the_read_content_over_a_crlf_memory_holding_a_private_key_succeeds(self, fs_manager: MemoryManager) -> None:
        path = fs_manager.get_memory_file_path("deploy")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("# Deploy\r\n" + "\r\n".join(_FAKE_PRIVATE_KEY_LINES) + "\r\n").encode())

        fs_manager.save_memory("deploy", fs_manager.load_memory("deploy") + "The key is for the CI runner.\n", is_tool_context=False)

        assert "The key is for the CI runner." in fs_manager.load_memory("deploy")

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.parametrize(
        ("rule_id", "line"),
        [
            ("generic-api-key", f"api_key = {_FAKE_API_KEY}"),
            ("gotify-token", f"the alerts app uses {_FAKE_GOTIFY_TOKEN}"),
            ("telegram-bot-token-bare", f"the alerts bot uses {_FAKE_TELEGRAM_TOKEN}"),
        ],
        ids=["generic-api-key", "gotify-token", "telegram-bot-token-bare"],
    )
    def test_clean_save_of_the_read_content_over_a_crlf_memory_whose_match_ends_the_line_succeeds(
        self, fs_manager: MemoryManager, rule_id: str, line: str
    ) -> None:
        # these rules' matches take the character after the secret, which in a CRLF memory is the carriage return
        with pytest.raises(MemorySecretFoundError, match=f"{rule_id} at line 2"):
            fs_manager.save_memory("probe", f"# Notes\n{line}\n", is_tool_context=False)
        path = fs_manager.get_memory_file_path("notes")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"# Notes\r\n{line}\r\n".encode())

        fs_manager.save_memory("notes", fs_manager.load_memory("notes") + "The token is for the alerts.\n", is_tool_context=False)

        assert "The token is for the alerts." in fs_manager.load_memory("notes")

    @pytest.mark.usefixtures("gitleaks")
    def test_rotating_an_existing_password_raises(self, fs_manager: MemoryManager) -> None:
        original = f'# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n'
        self._write_unscanned(fs_manager, "wifi", original)

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", '# Wifi\nthe router password: "fake-not-a-secret-1111"\n', is_tool_context=False)

        assert fs_manager.load_memory("wifi") == original

    @pytest.mark.usefixtures("gitleaks")
    def test_replacing_the_value_under_a_kept_password_key_raises(self, fs_manager: MemoryManager) -> None:
        original = '# Wifi\nthe router password:\n"$ROUTER_PASSWORD"\n'
        _write(fs_manager, "wifi", original)

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.save_memory("wifi", f'# Wifi\nthe router password:\n"{_FAKE_PASSWORD}"\n', is_tool_context=False)

        assert fs_manager.load_memory("wifi") == original

    @pytest.mark.usefixtures("gitleaks")
    def test_regex_edit_joining_lines_into_a_password_raises(self, fs_manager: MemoryManager) -> None:
        original = f'# Wifi\nthe router password:\nsee the note below\n"{_FAKE_PASSWORD}"\n'
        _write(fs_manager, "wifi", original)

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 2"):
            fs_manager.edit_memory(
                "wifi",
                needle='(password:\\n)see the note below\\n(")',
                repl="$!1$!2",
                mode="regex",
                allow_multiple_occurrences=False,
                is_tool_context=False,
            )

        assert fs_manager.load_memory("wifi") == original

    @pytest.mark.usefixtures("gitleaks")
    def test_duplicating_an_existing_password_raises(self, fs_manager: MemoryManager) -> None:
        line = f'the router password: "{_FAKE_PASSWORD}"\n'
        self._write_unscanned(fs_manager, "wifi", "# Wifi\n" + line)

        with pytest.raises(MemorySecretFoundError, match="prose-password"):
            fs_manager.save_memory("wifi", "# Wifi\n" + line + line, is_tool_context=False)

        assert fs_manager.load_memory("wifi") == "# Wifi\n" + line

    @pytest.mark.usefixtures("gitleaks")
    def test_clean_save_over_a_memory_that_is_not_utf8_succeeds(self, fs_manager: MemoryManager) -> None:
        path = fs_manager.get_memory_file_path("wifi")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"# Wifi\n\xff\n")

        fs_manager.save_memory("wifi", "# Wifi\nthe router is in the hallway\n", is_tool_context=False)

        assert fs_manager.load_memory("wifi") == "# Wifi\nthe router is in the hallway\n"

    @pytest.mark.usefixtures("gitleaks")
    def test_rename_completes_when_a_referrer_holds_an_existing_password(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes\n")
        self._write_unscanned(fs_manager, "wifi", f'the router password: "{_FAKE_PASSWORD}", see `mem:auth/login`\n')

        _, n_updated = fs_manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert n_updated == 1
        assert fs_manager.load_memory("auth/signin") == "# login notes\n"
        assert fs_manager.load_memory("wifi") == f'the router password: "{_FAKE_PASSWORD}", see `mem:auth/signin`\n'

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.parametrize(
        "new_name",
        ["-".join(["123456"] * 8), f'notes\nthe router password: "{_FAKE_PASSWORD}"'],
        ids=["bitlocker-key", "quoted-password"],
    )
    @pytest.mark.parametrize("other_content", ["see `mem:auth/login`\n", "no references\n"], ids=["referrer", "no-referrer"])
    def test_rename_to_a_name_holding_a_secret_raises_and_changes_nothing(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch, new_name: str, other_content: str
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes\n")
        _write(fs_manager, "wifi", other_content)

        with pytest.raises(MemorySecretFoundError):
            fs_manager.rename_memory_and_propagate_references("auth/login", new_name, is_tool_context=False)

        assert fs_manager.load_memory("auth/login") == "# login notes\n"
        assert fs_manager.load_memory("wifi") == other_content
        assert fs_manager.list_memories().get_full_list() == ["auth/login", "wifi"]

    @pytest.mark.usefixtures("gitleaks")
    @pytest.mark.skipif(sys.platform == "win32", reason="a memory name holding a colon is no valid file name")
    def test_rename_that_turns_a_referrer_into_a_password_raises_and_changes_nothing(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "oldname", "# notes\n")
        _write(fs_manager, "wifi", f'see mem:oldname "{_FAKE_PASSWORD}"\n')

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 1"):
            fs_manager.rename_memory_and_propagate_references("oldname", "password:", is_tool_context=False)

        assert fs_manager.load_memory("oldname") == "# notes\n"
        assert fs_manager.load_memory("wifi") == f'see mem:oldname "{_FAKE_PASSWORD}"\n'
        assert fs_manager.list_memories().get_full_list() == ["oldname", "wifi"]

    def test_rename_whose_referrer_scan_fails_raises_and_changes_nothing(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", None)
        _write(fs_manager, "auth/login", "# login notes\n")
        _write(fs_manager, "wifi", "see `mem:auth/login`\n")
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(fails_when_input_contains=b"mem:auth/signin"))

        with pytest.raises(MemorySecretScanError, match="exit code 2"):
            fs_manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert fs_manager.load_memory("auth/login") == "# login notes\n"
        assert fs_manager.load_memory("wifi") == "see `mem:auth/login`\n"
        assert fs_manager.list_memories().get_full_list() == ["auth/login", "wifi"]

    @pytest.mark.usefixtures("gitleaks")
    def test_rename_rewrites_a_reference_in_the_renamed_memory_itself(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes, see `mem:auth/login`\n")

        _, n_updated = fs_manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert n_updated == 1
        assert fs_manager.load_memory("auth/signin") == "# login notes, see `mem:auth/signin`\n"
        assert fs_manager.list_memories().get_full_list() == ["auth/signin"]

    @pytest.mark.skipif(sys.platform == "win32", reason="needs hard links")
    def test_rename_rewrites_a_hard_linked_twin_of_the_renamed_memory_under_its_own_name(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes, see `mem:auth/login`\n")
        os.link(fs_manager.get_memory_file_path("auth/login"), fs_manager.get_memory_file_path("twin"))

        _, n_updated = fs_manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert n_updated == 2
        assert fs_manager.load_memory("auth/signin") == "# login notes, see `mem:auth/signin`\n"
        assert fs_manager.load_memory("twin") == "# login notes, see `mem:auth/signin`\n"
        assert fs_manager.list_memories().get_full_list() == ["auth/signin", "twin"]

    def test_rename_rewrites_the_renamed_memory_listed_through_a_directory_symlink_under_its_new_name(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes, see `mem:auth/login`\n")
        auth_dir = fs_manager.get_memory_file_path("auth/login").parent
        try:
            (auth_dir.parent / "alias").symlink_to(auth_dir, target_is_directory=True)
        except (OSError, NotImplementedError) as e:
            pytest.skip(f"cannot create directory symlinks on this platform/permissions: {e}")

        fs_manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert fs_manager.load_memory("auth/signin") == "# login notes, see `mem:auth/signin`\n"
        assert fs_manager.list_memories().get_full_list() == ["alias/signin", "auth/signin"]

    @pytest.mark.parametrize("old_name", ["auth/./login", "Auth/Login"], ids=["dot-segment", "case-variant"])
    def test_rename_by_another_spelling_of_the_name_rewrites_the_renamed_memory_itself(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch, old_name: str
    ) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", f"# login notes, see `mem:{old_name}`\n")
        if not fs_manager.get_memory_file_path(old_name).exists():
            pytest.skip("the file system tells names apart by case")

        _, n_updated = fs_manager.rename_memory_and_propagate_references(old_name, "auth/signin", is_tool_context=False)

        assert n_updated == 1
        assert fs_manager.load_memory("auth/signin") == "# login notes, see `mem:auth/signin`\n"
        assert fs_manager.list_memories().get_full_list() == ["auth/signin"]

    def test_rename_with_a_failing_scanner_raises_and_changes_nothing(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes\n")
        _write(fs_manager, "wifi", "see `mem:auth/login`\n")
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=2))

        with pytest.raises(MemorySecretScanError):
            fs_manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert fs_manager.load_memory("auth/login") == "# login notes\n"
        assert fs_manager.load_memory("wifi") == "see `mem:auth/login`\n"
        assert fs_manager.list_memories().get_full_list() == ["auth/login", "wifi"]

    @pytest.mark.usefixtures("gitleaks")
    def test_auto_prefix_completes_when_a_memory_holds_an_existing_password(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        _write(fs_manager, "auth/login", "# login notes\n")
        self._write_unscanned(fs_manager, "wifi", f'the router password: "{_FAKE_PASSWORD}", see auth/login\n')

        report = fs_manager.auto_prefix_bare_references()

        assert report.total_replacements == 1
        assert fs_manager.load_memory("wifi") == f'the router password: "{_FAKE_PASSWORD}", see mem:auth/login\n'

    def test_missing_scanner_raises_scan_error(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", str(tmp_path / "no-such-gitleaks"))

        with pytest.raises(MemorySecretScanError):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    @staticmethod
    def _use_fake_scanner(monkeypatch, fake: _FakeGitleaks) -> None:
        monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", "gitleaks")
        monkeypatch.setattr(memory_manager.subprocess, "run", fake)

    def test_failing_scanner_raises_scan_error_without_its_output(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=2, stderr=f'password = "{_FAKE_PASSWORD}"\n'.encode()))

        with pytest.raises(MemorySecretScanError, match="exit code 2") as exc_info:
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert _FAKE_PASSWORD not in str(exc_info.value)
        assert not fs_manager.get_memory_file_path("notes").exists()

    def test_scanner_that_leaves_no_report_raises_scan_error(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(report=None))

        with pytest.raises(MemorySecretScanError):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    def test_report_that_cannot_be_read_raises_scan_error(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(report_is_unreadable=True))

        with pytest.raises(MemorySecretScanError, match="exit code 0") as exc_info:
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert exc_info.value.__context__ is None
        assert exc_info.value.__cause__ is None
        assert not fs_manager.get_memory_file_path("notes").exists()

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a directory that its owner cannot write")
    @pytest.mark.parametrize(
        "fake",
        [_FakeGitleaks(leaves_undeletable_file=True), _FakeGitleaks(returncode=1, report=_FINDING_REPORT, leaves_undeletable_file=True)],
        ids=["clean", "finding"],
    )
    def test_report_directory_that_cannot_be_removed_raises_scan_error(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch, fake: _FakeGitleaks
    ) -> None:
        shared_tmp = tmp_path / "shared-tmp"
        shared_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
        self._use_fake_scanner(monkeypatch, fake)

        try:
            with pytest.raises(MemorySecretScanError, match="could not be removed") as exc_info:
                fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)
        finally:
            for locked_dir in shared_tmp.glob("*/locked"):
                locked_dir.chmod(0o700)

        assert exc_info.value.__context__ is None
        assert not fs_manager.get_memory_file_path("notes").exists()

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a directory that its owner cannot write")
    def test_timeout_with_a_report_directory_that_cannot_be_removed_names_the_directory(
        self, fs_manager: MemoryManager, tmp_path, monkeypatch
    ) -> None:
        shared_tmp = tmp_path / "shared-tmp"
        shared_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(times_out=True, leaves_undeletable_file=True))

        try:
            with pytest.raises(MemorySecretScanError, match="timed out") as exc_info:
                fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)
        finally:
            for locked_dir in shared_tmp.glob("*/locked"):
                locked_dir.chmod(0o700)

        [scan_dir] = shared_tmp.iterdir()
        assert f"{scan_dir} was left behind" in str(exc_info.value)
        assert exc_info.value.__context__ is None
        assert not fs_manager.get_memory_file_path("notes").exists()

    def test_scanner_that_skips_the_memory_as_binary_raises_scan_error(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(stderr=b"DBG skipping binary file mime_type=application/x-tar\n"))

        with pytest.raises(MemorySecretScanError, match="binary.*exit code 0"):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    @pytest.mark.parametrize(
        "report",
        [
            f'[{{"RuleID": "prose-password", "Secret": "{_FAKE_PASSWORD}',
            f'{{"Secret": "{_FAKE_PASSWORD}"}}',
            f'["password: \\"{_FAKE_PASSWORD}\\""]',
            f'[{{"RuleID": "prose-password", "Secret": "{_FAKE_PASSWORD}é'.encode()[:-1],
            f'[{{"RuleID": "prose-password", "Match": ["{_FAKE_PASSWORD}"], "Secret": "{_FAKE_PASSWORD}", "StartLine": 2}}]',
            f'[{{"RuleID": 5, "Match": "{_FAKE_PASSWORD}", "Secret": "{_FAKE_PASSWORD}", "StartLine": 2}}]',
            f'[{{"RuleID": "prose-password", "Match": "{_FAKE_PASSWORD}", "Secret": "{_FAKE_PASSWORD}", "StartLine": "2"}}]',
            f'[{{"RuleID": "prose-password", "Match": "{_FAKE_PASSWORD}", "Secret": "{_FAKE_PASSWORD}", "StartLine": true}}]',
            f'[{{"RuleID": "prose-password", "Match": "{_FAKE_PASSWORD}", "Secret": "{_FAKE_PASSWORD}"}}]',
            f'[{{"RuleID": "prose-password", "Secret": "{_FAKE_PASSWORD}", "StartLine": 2}}]',
            f'[{{"RuleID": "prose-password", "Match": "{_FAKE_PASSWORD}", "StartLine": 2}}]',
            f'[{{"RuleID": "prose-password", "Match": "{_FAKE_PASSWORD}", "Secret": 5, "StartLine": 2}}]',
        ],
        ids=[
            "truncated",
            "not-a-list",
            "not-findings",
            "not-utf8",
            "match-not-a-string",
            "rule-not-a-string",
            "line-a-string",
            "line-a-bool",
            "line-missing",
            "match-missing",
            "secret-missing",
            "secret-not-a-string",
        ],
    )
    def test_malformed_report_raises_scan_error_without_its_contents(
        self, fs_manager: MemoryManager, monkeypatch, report: str | bytes
    ) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=1, report=report))

        with pytest.raises(MemorySecretScanError, match="exit code 1") as exc_info:
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert _FAKE_PASSWORD not in str(exc_info.value)
        assert exc_info.value.__context__ is None
        assert exc_info.value.__cause__ is None
        assert not fs_manager.get_memory_file_path("notes").exists()

    @pytest.mark.parametrize("report", ["", "[", "{}", _FINDING_REPORT], ids=["empty", "truncated", "not-a-list", "findings"])
    def test_clean_exit_without_an_empty_findings_list_raises_scan_error(self, fs_manager: MemoryManager, monkeypatch, report: str) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=0, report=report))

        with pytest.raises(MemorySecretScanError, match="exit code 0"):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    def test_findings_exit_with_an_empty_findings_list_raises_scan_error(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=1, report="[]"))

        with pytest.raises(MemorySecretScanError, match="exit code 1"):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    def test_finding_raises_without_a_chained_exception(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(returncode=1, report=_FINDING_REPORT))

        with pytest.raises(MemorySecretFoundError, match="prose-password at line 1") as exc_info:
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert exc_info.value.__context__ is None
        assert exc_info.value.__cause__ is None

    def test_scanner_timeout_raises_scan_error(self, fs_manager: MemoryManager, monkeypatch) -> None:
        self._use_fake_scanner(monkeypatch, _FakeGitleaks(times_out=True))

        with pytest.raises(MemorySecretScanError, match="timed out"):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX permission bits")
    @pytest.mark.parametrize(
        "fake",
        [
            _FakeGitleaks(),
            _FakeGitleaks(returncode=1, report=_FINDING_REPORT),
            _FakeGitleaks(returncode=2),
            _FakeGitleaks(times_out=True),
        ],
        ids=["clean", "finding", "scanner-failure", "timeout"],
    )
    def test_report_is_private_and_removed(self, fs_manager: MemoryManager, tmp_path, monkeypatch, fake: _FakeGitleaks) -> None:
        shared_tmp = tmp_path / "shared-tmp"
        shared_tmp.mkdir()
        shared_tmp.chmod(0o1777)
        monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
        self._use_fake_scanner(monkeypatch, fake)

        with contextlib.suppress(MemorySecretFoundError, MemorySecretScanError):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert fake.report_dir_modes
        assert set(fake.report_dir_modes) == {0o700}
        assert list(shared_tmp.iterdir()) == []

    @pytest.mark.usefixtures("gitleaks")
    def test_missing_config_file_raises_scan_error(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(memory_manager, "GITLEAKS_CONFIG_PATH", str(tmp_path / "no-such-config.toml"))

        with pytest.raises(MemorySecretScanError):
            fs_manager.save_memory("notes", "clean notes\n", is_tool_context=False)

        assert not fs_manager.get_memory_file_path("notes").exists()

    @pytest.mark.usefixtures("gitleaks")
    def test_clean_save_succeeds(self, fs_manager: MemoryManager) -> None:
        fs_manager.save_memory("wifi", "# Wifi\nthe router password lives in sops under wifi/router\n", is_tool_context=False)

        assert fs_manager.load_memory("wifi") == "# Wifi\nthe router password lives in sops under wifi/router\n"

    def test_password_is_saved_when_scanning_is_off(self, fs_manager: MemoryManager, monkeypatch) -> None:
        monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", None)
        content = f'# Wifi\nthe router password: "{_FAKE_PASSWORD}"\n'

        fs_manager.save_memory("wifi", content, is_tool_context=False)

        assert fs_manager.load_memory("wifi") == content

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a file that its owner cannot read")
    def test_save_over_a_write_only_memory_succeeds_when_scanning_is_off(self, fs_manager: MemoryManager, monkeypatch) -> None:
        monkeypatch.setattr(memory_manager, "GITLEAKS_COMMAND", None)
        self._write_unscanned(fs_manager, "notes", "old notes\n")
        path = fs_manager.get_memory_file_path("notes")
        path.chmod(0o200)

        fs_manager.save_memory("notes", "new notes\n", is_tool_context=False)

        path.chmod(0o600)
        assert fs_manager.load_memory("notes") == "new notes\n"


class TestListMemoriesFollowsSymlinks:
    """Regression: memories reachable only through a directory symlink (e.g. a monorepo whose
    ``.serena/memories`` symlinks each submodule's memory folder, making them addressable as
    ``<submodule>/<name>``) must be listed and readable. ``Path.rglob`` does not descend into
    symlinked directories before Python 3.13, which silently hid them from ``list_memories``.
    """

    def test_lists_and_reads_memories_behind_directory_symlink(self, tmp_path) -> None:
        project_dir = tmp_path / "project" / ".serena"
        manager = MemoryManager(serena_data_folder=project_dir)
        _write(manager, "own_memory", "# local")

        # a sibling submodule with its own (possibly nested) memories
        submodule_memories = tmp_path / "submodule" / ".serena" / "memories"
        (submodule_memories / "nested").mkdir(parents=True)
        (submodule_memories / "sub_a.md").write_text("# a", encoding="utf-8")
        (submodule_memories / "nested" / "sub_b.md").write_text("# b", encoding="utf-8")

        # symlink the submodule's memory dir into the project's memories folder
        link = project_dir / "memories" / "submodule"
        try:
            link.symlink_to(submodule_memories, target_is_directory=True)
        except (OSError, NotImplementedError) as e:
            pytest.skip(f"cannot create directory symlinks on this platform/permissions: {e}")

        listed = manager.list_memories().get_full_list()
        assert "own_memory" in listed
        assert "submodule/sub_a" in listed
        assert "submodule/nested/sub_b" in listed
        # the listed names must round-trip through the read path (which resolves the symlink)
        assert manager.load_memory("submodule/sub_a") == "# a"
        assert manager.load_memory("submodule/nested/sub_b") == "# b"


class TestGetMemoryFilePathContainment:
    """Regression: :meth:`MemoryManager.get_memory_file_path` must never return a path outside the
    memories sandbox. An *absolute* memory name (e.g. ``/etc/cron.d/backdoor``) previously caused
    ``pathlib`` to discard the base directory and reset to the absolute path, escaping
    ``.serena/memories``. Since save/load/delete/move all route through this method, that let an
    agent read, write, or delete arbitrary ``*.md`` files outside the sandbox. The guard must also
    hold for the ``global/...`` branch, and the existing ``..`` rejection must keep working.
    """

    def test_absolute_project_memory_name_escapes_sandbox_is_rejected(self, fs_manager: MemoryManager, tmp_path) -> None:
        # An absolute name pointing outside the memories dir. On the buggy code this silently
        # returned a path under ``escape_target`` (outside ``memories``); the fix rejects it.
        escape = str(tmp_path / "escape_target" / "backdoor")
        with pytest.raises(ValueError):
            fs_manager.get_memory_file_path(escape)

    def test_absolute_project_memory_name_system_path_is_rejected(self, fs_manager: MemoryManager) -> None:
        with pytest.raises(ValueError):
            fs_manager.get_memory_file_path("/etc/cron.d/backdoor")

    def test_absolute_global_memory_name_is_rejected(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        # "global//etc/..." routes through the global branch; the empty segment / absolute sub-name
        # must be rejected there too. Redirect the global dir so the test never touches the real one.
        monkeypatch.setattr(fs_manager, "_global_memory_dir", tmp_path / "global")
        with pytest.raises(ValueError):
            fs_manager.get_memory_file_path("global//etc/cron.d/backdoor")

    def test_dotdot_segment_still_rejected(self, fs_manager: MemoryManager) -> None:
        # the pre-existing guard must keep working
        with pytest.raises(ValueError):
            fs_manager.get_memory_file_path("../../etc/passwd")

    @pytest.mark.parametrize("name", ["notes", "topic/notes", "a/b/c/deep", "mem:topic/foo.md"])
    def test_accepted_project_names_resolve_inside_memories_dir(self, fs_manager: MemoryManager, name: str) -> None:
        assert fs_manager._project_memory_dir is not None
        path = fs_manager.get_memory_file_path(name)
        assert path.resolve().is_relative_to(fs_manager._project_memory_dir.resolve())

    def test_accepted_global_name_resolves_inside_global_dir(self, fs_manager: MemoryManager, tmp_path, monkeypatch) -> None:
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(fs_manager, "_global_memory_dir", global_dir)
        path = fs_manager.get_memory_file_path("global/topic/notes")
        assert path.resolve().is_relative_to(global_dir.resolve())


class TestValidateReferentialIntegrity:
    def test_clean_report_when_all_references_resolve(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth", "# auth notes")
        _write(fs_manager, "login_flow", "see `mem:auth` for details")
        report = fs_manager.validate_referential_integrity()
        assert report.is_clean()
        assert "No referential integrity issues" in report.format()

    def test_stale_reference_with_topic_move_candidate(self, fs_manager: MemoryManager) -> None:
        # original memory `login` was moved to `auth/login`; a reference still points to bare `login`
        _write(fs_manager, "auth/login", "# moved here")
        _write(fs_manager, "docs", "old reference: `mem:login`")
        report = fs_manager.validate_referential_integrity()
        assert len(report.stale_references) == 1
        stale = report.stale_references[0]
        assert stale.source_memory == "docs"
        assert stale.referenced_name == "login"
        assert "auth/login" in stale.candidates

    def test_stale_reference_with_no_candidate(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "completely_unrelated", "# content")
        _write(fs_manager, "docs", "broken: `mem:xyz_unknown_thing`")
        report = fs_manager.validate_referential_integrity()
        assert len(report.stale_references) == 1
        assert report.stale_references[0].candidates == []

    def test_high_confidence_unmarked_warning_for_topic_path(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "the auth/login process is documented elsewhere")
        report = fs_manager.validate_referential_integrity()
        assert len(report.high_confidence_unmarked_memories) == 1
        warning = report.high_confidence_unmarked_memories[0]
        assert warning.suspected_name == "auth/login"
        assert warning.is_high_confidence is True
        assert warning.occurrences == 1
        assert report.low_confidence_unmarked_memories == []

    def test_low_confidence_unmarked_warning_for_short_flat_name(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth", "# notes")
        _write(fs_manager, "docs", "you must use auth here")
        report = fs_manager.validate_referential_integrity()
        assert report.high_confidence_unmarked_memories == []
        assert len(report.low_confidence_unmarked_memories) == 1
        assert report.low_confidence_unmarked_memories[0].suspected_name == "auth"
        assert report.low_confidence_unmarked_memories[0].is_high_confidence is False

    def test_long_flat_name_is_high_confidence(self, fs_manager: MemoryManager) -> None:
        # a flat name >= _HIGH_CONFIDENCE_NAME_LENGTH chars is unlikely to be coincidental prose
        long_name = "authentication_flow"
        assert len(long_name) >= HIGH_CONFIDENCE_NAME_LENGTH
        _write(fs_manager, long_name, "# notes")
        _write(fs_manager, "docs", f"the {long_name} is documented here")
        report = fs_manager.validate_referential_integrity()
        assert len(report.high_confidence_unmarked_memories) == 1

    def test_fuzzy_near_miss_rejects_substring_only_matches(self, fs_manager: MemoryManager) -> None:
        """
        Regression: fuzzy bare-text matching must require meaningful token overlap, not just
        substring containment. Without the token-Jaccard floor, generic words like
        ``Repository`` would be flagged as near-misses for ``serena_repository_structure``
        purely because they appear as substrings — a noise flood. The cases below are taken
        from a real run on the Serena codebase that produced six false positives.
        """
        _write(fs_manager, "serena_repository_structure", "# repo structure notes")
        _write(fs_manager, "suggested_commands", "# command notes")
        _write(
            fs_manager,
            "docs",
            # generic words ("Repository", "repository") and unrelated code identifiers
            # ("_create_launch_command", "create_launch_command", "repository_root_path")
            # that happen to be substrings of, or share one token with, an existing memory name
            """\
            See _create_launch_command and also create_launch_command.
            The Repository pattern is documented elsewhere.
            Also repository_root_path is set via env var.
            The repository contains many tools.
            """,
        )
        report = fs_manager.validate_referential_integrity()
        assert report.is_clean(), (
            f"Expected no findings; got high={report.high_confidence_unmarked_memories}, "
            f"low={report.low_confidence_unmarked_memories}, stale={report.stale_references}"
        )

    def test_long_flat_name_near_miss_is_high_confidence(self, fs_manager: MemoryManager) -> None:
        """
        Regression: bare text that is a *near-match* of an existing long memory name
        (e.g. the same name with a missing suffix) should be flagged as a high-confidence
        unmarked-reference warning. Long, distinctive multi-word tokens that appear bare in
        prose and similarity-match an existing memory are almost certainly intended references.

        Real-world case: ``serena_repository_structure.md`` mentions
        ``adding_new_language_support`` in prose; the actual memory is
        ``adding_new_language_support_guide``. Exact-substring matching alone misses this.
        """
        existing = "adding_new_language_support_guide"
        bare = "adding_new_language_support"  # prefix of `existing`; clearly the same concept
        assert len(bare) >= HIGH_CONFIDENCE_NAME_LENGTH
        _write(fs_manager, existing, "# guide content")
        _write(fs_manager, "docs", f"See {bare} for details")

        report = fs_manager.validate_referential_integrity()
        assert len(report.high_confidence_unmarked_memories) == 1, (
            f"expected one high-confidence warning for the near-miss reference, "
            f"got {len(report.high_confidence_unmarked_memories)} "
            f"(high={report.high_confidence_unmarked_memories}, low={report.low_confidence_unmarked_memories})"
        )
        warning = report.high_confidence_unmarked_memories[0]
        assert warning.suspected_name == existing
        assert warning.source_memory == "docs"

    def test_fuzzy_accepts_bare_token_when_jaccard_just_above_floor(self, fs_manager: MemoryManager) -> None:
        """
        Edge case: bare token is a clean substring of the existing memory name AND
        their tokenized Jaccard sits just above ``_FUZZY_BARE_TOKEN_JACCARD_FLOOR``
        (with floor = 0.6, this means 2/3 ≈ 0.667).
        """
        # existing has 3 name-tokens; bare has 2 of them -> jaccard = 2/3 = 0.667
        existing = "data-model-extra"
        bare = "data-model"
        assert len(bare) >= HIGH_CONFIDENCE_NAME_LENGTH
        _write(fs_manager, existing, "# extra notes")
        _write(fs_manager, "docs", f"see {bare} for naming")
        report = fs_manager.validate_referential_integrity()
        fuzzy = [w for w in report.high_confidence_unmarked_memories if not w.is_exact_match]
        assert len(fuzzy) == 1
        assert fuzzy[0].suspected_name == existing
        assert fuzzy[0].actual_token == bare

    def test_fuzzy_rejects_bare_token_when_jaccard_just_below_floor(self, fs_manager: MemoryManager) -> None:
        """
        Edge case: bare token is still a clean substring of the existing memory name,
        but their tokenized Jaccard is just below ``_FUZZY_BARE_TOKEN_JACCARD_FLOOR``
        (2/4 = 0.5 with the floor at 0.6). Must be rejected — without this gate,
        long candidate names would attract many borderline matches.
        """
        existing = "data-model-extra-stuff"  # 4 tokens
        bare = "data-model"  # 2 tokens; jaccard = 2/4 = 0.5
        assert len(bare) >= HIGH_CONFIDENCE_NAME_LENGTH
        _write(fs_manager, existing, "# notes")
        _write(fs_manager, "docs", f"see {bare} for naming")
        report = fs_manager.validate_referential_integrity()
        assert report.high_confidence_unmarked_memories == []
        assert report.low_confidence_unmarked_memories == []

    def test_fuzzy_requires_substring_containment(self, fs_manager: MemoryManager) -> None:
        """
        Edge case: bare token and existing name share several tokens (and even a topic
        prefix) but neither is a substring of the other. Without the containment
        requirement, sequence-ratio alone would mis-rank long names like
        ``frontend/X-subtleties`` vs ``frontend/Y-subtleties`` as near-misses.
        """
        existing = "frontend/text-editor-workflow"
        bare = "frontend/text-editor-features"  # shares "frontend", "text", "editor"; not a substring
        assert len(bare) >= HIGH_CONFIDENCE_NAME_LENGTH
        _write(fs_manager, existing, "# workflow notes")
        _write(fs_manager, "docs", f"see {bare} for layout")
        report = fs_manager.validate_referential_integrity()
        assert report.high_confidence_unmarked_memories == []
        assert report.low_confidence_unmarked_memories == []

    def test_fuzzy_accepts_reverse_containment(self, fs_manager: MemoryManager) -> None:
        """
        Edge case: the *existing* memory name is a substring of the longer bare token
        (rather than the other way around). The containment gate must hold in both
        directions, so this is still flagged.
        """
        existing = "playwright-gestures"
        bare = "playwright-gestures-guide"  # existing ⊂ bare
        assert len(bare) >= HIGH_CONFIDENCE_NAME_LENGTH
        _write(fs_manager, existing, "# notes")
        _write(fs_manager, "docs", f"see {bare} for details")
        report = fs_manager.validate_referential_integrity()
        fuzzy = [w for w in report.high_confidence_unmarked_memories if not w.is_exact_match]
        assert len(fuzzy) == 1
        assert fuzzy[0].suspected_name == existing
        assert fuzzy[0].actual_token == bare

    def test_unmarked_exact_match_suppressed_for_ignored_word(self, fs_manager: MemoryManager) -> None:
        """
        Names in ``_WORDS_TO_IGNORE_AS_MEMORY_NAME_CANDIDATES`` (e.g. ``core``) are
        common-word collisions and must not produce bare-occurrence warnings even
        when an exact memory of that name exists.
        """
        _write(fs_manager, "core", "# project core notes")
        _write(fs_manager, "docs", "this is the core of the system")
        report = fs_manager.validate_referential_integrity()
        # bare "core" matches the candidate name `core` literally but is filtered out
        assert all(w.suspected_name != "core" for w in report.high_confidence_unmarked_memories)
        assert all(w.suspected_name != "core" for w in report.low_confidence_unmarked_memories)

    def test_unmarked_exact_match_suppressed_for_topic_with_ignored_basename(self, fs_manager: MemoryManager) -> None:
        """
        The ignore filter applies to the *basename* of a candidate name, so a memory
        named ``frontend/core`` is also exempt from bare-occurrence warnings (the
        bare text ``frontend/core`` is more likely a directory reference than a
        forgotten memory link).
        """
        _write(fs_manager, "frontend/core", "# notes")
        _write(fs_manager, "docs", "the frontend/core module is documented here")
        report = fs_manager.validate_referential_integrity()
        assert all(w.suspected_name != "frontend/core" for w in report.high_confidence_unmarked_memories)
        assert all(w.suspected_name != "frontend/core" for w in report.low_confidence_unmarked_memories)

    def test_unmarked_exact_match_not_suppressed_for_non_ignored_basename(self, fs_manager: MemoryManager) -> None:
        """
        Sanity: the ignore filter must not over-apply to names whose basename happens
        to share a prefix with an ignored word.
        """
        _write(fs_manager, "frontend/core-utils", "# notes")
        _write(fs_manager, "docs", "the frontend/core-utils module is documented here")
        report = fs_manager.validate_referential_integrity()
        assert any(w.suspected_name == "frontend/core-utils" for w in report.high_confidence_unmarked_memories)

    def test_stale_reference_candidates_are_capped(self, fs_manager: MemoryManager) -> None:
        """
        The candidate list proposed for an unresolved ``mem:`` reference is capped at
        :attr:`MAX_STALE_REFERENCE_CANDIDATES`. Beyond a small number the list stops
        aiding disambiguation and becomes noise.
        """
        cap = MAX_STALE_REFERENCE_CANDIDATES
        # five memories all sharing basename `login` -> all tie at compute_name_similarity == 1.0
        candidate_names = ["admin/login", "api/login", "auth/login", "security/login", "users/login"]
        for name in candidate_names:
            _write(fs_manager, name, "# notes")
        _write(fs_manager, "docs", "old reference: `mem:login`")
        report = fs_manager.validate_referential_integrity()
        assert len(report.stale_references) == 1
        candidates = report.stale_references[0].candidates
        # cap enforced; alphabetical tiebreak among equally-scored candidates
        assert len(candidates) == cap
        assert candidates == candidate_names[:cap]

    def test_include_unmarked_false_skips_both_scans(self, fs_manager: MemoryManager) -> None:
        """
        With ``include_unmarked=False`` only stale references are reported; both the
        exact unmarked scan and the fuzzy near-miss scan are entirely skipped.
        """
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "playwright-gestures", "# notes")
        _write(
            fs_manager,
            "docs",
            "bare auth/login mention and a playwright-gestures-guide near-miss; also `mem:nope`",
        )
        report = fs_manager.validate_referential_integrity(include_unmarked=False)
        assert report.high_confidence_unmarked_memories == []
        assert report.low_confidence_unmarked_memories == []
        # stale reference is still reported regardless of the flag
        assert len(report.stale_references) == 1
        assert report.stale_references[0].referenced_name == "nope"

    def test_include_fuzzy_matching_false_keeps_exact_only(self, fs_manager: MemoryManager) -> None:
        """
        With ``include_unmarked=True`` but ``include_fuzzy_matching=False``, exact
        bare-occurrence warnings still fire but fuzzy near-misses are suppressed.
        """
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "playwright-gestures", "# notes")
        _write(
            fs_manager,
            "docs",
            "bare auth/login mention and a playwright-gestures-guide near-miss",
        )
        report = fs_manager.validate_referential_integrity(include_unmarked=True, include_fuzzy_matching=False)
        # exact match for auth/login is kept
        exact = [w for w in report.high_confidence_unmarked_memories if w.is_exact_match]
        fuzzy = [w for w in report.high_confidence_unmarked_memories if not w.is_exact_match]
        assert len(exact) == 1
        assert exact[0].suspected_name == "auth/login"
        # fuzzy near-miss for `playwright-gestures-guide` is suppressed
        assert fuzzy == []

    def test_self_reference_is_ignored(self, fs_manager: MemoryManager) -> None:
        # the basename `login` appears in `auth/login`'s own content -> must not be flagged
        _write(fs_manager, "auth/login", "this login flow ...")
        _write(fs_manager, "auth", "# auth notes")
        report = fs_manager.validate_referential_integrity()
        # `auth/login` mentioning its own basename `login` should not produce a warning;
        # `auth` mentioned in `auth/login` content also shouldn't (it's the prefix), and only
        # actual matches matter — assert no warning concerns the source itself
        for w in report.high_confidence_unmarked_memories + report.low_confidence_unmarked_memories:
            assert not (w.source_memory == "auth/login" and w.suspected_name in ("login", "auth/login"))

    def test_marked_reference_does_not_produce_unmarked_warning(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "see `mem:auth/login` for details")
        report = fs_manager.validate_referential_integrity()
        # the marked reference is valid; no warning should fire on that occurrence
        assert report.is_clean()

    def test_mixed_marked_and_bare_in_same_content(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "we have `mem:auth/login` plus a bare auth/login mention")
        report = fs_manager.validate_referential_integrity()
        # only the bare occurrence should be counted
        assert len(report.high_confidence_unmarked_memories) == 1
        assert report.high_confidence_unmarked_memories[0].occurrences == 1

    def test_empty_memory_skipped(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "")
        _write(fs_manager, "docs", "# nothing relevant")
        # must not raise even though one memory is empty
        report = fs_manager.validate_referential_integrity()
        assert report.is_clean()

    def test_read_only_status_propagated(self, tmp_path) -> None:
        manager = MemoryManager(serena_data_folder=tmp_path, read_only_memory_patterns=[r"frozen/.*"])
        _write(manager, "frozen/notes", "see bare auth/login mention")
        _write(manager, "auth/login", "# notes")
        report = manager.validate_referential_integrity()
        warnings = report.high_confidence_unmarked_memories
        assert len(warnings) == 1
        assert warnings[0].source_memory == "frozen/notes"
        assert warnings[0].source_is_read_only is True


class TestAutoPrefixBareReferences:
    def test_prefixes_high_confidence_warning_in_writable_memory(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "the auth/login process is documented here")
        result = fs_manager.auto_prefix_bare_references()
        assert result.total_replacements == 1
        assert len(result.autofixed) == 1
        # verify the file content was actually mutated
        assert fs_manager.load_memory("docs") == "the mem:auth/login process is documented here"

    def test_skips_low_confidence_by_default(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth", "# notes")
        _write(fs_manager, "docs", "use auth here")
        result = fs_manager.auto_prefix_bare_references()
        assert result.total_replacements == 0
        assert len(result.skipped_flat) == 1
        # content unchanged
        assert fs_manager.load_memory("docs") == "use auth here"

    def test_include_flat_names_widens_scope(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth", "# notes")
        _write(fs_manager, "docs", "use auth here")
        result = fs_manager.auto_prefix_bare_references(include_flat_names=True)
        assert result.total_replacements == 1
        assert fs_manager.load_memory("docs") == "use mem:auth here"

    def test_skips_read_only_source_by_default(self, tmp_path) -> None:
        manager = MemoryManager(serena_data_folder=tmp_path, read_only_memory_patterns=[r"frozen/.*"])
        _write(manager, "frozen/notes", "the auth/login process")
        _write(manager, "auth/login", "# notes")
        result = manager.auto_prefix_bare_references()
        assert result.total_replacements == 0
        assert len(result.skipped_read_only) == 1
        # content unchanged
        assert manager.load_memory("frozen/notes") == "the auth/login process"

    def test_include_read_only_modifies_read_only_source(self, tmp_path) -> None:
        manager = MemoryManager(serena_data_folder=tmp_path, read_only_memory_patterns=[r"frozen/.*"])
        _write(manager, "frozen/notes", "the auth/login process")
        _write(manager, "auth/login", "# notes")
        result = manager.auto_prefix_bare_references(include_read_only=True)
        assert result.total_replacements == 1
        assert manager.load_memory("frozen/notes") == "the mem:auth/login process"

    def test_multiple_occurrences_in_same_memory(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "auth/login here and auth/login there")
        result = fs_manager.auto_prefix_bare_references()
        assert result.total_replacements == 2
        assert fs_manager.load_memory("docs") == "mem:auth/login here and mem:auth/login there"

    def test_marked_references_left_alone(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "see `mem:auth/login` and also auth/login bare")
        result = fs_manager.auto_prefix_bare_references()
        # only the bare occurrence is rewritten; the already-marked one stays as-is
        assert result.total_replacements == 1
        assert fs_manager.load_memory("docs") == "see `mem:auth/login` and also mem:auth/login bare"

    def test_dry_run_does_not_modify_files(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "the auth/login process is documented here")
        result = fs_manager.auto_prefix_bare_references(dry_run=True)
        # report describes what *would* have been done
        assert result.dry_run is True
        assert result.total_replacements == 1
        assert len(result.autofixed) == 1
        # but the file on disk is unchanged
        assert fs_manager.load_memory("docs") == "the auth/login process is documented here"
        # running again non-dry actually rewrites
        result = fs_manager.auto_prefix_bare_references()
        assert result.dry_run is False
        assert fs_manager.load_memory("docs") == "the mem:auth/login process is documented here"

    def test_fuzzy_warnings_are_routed_to_skipped_fuzzy(self, fs_manager: MemoryManager) -> None:
        # set up a fuzzy near-miss case (token shares all parts with a longer existing name)
        existing = "adding_new_language_support_guide"
        bare = "adding_new_language_support"
        _write(fs_manager, existing, "# guide content")
        _write(fs_manager, "docs", f"See {bare} for details")
        result = fs_manager.auto_prefix_bare_references()
        # fuzzy match must NOT be auto-rewritten — it would require substring substitution
        assert result.total_replacements == 0
        assert len(result.skipped_fuzzy) == 1
        skipped = result.skipped_fuzzy[0]
        assert skipped.actual_token == bare
        assert skipped.suspected_name == existing
        # source unchanged
        assert fs_manager.load_memory("docs") == f"See {bare} for details"

    def test_no_double_prefix_on_repeated_runs(self, fs_manager: MemoryManager) -> None:
        _write(fs_manager, "auth/login", "# notes")
        _write(fs_manager, "docs", "the auth/login process")
        fs_manager.auto_prefix_bare_references()
        second = fs_manager.auto_prefix_bare_references()
        # idempotent: the second run should not touch anything
        assert second.total_replacements == 0
        assert fs_manager.load_memory("docs") == "the mem:auth/login process"


class TestRenameMemorySparesReadOnlyMemories:
    """Regression: a tool-context rename enumerated read-only memories, so propagating the
    reference into one raised ``PermissionError`` after the rename itself had already been applied.
    """

    @staticmethod
    def _manager(tmp_path, monkeypatch) -> MemoryManager:
        manager = MemoryManager(serena_data_folder=tmp_path, read_only_memory_patterns=[r"frozen/.*"])
        # the global memories of the machine would otherwise join the enumeration as well
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(manager, "_global_memory_dir", global_dir)
        _write(manager, "auth/login", "# login notes")
        _write(manager, "frozen/notes", "see `mem:auth/login`")
        _write(manager, "docs", "first `mem:auth/login`, then `mem:auth/login`")
        return manager

    def test_tool_context_rename_completes_and_leaves_read_only_reference_alone(self, tmp_path, monkeypatch) -> None:
        manager = self._manager(tmp_path, monkeypatch)

        message, n_updated = manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=True)

        assert "auth/signin" in message
        assert manager.load_memory("auth/signin") == "# login notes"
        assert manager.load_memory("docs") == "first `mem:auth/signin`, then `mem:auth/signin`"
        assert manager.load_memory("frozen/notes") == "see `mem:auth/login`"
        assert n_updated == 2

    def test_cli_context_rename_still_propagates_into_read_only_memories(self, tmp_path, monkeypatch) -> None:
        manager = self._manager(tmp_path, monkeypatch)

        _, n_updated = manager.rename_memory_and_propagate_references("auth/login", "auth/signin", is_tool_context=False)

        assert manager.load_memory("frozen/notes") == "see `mem:auth/signin`"
        assert manager.load_memory("docs") == "first `mem:auth/signin`, then `mem:auth/signin`"
        assert n_updated == 3


class TestMissingTopicDoesNotCreateDirectories:
    """Regression (#2322): failed lookups/mutations on missing nested topics must not create stray directories."""

    def test_missing_nested_project_and_global_lookups_leave_no_directories(self, tmp_path, monkeypatch) -> None:
        manager = MemoryManager(serena_data_folder=tmp_path)
        global_dir = tmp_path / "global"
        global_dir.mkdir()
        monkeypatch.setattr(manager, "_global_memory_dir", global_dir)

        with pytest.raises(FileNotFoundError):
            manager.load_memory("ghost/sub/note")
        assert manager.delete_memory("ghost_del/note", is_tool_context=True) == "Memory not found."
        with pytest.raises(FileNotFoundError):
            manager.move_memory("ghost_src/a", "ghost_dst/b", is_tool_context=True)
        with pytest.raises(FileNotFoundError):
            manager.load_memory("global/ghost_global/note")

        assert not (manager._project_memory_dir / "ghost").exists()
        assert not (manager._project_memory_dir / "ghost_del").exists()
        assert not (manager._project_memory_dir / "ghost_src").exists()
        assert not (manager._project_memory_dir / "ghost_dst").exists()
        assert not (global_dir / "ghost_global").exists()

        manager.save_memory("nested/ok", "hello", is_tool_context=True)
        assert manager.load_memory("nested/ok") == "hello"
