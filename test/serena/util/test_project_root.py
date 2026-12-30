from pathlib import Path

import pytest

from serena.util.project_root import find_project_root


def _make_project(folder: Path) -> Path:
    (folder / ".serena").mkdir(parents=True)
    (folder / ".serena" / "project.yml").write_text("project_name: x\n")
    return folder


@pytest.mark.parametrize("variable", ["HOME", "TMPDIR"])
def test_a_shared_folder_is_no_project_but_the_projects_in_it_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    shared = _make_project(tmp_path.resolve() / "shared")
    project = _make_project(shared / "project")
    (shared / "scratch").mkdir()
    monkeypatch.setenv(variable, str(shared))

    assert find_project_root(start=shared / "scratch") is None
    assert find_project_root(start=project) == str(project)


def test_a_project_is_found_without_a_home_folder_or_a_writable_temporary_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _make_project(tmp_path.resolve() / "project")
    monkeypatch.delenv("HOME")
    monkeypatch.setattr("os.path.expanduser", lambda path: path)
    monkeypatch.setattr("tempfile._get_default_tempdir", lambda *_: 1 / 0)
    monkeypatch.setattr("tempfile.tempdir", None)

    assert find_project_root(start=project) == str(project)


def test_an_unusable_temporary_or_home_folder_does_not_hide_a_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _make_project(tmp_path.resolve() / "~")
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    monkeypatch.setenv("TEMP", str(loop))
    monkeypatch.setattr("os.path.expanduser", lambda path: path)
    monkeypatch.chdir(tmp_path)

    assert find_project_root(start=project) == str(project)
