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
    monkeypatch.setattr("tempfile.tempdir", None)

    assert find_project_root(start=shared / "scratch") is None
    assert find_project_root(start=project) == str(project)
