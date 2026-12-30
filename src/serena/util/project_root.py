# SPDX-License-Identifier: GPL-3.0-or-later

import os
from collections.abc import Iterator
from pathlib import Path


def find_project_root(root: str | Path | None = None, start: str | Path | None = None) -> str | None:
    """Find project root by walking up from CWD (or from ``start``).

    Returns the nearest ancestor that is either an explicit Serena project
    (contains .serena/project.yml) or a git root (contains .git, which may be a
    directory or, for git worktrees and submodules, a pointer file). The nearest
    such directory wins; a .serena/project.yml at the same level takes priority
    over .git only because they resolve to the same directory.

    Walking up with a single pass (rather than searching all levels for
    .serena/project.yml first and only then for .git) ensures a git worktree
    nested under another Serena project resolves to the worktree itself, instead
    of being hijacked by the ancestor project's .serena/project.yml.

    The home folder and the folders for temporary files are never a project root, even with a marker of their own: they hold
    unrelated files, which would all belong to that project.

    :param root: If provided, constrains the search to this directory and below
                 (acts as a virtual filesystem root). Search stops at this boundary.
    :param start: The folder from which to walk up; defaults to the current working directory.
                  It need not exist.
    :return: absolute path to project root or None if not suitable root is found
    """
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    boundary = Path(root).resolve() if root is not None else None

    def ancestors() -> Iterator[Path]:
        """Yield current directory and ancestors up to boundary."""
        yield current
        for parent in current.parents:
            yield parent
            if boundary is not None and parent == boundary:
                return

    # Single pass: the nearest project boundary wins, whether it is an explicit
    # Serena project (.serena/project.yml) or a git root (.git, a dir or a worktree
    # pointer file). This keeps a nested git worktree from being hijacked by an
    # ancestor's .serena/project.yml.
    # (taken from the environment, as `tempfile.gettempdir` writes a file and can settle for the working directory)
    temporary_folders = [os.environ[name] for name in ("TMPDIR", "TEMP", "TMP") if os.environ.get(name)]
    candidates = (os.path.expanduser("~"), "/tmp", "/var/tmp", "/usr/tmp", *temporary_folders)
    shared_folders = {Path(os.path.realpath(folder)) for folder in candidates if os.path.isabs(folder)}
    for directory in ancestors():
        if directory in shared_folders:
            continue
        if (directory / ".serena" / "project.yml").is_file() or (directory / ".git").exists():
            return str(directory)

    return None


def no_project_root_message(folder: str | Path) -> str:
    """
    :param folder: the folder from which no project root was found
    :return: the message that reports the missing project root, naming the folder
    """
    return (
        f"No project root found from cwd={folder} (no .serena/project.yml or .git found below the home folder and the folders "
        "for temporary files, which are never a project themselves); no project activated."
    )
