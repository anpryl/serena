# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass

from serena.util.path_renderer import PathRenderer


@dataclass(frozen=True)
class RenameOutcome:
    """
    What a rename did, as facts, and the message that reports them.
    """

    name_path: str
    new_name: str
    changed_files: tuple[str, ...]
    """the files touched by the rename, relative to the project root"""
    n_changes: int
    """the number of changes made: text edits and renamed files"""
    n_uses_left: int
    """the number of uses of the symbol that the rename did not change (references the language server reports, or other files that hold the name); 0 if it was not determined"""

    def message(self) -> str:
        """
        :return: the report of the rename, naming the changed files and warning of uses it left
        """
        renderer = PathRenderer.current()
        files = ", ".join(renderer.render(f) for f in self.changed_files)
        msg = f"Successfully renamed '{self.name_path}' to '{self.new_name}' ({self.n_changes} changes applied in: {files})"
        if self.n_uses_left > 0:
            msg += (
                f"\nWarning: {self.n_uses_left} other use(s) of '{self.name_path}' were left unchanged. "
                "The language server may not know the project's other files (e.g. a JavaScript project without jsconfig.json or tsconfig.json). "
                "Search the project for the name and rename the remaining uses by hand."
            )
        return msg


@dataclass(frozen=True)
class SymbolLookupOutcome:
    """
    What a symbol lookup found, as facts, and the hint that follows from them.
    """

    name_path_pattern: str
    relative_path: str
    """the file or directory the lookup was restricted to; empty if it was not"""
    n_matches: int

    GO_SUFFIX = ".go"

    @property
    def is_empty_go_lookup_of_nested_name_path(self) -> bool:
        return self.n_matches == 0 and self.relative_path.endswith(self.GO_SUFFIX) and "/" in self.name_path_pattern.strip("/")

    def hint(self) -> str:
        """
        :return: text to append to the lookup result; empty if there is nothing to add
        """
        if self.is_empty_go_lookup_of_nested_name_path:
            last_segment = self.name_path_pattern.strip("/").rsplit("/", 1)[-1]
            return f"\nGo methods are top-level symbols: try `{last_segment}`."
        return ""
