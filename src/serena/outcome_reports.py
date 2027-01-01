# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass

from serena.util.path_renderer import PathRenderer


@dataclass(frozen=True)
class UsesLeft:
    """
    The uses of a renamed symbol that the rename did not change, as far as they were determined.
    """

    n_references: int = 0
    """the number of references, as the language server reports them"""
    n_files_with_name: int = 0
    """the number of other files that hold the name, if the language server may not know the uses in them"""


@dataclass(frozen=True)
class RenameOutcome:
    """
    What a rename did, as facts, and the message that reports them.
    """

    name_path: str
    name: str
    """the symbol's name as searched for in the files"""
    new_name: str
    changed_files: tuple[str, ...]
    """the files touched by the rename, relative to the project root"""
    n_changes: int
    """the number of changes made: text edits and renamed files"""
    uses_left: UsesLeft

    def message(self) -> str:
        """
        :return: the report of the rename, naming the changed files and warning of uses it left
        """
        renderer = PathRenderer.current()
        files = ", ".join(renderer.render(f) for f in self.changed_files)
        msg = f"Successfully renamed '{self.name_path}' to '{self.new_name}' ({self.n_changes} changes applied in: {files})"
        if self.uses_left.n_references > 0:
            msg += (
                f"\nWarning: {self.uses_left.n_references} reference(s) to '{self.name_path}' were left unchanged. "
                "Search the project for the name and rename the remaining uses by hand."
            )
        elif self.uses_left.n_files_with_name > 0:
            msg += (
                f"\nWarning: {self.uses_left.n_files_with_name} other file(s) hold the name '{self.name}' and were left unchanged. "
                "The language server may not know whether they use the symbol (e.g. a JavaScript project without jsconfig.json or "
                "tsconfig.json). Search the project for the name and rename the uses by hand."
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
