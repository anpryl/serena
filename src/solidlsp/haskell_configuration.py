# SPDX-License-Identifier: MIT
"""
Tells with which language and extensions the Haskell Language Server parses a file of a cabal project, for projects whose
configuration is simple enough to be certain. All forms that are not known here are refused, instead of the harmful ones.
"""

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


class UnsupportedConfigurationError(ValueError):
    """
    The project's configuration has a form that is not known here, so that the options of its files cannot be told
    """


_Lines = list[tuple[int, str]]
"""
non-empty lines without comments, as indentation and stripped text
"""


@dataclass
class _Element:
    """
    A field or section of a cabal file or cabal project file
    """

    header: str
    body: _Lines

    _FIELD_PATTERN = re.compile(r"([A-Za-z][\w-]*):(?: +(.*))?", re.ASCII)

    def as_field(self) -> tuple[str, str] | None:
        """
        :return: the field's name and value; None if the element is a section
        """
        field_match = self._FIELD_PATTERN.fullmatch(self.header)
        if field_match is None:
            return None
        return field_match[1].lower(), "\n".join([field_match[2] or "", *(text for _, text in self.body)]).strip()


def _split_into_lines(text: str) -> _Lines:
    lines = []
    for line in text.split("\n"):
        if not line.isprintable() or "{" in line or "}" in line:  # other white space than spaces; the syntax with braces
            raise UnsupportedConfigurationError(f"The line {line!r} is not supported")
        stripped = line.strip(" ")
        if stripped and not stripped.startswith("--"):
            lines.append((len(line) - len(line.lstrip(" ")), stripped))
    return lines


def _split_into_elements(lines: _Lines) -> Iterator[_Element]:
    """
    :param lines: the lines of a file, or those of a section's body
    """
    elements: list[_Element] = []
    for indentation, text in lines:
        if indentation < lines[0][0]:
            raise UnsupportedConfigurationError(f"The indentation of {text!r} is not supported")
        if indentation == lines[0][0]:
            elements.append(_Element(text, []))
        else:
            elements[-1].body.append((indentation, text))
    return iter(elements)


def _read_fields(elements: Iterator[_Element], allowed_names: frozenset[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for element in elements:
        field = element.as_field()
        if field is None or field[0] not in allowed_names or field[0] in fields:
            raise UnsupportedConfigurationError(f"{element.header!r} is not supported here")
        fields[field[0]] = field[1]
    return fields


def _split_file(text: str) -> Iterator[_Element]:
    lines = _split_into_lines(text)
    if lines and lines[0][0] != 0:
        raise UnsupportedConfigurationError("The first line is indented")
    return _split_into_elements(lines)


_HARMLESS_OPTION_PATTERN = re.compile(
    r"(?:-W[\w=-]*|-w|-O[012]?|-j\d*|-threaded|-rtsopts(?:=\w+)?|-fhide-source-paths|-main-is\s+[A-Za-z][\w.]*"
    r"|-with-rtsopts=[\w-]+|\"-with-rtsopts=[\w -]+\")(?:\s+|$)",
    re.ASCII,
)
"""
matches an option of GHC that affects neither how a file is parsed nor what is run or read to parse it, up to the next option.
A quote groups words only at the start of a word, so it is not allowed elsewhere.
"""


def _check_ghc_options(value: str) -> None:
    position = 0
    while position < len(value):
        option_match = _HARMLESS_OPTION_PATTERN.match(value, position)
        if option_match is None:
            raise UnsupportedConfigurationError(f"The options {value[position:]!r} are not supported")
        position = option_match.end()


def _split_folder(folder: str) -> tuple[str, ...]:
    """
    :return: the folder's path as its parts; none for the current folder
    """
    parts = tuple(part for part in folder.split("/") if part != ".")
    if not all(re.fullmatch(r"[\w-][\w.-]*", part, re.ASCII) for part in parts):
        raise UnsupportedConfigurationError(f"The folder {folder!r} is not supported")
    return parts


@dataclass(frozen=True)
class CabalPackage:
    """
    What a cabal file says of how the package's files are parsed. All components must have the same options, as the server uses those
    of the component it loads first where several of them hold a file.
    """

    parse_options: tuple[str, ...]
    source_folders: frozenset[tuple[str, ...]]

    _METADATA_FIELDS = frozenset(
        (
            *("cabal-version", "name", "version", "build-type", "synopsis", "description", "category", "homepage", "bug-reports", "author"),
            *("maintainer", "copyright", "license", "license-file", "license-files", "stability", "tested-with"),
            *("extra-source-files", "extra-doc-files", "data-files"),
        )
    )
    _HARMLESS_COMPONENT_FIELDS = frozenset(
        (
            *("exposed-modules", "other-modules", "autogen-modules", "main-is", "type", "visibility"),
            *("build-depends", "build-tool-depends", "buildable"),
        )
    )
    _COMPONENT_FIELDS = _HARMLESS_COMPONENT_FIELDS | {"default-language", "default-extensions", "ghc-options", "hs-source-dirs"}
    _CONDITIONAL_FIELDS = frozenset(("build-depends", "buildable"))
    _COMPONENT_PATTERN = re.compile(r"library(?: [\w-]+)?|(?:executable|test-suite|benchmark) [\w-]+", re.ASCII)

    @classmethod
    @lru_cache(maxsize=64)
    def parse(cls, text: str) -> "CabalPackage":
        """
        :param text: the contents of the cabal file
        :raises UnsupportedConfigurationError: if the file has anything whose effect is not known here
        """
        metadata_elements, components = [], []
        has_section = False
        for element in _split_file(text):
            is_field = element.as_field() is not None
            has_section = has_section or not is_field
            if is_field:
                if has_section:  # cabal ignores it
                    raise UnsupportedConfigurationError(f"{element.header!r} stands after a section")
                metadata_elements.append(element)
            elif cls._COMPONENT_PATTERN.fullmatch(element.header):
                components.append(cls._read_component(element))
            elif re.fullmatch(r"flag [\w-]+", element.header, re.ASCII):
                _read_fields(_split_into_elements(element.body), frozenset(("description", "manual", "default")))
            else:
                raise UnsupportedConfigurationError(f"{element.header!r} is not supported in a cabal file")
        metadata = _read_fields(iter(metadata_elements), cls._METADATA_FIELDS)
        if metadata.get("build-type") != "Simple":  # cabal's default for older files is a build script
            raise UnsupportedConfigurationError("The cabal file does not have the build type Simple")
        if len({options for options, _ in components}) != 1:
            raise UnsupportedConfigurationError("The package has no component, or components with different options")

        # cabal ignores fields that are younger than the file's version, and the language and extensions came with 1.10
        cabal_version = metadata.get("cabal-version", "")
        if not re.fullmatch(r"1\.1[02]|[2-9]\.\d{1,2}", cabal_version, re.ASCII):
            raise UnsupportedConfigurationError(f"The cabal-version {cabal_version!r} is not supported")
        return cls((cabal_version, *components[0][0]), frozenset(folder for _, folders in components for folder in folders))

    @classmethod
    def _read_component(cls, component: _Element) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
        """
        :return: the language and extensions; the folders with the component's source files
        """
        field_elements = []
        for element in _split_into_elements(component.body):
            if element.as_field() is None and re.fullmatch(r"if .*|else", element.header):
                _read_fields(_split_into_elements(element.body), cls._CONDITIONAL_FIELDS)
            else:
                field_elements.append(element)
        fields = _read_fields(iter(field_elements), cls._COMPONENT_FIELDS)

        _check_ghc_options(fields.get("ghc-options", ""))
        options = [fields.get("default-language", ""), *re.split(r"[\s,]+", fields.get("default-extensions", ""))]
        for option in options:
            if not re.fullmatch(r"\w*", option, re.ASCII) or option.lower() == "cpp":  # the preprocessor reads other files
                raise UnsupportedConfigurationError(f"The language or extension {option!r} is not supported")
        folders = [_split_folder(folder) for folder in re.split(r"[\s,]+", fields.get("hs-source-dirs", "."))]
        return tuple(options), folders


@dataclass(frozen=True)
class FileParseOptions:
    """
    With what a file is parsed, and where that is written
    """

    parse_options: tuple[str, ...]
    configuration_paths: tuple[Path, ...]
    """
    the files that were read, and the folders in which another file would change the result. The options were the same since a point
    in time if none of these changed since then: a file that is added or removed changes its folder.
    """


class HaskellConfiguration:
    """
    The configuration of a cabal project whose `hie.yaml` does no more than to select a cabal project file beside it.
    """

    _HIE_PATTERN = re.compile(r'cradle:\n( +)cabal:(?:\n\1 +cabalProject: +("?)(?:\./)?(cabal\.project[\w.-]*)\2)?\n*', re.ASCII)
    _PROJECT_FIELDS = frozenset(("packages", "optimization", "tests", "benchmarks"))
    _PROJECT_PACKAGE_FIELDS = frozenset(("ghc-options", "flags"))

    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root

    def get_parse_options(self, relative_path: str) -> FileParseOptions:
        """
        :param relative_path: the path of a Haskell file, relative to the project root, with slashes
        :raises UnsupportedConfigurationError: if the options cannot be told
        :raises OSError: if a file of the configuration cannot be read
        """
        root = self._project_root
        folder_parts = tuple(relative_path.split("/")[:-1])

        # the server uses the closest hie.yaml
        for i in range(len(folder_parts)):
            if os.path.lexists(root.joinpath(*folder_parts[: i + 1], "hie.yaml")):
                raise UnsupportedConfigurationError("There is a hie.yaml below the project root")
        hie_path = root / "hie.yaml"
        hie_match = self._HIE_PATTERN.fullmatch(self._read(hie_path))
        if hie_match is None:
            raise UnsupportedConfigurationError("hie.yaml does not merely select a cabal project beside it")
        project_path = root / (hie_match[3] or "cabal.project")
        for suffix in (".local", ".freeze"):
            if os.path.lexists(f"{project_path}{suffix}"):
                raise UnsupportedConfigurationError(f"There is a {project_path.name}{suffix}")

        # find the package that holds the file
        configuration_paths = [hie_path, project_path, root]
        owners = []
        for package_folder in self._read_package_folders(project_path):
            folder_path = root.joinpath(*package_folder)
            cabal_paths = sorted(folder_path.glob("*.cabal"))
            if len(cabal_paths) != 1:
                raise UnsupportedConfigurationError(f"There is not exactly one cabal file in {folder_path}")
            configuration_paths += [folder_path, *cabal_paths]
            package = CabalPackage.parse(self._read(cabal_paths[0]))
            source_folders = [(*package_folder, *source_folder) for source_folder in package.source_folders]
            if any(folder_parts[: len(source_folder)] == source_folder for source_folder in source_folders):
                owners.append(package)
        if len(owners) != 1:
            raise UnsupportedConfigurationError(f"{relative_path} does not belong to exactly one package")
        return FileParseOptions(owners[0].parse_options, tuple(configuration_paths))

    @staticmethod
    def _read(path: Path) -> str:
        if path.is_symlink() or not path.is_file():
            raise UnsupportedConfigurationError(f"{path} is not a regular file")
        with path.open(encoding="utf-8", newline="") as f:
            return f.read()

    def _read_package_folders(self, project_path: Path) -> set[tuple[str, ...]]:
        field_elements = []
        for element in _split_file(self._read(project_path)):
            if element.as_field() is None and re.fullmatch(r"package [\w-]+", element.header, re.ASCII):
                fields = _read_fields(_split_into_elements(element.body), self._PROJECT_PACKAGE_FIELDS)
                _check_ghc_options(fields.get("ghc-options", ""))
            else:
                field_elements.append(element)
        fields = _read_fields(iter(field_elements), self._PROJECT_FIELDS)
        folders = {_split_folder(folder.removesuffix("/")) for folder in re.split(r"[\s,]+", fields.get("packages", ""))}
        for folder in folders:
            path = self._project_root.joinpath(*folder)
            if os.path.realpath(path) != os.path.join(os.path.realpath(self._project_root), *folder):
                raise UnsupportedConfigurationError(f"{path} is behind a link")
        return folders


_PRAGMA_START_PATTERN = re.compile(r"\{-#\s*((?:OPTIONS|LANGUAGE|INCLUDE)\w*)", re.IGNORECASE)
_PRAGMA_WORD_PATTERNS = {
    "LANGUAGE": re.compile(r"(?!CPP\b)[A-Za-z]\w*,?|,", re.IGNORECASE | re.ASCII),
    "OPTIONS_GHC": re.compile(r"-W[\w=-]*|-w|-f(?:no-)?warn-[\w-]+", re.ASCII),
    "OPTIONS_HADDOCK": re.compile(r"[\w-]+,?|,", re.ASCII),
}
"""
the words of pragmas that cannot make a file's symbols depend on a program or another file
"""


def has_only_harmless_pragmas(contents: str) -> bool:
    """
    :return: whether a Haskell file is parsed without running a program on it or reading another file, as far as the file itself says
    """
    for start_match in _PRAGMA_START_PATTERN.finditer(contents):
        word_pattern = _PRAGMA_WORD_PATTERNS.get(start_match[1].upper())
        end = contents.find("#-}", start_match.end())
        if word_pattern is None or end == -1:
            return False
        if not all(word_pattern.fullmatch(word) for word in contents[start_match.end() : end].split()):
            return False
    return True
