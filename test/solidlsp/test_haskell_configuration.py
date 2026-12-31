"""
The options with which a Haskell file is parsed are told only for configurations of which every line is understood.
"""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from solidlsp.haskell_configuration import CabalPackage, HaskellConfiguration, UnsupportedConfigurationError, has_only_harmless_pragmas

CABAL_FILE = """\
cabal-version: 1.12

-- This file has been generated from package.yaml by hpack version 0.38.3.

name:           p
version:        0.1.0
description:    About CPP and
                default-extensions: CPP
build-type:     Simple
extra-source-files:
    package.yaml

flag slow
  description: Slow tests
  manual: True
  default: False

library
  exposed-modules:
      A
      B.C
  other-modules:
      Paths_p
  hs-source-dirs:
      library
  default-extensions:
      LambdaCase
      MagicHash
  ghc-options: -Wall -Wno-orphans -fhide-source-paths
  build-depends:
      base >=4.7 && <5
    , text
  default-language: Haskell2010

executable p
  main-is: P.hs
  hs-source-dirs:
      app
  default-extensions:
      LambdaCase
      MagicHash
  ghc-options: -rtsopts -threaded -O2 "-with-rtsopts=-N -A64m" -main-is P
  default-language: Haskell2010
  if flag(slow)
    build-depends:
        aeson
  else
    buildable: False
"""
PROJECT_FILE = """\
-- a comment
packages: . packages/q

optimization: 0
tests: True

package p
  -- another comment
  ghc-options: -j -Wall -Werror
  flags: +slow
"""
OTHER_PACKAGE = """\
cabal-version: 3.0
name: q
build-type: Simple
library
  exposed-modules: Q
  hs-source-dirs: src
  default-language: GHC2021
"""
HIE_FILE = 'cradle:\n  cabal:\n    cabalProject: "./cabal.project.dev"\n'
OPTIONS = ("1.12", "Haskell2010", "LambdaCase", "MagicHash")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    files = {
        "hie.yaml": HIE_FILE,
        "cabal.project.dev": PROJECT_FILE,
        "p.cabal": CABAL_FILE,
        "packages/q/q.cabal": OTHER_PACKAGE,
        "library/B/C.hs": "",
        "packages/q/src/Q.hs": "",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return tmp_path


def test_each_file_has_the_options_of_its_package(project: Path) -> None:
    configuration = HaskellConfiguration(project)
    assert configuration.get_parse_options("library/B/C.hs").parse_options == OPTIONS
    assert configuration.get_parse_options("app/P.hs").parse_options == OPTIONS
    assert configuration.get_parse_options("packages/q/src/Q.hs").parse_options == ("3.0", "GHC2021", "")


def test_all_files_and_folders_of_the_configuration_are_named(project: Path) -> None:
    names = ("hie.yaml", "cabal.project.dev", ".", "p.cabal", "packages/q", "packages/q/q.cabal")
    options = HaskellConfiguration(project).get_parse_options("library/B/C.hs")
    assert set(options.configuration_paths) == {project / name for name in names}


@pytest.mark.parametrize("path", ["Setup.hs", "scripts/X.hs", "libraryX/A.hs", "packages/q/Q.hs"])
def test_files_outside_the_source_folders_are_refused(project: Path, path: str) -> None:
    with pytest.raises(UnsupportedConfigurationError):
        HaskellConfiguration(project).get_parse_options(path)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("hie.yaml", "cradle:\n  cabal:\n"),  # selects cabal.project, which does not exist
        ("hie.yaml", "cradle:\n  cabal:\n    component: lib:p\n"),
        ("hie.yaml", 'cradle:\n  cabal:\n    cabalProject: "../cabal.project"\n'),
        ("hie.yaml", "cradle:\n  stack:\n"),
        ("hie.yaml", HIE_FILE.replace("    cabalProject", "  cabalProject")),
        ("hie.yaml", HIE_FILE.replace("    cabalProject", " cabalProject")),
        ("hie.yaml", "cradle:\n  bios:\n    program: ./flags\n"),
        ("hie.yaml", HIE_FILE + "dependencies: [x]\n"),
        ("library/hie.yaml", HIE_FILE),
        ("library/B/hie.yaml", HIE_FILE),
        ("cabal.project.dev.local", ""),
        ("cabal.project.dev.freeze", ""),
        ("other.cabal", OTHER_PACKAGE),
        ("cabal.project.dev", PROJECT_FILE + "import: other.project\n"),
        ("cabal.project.dev", PROJECT_FILE + "program-options\n  ghc-options: -Wall\n"),
        ("cabal.project.dev", PROJECT_FILE.replace("-Werror", "-XMagicHash")),
        ("cabal.project.dev", PROJECT_FILE.replace("-Werror", "-Werror\n    -XMagicHash")),
        ("cabal.project.dev", PROJECT_FILE.replace("-- another comment", "documentation: True")),
        ("cabal.project.dev", PROJECT_FILE.replace("packages/q", "packages/*")),
        ("cabal.project.dev", PROJECT_FILE.replace("packages/q", "../q")),
        ("cabal.project.dev", PROJECT_FILE.replace("packages/q", "/q")),
        ("cabal.project.dev", PROJECT_FILE.replace("packages/q\n", "packages/q\n\n  ../q\n")),
        ("cabal.project.dev", PROJECT_FILE.replace("packages/q", "packages/missing")),
        ("cabal.project.dev", PROJECT_FILE.replace("tests:", "Packages: x\ntests:")),
        ("packages/q/q.cabal", OTHER_PACKAGE.replace("src", "../../library")),
        ("p.cabal", CABAL_FILE.replace("      app\n", "      packages/q/src\n")),
    ],
)
def test_other_projects_are_refused(project: Path, name: str, text: str) -> None:
    (project / name).write_text(text)
    path = "packages/q/src/Q.hs" if name == "p.cabal" else "library/B/C.hs"
    with pytest.raises((UnsupportedConfigurationError, OSError)):
        HaskellConfiguration(project).get_parse_options(path)


@pytest.mark.parametrize("name", ["hie.yaml", "cabal.project.dev", "p.cabal", "packages/q"])
def test_a_configuration_behind_a_link_is_refused(project: Path, name: str) -> None:
    (project / name).rename(project / "real")
    (project / name).symlink_to(project / "real")
    with pytest.raises(UnsupportedConfigurationError):
        HaskellConfiguration(project).get_parse_options("library/B/C.hs")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("default-extensions:\n      LambdaCase\n      MagicHash\n  ghc-options: -rtsopts", "ghc-options: -rtsopts"),
        ("      MagicHash\n  ghc-options: -rtsopts", "  ghc-options: -rtsopts"),
        ("default-language: Haskell2010\n  if", "default-language: GHC2021\n  if"),
        ("    build-depends:\n        aeson", "    default-extensions: MultiWayIf"),
        ("    build-depends:\n        aeson", "    other-modules: X"),
        ("    build-depends:\n        aeson", "    if flag(x)\n      build-depends: aeson"),
        ("  else\n", "  elif flag(x)\n"),
        ("LambdaCase\n", "CPP\n"),
        ("LambdaCase\n", "cpp\n"),
        ("LambdaCase\n", '"CPP"\n'),
        ("LambdaCase\n", '"\\67PP"\n'),
        ("  default-language: Haskell2010\n\n", "  default-language:Haskell2010\n\n"),
        ("  default-language: Haskell2010\n\n", "  default-language: Haskell2010\n  default-extensions:CPP\n\n"),
        ("  default-language: Haskell2010\n\n", "  default-language: Haskell2010\n  Default-Extensions: CPP\n\n"),
        ("  default-language: Haskell2010\n\n", "  default-language: Haskell2010\n  cpp-options: -DX\n\n"),
        ("  default-language: Haskell2010\n\n", "  default-language: Haskell2010\n  extensions: MagicHash\n\n"),
        ("-Wall -Wno-orphans", "-Wall -XMagicHash"),
        ("-Wall -Wno-orphans", "-Wall -cpp"),
        ("-Wall -Wno-orphans", '-Wall "-cpp"'),
        ("-Wall -Wno-orphans", '-Wall "\\45cpp"'),
        ("-Wall -Wno-orphans", "-Wall -F -pgmF x"),
        ("-Wall -Wno-orphans", "-Wall -fplugin=P"),
        ("-Wall -Wno-orphans", "-Wall @options"),
        ("-Wall -Wno-orphans", "-Wall -main-is"),
        ("-Wall -Wno-orphans", "-Wall,-cpp"),
        ("-threaded -O2", '-threaded" -cpp "-O2'),
        ("build-type:     Simple\n", ""),
        ("cabal-version: 1.12\n", ""),
        ("cabal-version: 1.12\n", "cabal-version: 1.8\n"),
        ("build-type:     Simple\n", "build-type: Custom\n"),
        ("build-type:     Simple\n", "build-type: Simple\nBuild-Type: Custom\n"),
        ("library\n  exposed", "custom-setup\n  setup-depends: base\nlibrary\n  exposed"),
        ("library\n  exposed", "common c\n  default-extensions: CPP\nlibrary\n  import: c\n  exposed"),
        ("library\n  exposed", "library {\n  exposed"),
        ("  exposed-modules:\n", "  exposed-modules:\t\n"),
        ("  exposed-modules:\n", "   exposed-modules:\n"),
        ("      library\n", "      ../library\n"),
        ("      library\n", "      /library\n"),
        ("    buildable: False\n", "    buildable: False\nlicense: MIT\n"),
        ("version:        0.1.0\n", "version: 0.1.0\nflag x\n  manual: True\n"),
        ("-Wall -Wno-orphans", '-W"-with-rtsopts= -XMagicHash -W"'),
        ("-Wall -Wno-orphans", '-Wall"-with-rtsopts=-N"'),
        ("-Wall -Wno-orphans", '"-with-rtsopts=-N"-cpp'),
    ],
)
def test_other_cabal_files_are_refused(old: str, new: str) -> None:
    assert CABAL_FILE.count(old) == 1 or old == "LambdaCase\n"
    with pytest.raises(UnsupportedConfigurationError):
        CabalPackage.parse(CABAL_FILE.replace(old, new))


def test_an_indented_cabal_file_is_refused() -> None:
    with pytest.raises(UnsupportedConfigurationError):
        CabalPackage.parse("".join(f" {line}" for line in CABAL_FILE.splitlines(keepends=True)))


@pytest.mark.parametrize(
    ("contents", "is_harmless"),
    [
        ("module A where\n", True),
        ("{-# LANGUAGE LambdaCase,\n    MagicHash , NoStarIsType #-}\n{-# INLINE f #-}\n", True),
        ("{-# OPTIONS_GHC -Wno-orphans -fno-warn-unused-imports #-}\n{-# OPTIONS_HADDOCK hide, prune #-}\n", True),
        ("{-# LANGUAGE CPP #-}", False),
        ("{-# language LambdaCase, Cpp #-}", False),
        ("{-#\n  LANGUAGE LambdaCase,CPP#-}", False),
        ("{-# LANGUAGE{-x-}CPP #-}", False),
        ("{-# LANGUAGE--x\nCPP #-}", False),
        ("{-# LANGUAGE LambdaCase #-}\n{-# LANGUAGE CPP", False),
        ("{-# OPTIONS_GHC -F -pgmF autoexporter #-}", False),
        ("{-# OPTIONS_GHC -Wall -fplugin=P #-}", False),
        ("{-# OPTIONS_GHC-cpp #-}", False),
        ("{-# OPTIONS -Wall #-}", False),
        ("{-# OPTIONS_GHC " + " " * 1_000_000 + "-cpp #-}", False),
        ("{-# LANGUAGE " * 100_000, False),
    ],
)
def test_pragmas(contents: str, is_harmless: bool) -> None:
    assert has_only_harmless_pragmas(contents) is is_harmless


_CABAL_PARSER = """\
import qualified Data.ByteString as B
import Data.Maybe (fromMaybe)
import Distribution.CabalSpecVersion (showCabalSpecVersion)
import Distribution.Compiler (CompilerFlavor (GHC), perCompilerFlavorToList)
import Distribution.PackageDescription
import Distribution.PackageDescription.Parsec (parseGenericPackageDescriptionMaybe)
import Distribution.Pretty (prettyShow)
import System.Environment (getArgs)

infos :: GenericPackageDescription -> [[BuildInfo]]
infos p = maybe [] (pure . f libBuildInfo) (condLibrary p) ++ g libBuildInfo (condSubLibraries p) ++ g buildInfo (condExecutables p)
  ++ g testBuildInfo (condTestSuites p) ++ g benchmarkBuildInfo (condBenchmarks p)
  where
    g get = map (f get . snd)
    f get tree = get (condTreeData tree) : concatMap branch (condTreeComponents tree)
      where branch (CondBranch _ yes no) = f get yes ++ maybe [] (f get) no

describe :: GenericPackageDescription -> String
describe p = show (showCabalSpecVersion (specVersion d), prettyShow (buildType d), map component (infos p))
  where
    d = packageDescription p
    component is = (maybe "" prettyShow (defaultLanguage (head is)), map prettyShow (concatMap defaultExtensions is), concatMap options is)
    options i = concatMap snd (perCompilerFlavorToList (options' i)) ++ cppOptions i ++ map prettyShow (oldExtensions i ++ otherExtensions i)
    options' = Distribution.PackageDescription.options

main :: IO ()
main = getArgs >>= readFile . head >>= mapM_ one . lines
  where one path = B.readFile path >>= putStrLn . maybe "()" describe . parseGenericPackageDescriptionMaybe
"""


@pytest.mark.skipif(shutil.which("runghc") is None, reason="GHC is not installed")
def test_accepted_cabal_files_mean_the_same_to_cabal(tmp_path: Path) -> None:
    generator = random.Random(0)
    lines = [
        *CABAL_FILE.splitlines(),
        "  default-extensions: CPP",
        "cabal-version: 1.8",
        "  ghc-options: -XMagicHash",
        "  if os(linux)",
        "library q",
    ]

    def vary() -> str:
        varied = CABAL_FILE.splitlines()
        for _ in range(generator.randint(1, 3)):
            i, j = generator.randrange(len(varied)), generator.randrange(len(varied))
            match generator.randrange(5):
                case 0:
                    varied.insert(i, varied.pop(j))
                case 1:
                    varied.insert(i, generator.choice(lines))
                case 2:
                    del varied[i]
                case 3:
                    varied[i] = " " * generator.randrange(7) + varied[i].lstrip()
                case 4:
                    position = generator.randrange(len(varied[i]) + 1)
                    varied[i] = varied[i][:position] + generator.choice([" ", '"', ",", "\n", ":", "--", "\\"]) + varied[i][position:]
        return "\n".join(varied) + "\n"

    # collect variants that are accepted here
    accepted: dict[Path, CabalPackage] = {}
    for text in {vary() for _ in range(20_000)}:
        try:
            package = CabalPackage.parse(text)
        except UnsupportedConfigurationError:
            continue
        path = tmp_path / f"{len(accepted)}.cabal"
        path.write_text(text)
        accepted[path] = package

    # compare with cabal's parser
    (tmp_path / "Main.hs").write_text(_CABAL_PARSER)
    (tmp_path / "files").write_text("".join(f"{path}\n" for path in accepted))
    command = ["runghc", str(tmp_path / "Main.hs"), str(tmp_path / "files")]
    output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120).stdout.splitlines()
    assert len(output) == len(accepted) > 1000
    num_compared = 0
    for (path, package), description in zip(accepted.items(), output, strict=True):
        if description == "()":
            continue  # cabal refuses the file, so that the language server gives no symbols
        cabal_version, build_type, components = json.loads(description.replace("(", "[").replace(")", "]"))
        assert build_type == "Simple", path.read_text()
        for language, extensions, options in components:
            assert (cabal_version, language, *extensions) == tuple(o for o in package.parse_options if o or o == language), path.read_text()
            assert not [option for option in options if option.startswith(("-X", "-cpp", "-F", "@"))], path.read_text()
        num_compared += 1
    assert num_compared > 500
