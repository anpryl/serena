import os
import time
from pathlib import Path

import pytest

from solidlsp.ls import SolidLanguageServer
from solidlsp.ls_config import LanguageServerConfig, LanguageServerId
from solidlsp.settings import SolidLSPSettings


@pytest.mark.go
@pytest.mark.parametrize("age", [0, 1.5, 2, 3600])
def test_a_file_rewritten_in_place_with_its_old_time_is_read_again(tmp_path: Path, age: float) -> None:
    """
    A file with the same inode and modification time counts as unchanged for gopls, as after `cp -p` over it, if it was old enough.

    :param age: the file's age, in seconds, when it is read first
    """
    path = tmp_path / "a.go"
    (tmp_path / "go.mod").write_text("module m\n\ngo 1.21\n")
    path.write_text("package m\n")
    settings = SolidLSPSettings(solidlsp_dir=str(tmp_path / "home"), project_data_path=str(tmp_path / ".serena"))
    server = SolidLanguageServer.create(LanguageServerConfig(ls_id=LanguageServerId.GO), str(tmp_path), solidlsp_settings=settings)

    def get_names() -> list[str]:
        return [symbol["name"] for symbol in server.request_document_symbols("a.go").root_symbols]

    with server.start_server_context():
        path.write_text("package m\n\nfunc Before() {}\n")
        past = time.time() - age
        os.utime(path, (past, past))
        assert get_names() == ["Before"]
        path.write_text("package m\n\nfunc After() {}\nfunc More() {}\n")
        os.utime(path, (past, past))
        assert get_names() == ["After", "More"]
