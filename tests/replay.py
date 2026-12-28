"""只在旧测试模块的生命周期内挂载归档夹具，测试退出即恢复默认数据源。"""
import os
from pathlib import Path
import tempfile
import zipfile

def setUpModule():
    global workspace, previous
    workspace = tempfile.TemporaryDirectory()
    with zipfile.ZipFile(Path(__file__).resolve().parents[1]/"archive"/"legacy-fixtures.zip") as data:
        data.extractall(workspace.name)
    previous = os.environ.get("HARNESS_REPLAY_DIR")
    os.environ["HARNESS_REPLAY_DIR"] = workspace.name


def tearDownModule():
    if previous is None:
        os.environ.pop("HARNESS_REPLAY_DIR", None)
    else:
        os.environ["HARNESS_REPLAY_DIR"] = previous
    workspace.cleanup()
