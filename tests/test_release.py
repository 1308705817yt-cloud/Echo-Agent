"""公开入口的配置与发布文档回归。测试仅读取临时密钥文件。"""
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.__main__ import configure_model
from harness.setup import main as setup
from harness.model import use_project_key


class ReleaseTests(unittest.TestCase):
    def test_credential_precedence_and_scope(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            source = Path(folder) / ".env"
            source.write_text("DEEPSEEK_API_KEY=local-example\nHARNESS_LIVE=1\nHARNESS_HOST=example\n",
                              encoding="utf-8")
            with patch("harness.model.PROJECT_ENV", source):
                args = SimpleNamespace(live=False, offline=False, project_key=False)
                configure_model(args)
                self.assertNotIn("DEEPSEEK_API_KEY", os.environ)
                self.assertEqual(os.environ["HARNESS_LIVE"], "0")
                args.live = True
                configure_model(args)
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "local-example")
                self.assertNotIn("HARNESS_HOST", os.environ)
                os.environ["DEEPSEEK_API_KEY"] = "process-example"
                use_project_key()
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "process-example")
                use_project_key(prefer_file=True)
                self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "local-example")

    def test_explicit_modes(self):
        args = SimpleNamespace(live=False, offline=True, project_key=False)
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"HARNESS_LIVE":"1"}, clear=True), \
                patch("harness.model.PROJECT_ENV", Path(folder) / "absent"):
            configure_model(args)
            self.assertEqual(os.environ["HARNESS_LIVE"], "0")
            args.offline, args.live = False, True
            with self.assertRaisesRegex(SystemExit, "DEEPSEEK_API_KEY"):
                configure_model(args)

    def test_retail_only_skips_external_index(self):
        with patch("sys.argv", ["harness.setup", "--retail-only"]), \
                patch("experiments.tau_retail.install") as retail, \
                patch("experiments.external.install") as full, \
                patch("harness.retail_validation.audit", return_value={
                    "failures": [], "unexpected_refunds": 0, "total": 1}), patch("builtins.print"):
            setup()
            retail.assert_called_once_with(None)
            full.assert_not_called()

    def test_public_document_links(self):
        root = Path(__file__).resolve().parents[1]
        docs = list(root.glob("*.md"))
        for name in ("reports", "docs", "experiments"):
            docs.extend((root/name).rglob("*.md"))
        for path in docs:
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if "://" not in link and not link.startswith("#"):
                    with self.subTest(document=path.name, link=link):
                        self.assertTrue((path.parent / link.partition("#")[0]).is_file())
