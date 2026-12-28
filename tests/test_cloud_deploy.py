"""Streamlit Community Cloud 部署兼容性测试：Secrets 优先级、便携路径、启动资源与配置文件。"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.generator import _configured_api_key
from src.web_search import create_search_backend, resolve_provider_name


def _make_temp_dir(prefix: str) -> Path:
    """测试临时目录放在项目 .tmp/ 下，避免污染仓库与系统临时目录权限问题。"""

    scratch = PROJECT_ROOT / ".tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    temporary = scratch / f"{prefix}{uuid.uuid4().hex[:10]}"
    temporary.mkdir(parents=False, exist_ok=False)
    return temporary


class ConfigSecretsPriorityTests(unittest.TestCase):
    def test_environment_wins_over_streamlit_secrets(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "streamlit.secrets",
                {
                    "DEEPSEEK_API_KEY": "secret-deepseek",
                    "BOCHA_API_KEY": "secret-bocha",
                },
            ):
                with patch.dict(
                    os.environ,
                    {
                        "DEEPSEEK_API_KEY": "env-deepseek",
                        "BOCHA_API_KEY": "env-bocha",
                    },
                ):
                    self.assertEqual(config.get_config_value("DEEPSEEK_API_KEY"), "env-deepseek")
                    self.assertEqual(config.get_config_value("BOCHA_API_KEY"), "env-bocha")

    def test_config_falls_back_to_st_secrets_when_environment_missing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "streamlit.secrets",
                {
                    "DEEPSEEK_API_KEY": "secret-deepseek",
                    "BOCHA_API_KEY": "secret-bocha",
                },
            ):
                self.assertEqual(config.get_config_value("DEEPSEEK_API_KEY"), "secret-deepseek")
                self.assertEqual(config.get_config_value("BOCHA_API_KEY"), "secret-bocha")
                self.assertEqual(config.get_config_value("MISSING_SETTING", "fallback"), "fallback")
                self.assertEqual(_configured_api_key(), "secret-deepseek")

    def test_local_dotenv_still_loads_into_environment_without_hardcoded_key(self) -> None:
        temp_dir = _make_temp_dir("cloud-config-")
        env_path = temp_dir / ".env"
        env_path.write_text("DEEPSEEK_API_KEY=dotenv-test-value\n", encoding="utf-8")
        try:
            with patch.dict(os.environ, {}, clear=True):
                with patch.object(config, "ENV_PATH", env_path):
                    with patch("streamlit.secrets", {}):
                        self.assertTrue(config.load_environment())
                        self.assertNotIn("DEEPSEEK_API_KEY", os.environ)
                        self.assertEqual(
                            config.get_config_value("DEEPSEEK_API_KEY"),
                            "dotenv-test-value",
                        )
                    with patch(
                        "streamlit.secrets",
                        {"DEEPSEEK_API_KEY": "secret-wins-over-dotenv"},
                    ):
                        self.assertEqual(
                            config.get_config_value("DEEPSEEK_API_KEY"),
                            "secret-wins-over-dotenv",
                        )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_secrets_support_deepseek_and_bocha_backend_without_exposing_values(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "streamlit.secrets",
                {
                    "DEEPSEEK_API_KEY": "secret-deepseek",
                    "BOCHA_API_KEY": "secret-bocha",
                },
            ):
                self.assertEqual(resolve_provider_name(), "bocha")
                backend = create_search_backend()
                self.assertEqual(backend.name, "bocha")
                self.assertEqual(backend._explicit_api_key, "secret-bocha")
        with patch.dict(os.environ, {}, clear=True):
            with patch("streamlit.secrets", {"BOCHA_API_KEY": "secret-bocha"}):
                with patch.dict(os.environ, {"BOCHA_API_KEY": "env-bocha"}):
                    self.assertEqual(create_search_backend()._explicit_api_key, "env-bocha")


class CloudStartupAndFilesTests(unittest.TestCase):
    def test_index_signature_requires_complete_index_and_images_assets(self) -> None:
        import app

        temp_dir = _make_temp_dir("cloud-assets-")
        index_dir = temp_dir / "storage" / "index"
        image_dir = temp_dir / "storage" / "images"
        image_map_path = temp_dir / "storage" / "image_map.json"
        try:
            with (
                patch.object(app, "INDEX_DIR", index_dir),
                patch.object(app, "IMAGE_DIR", image_dir),
                patch.object(app, "IMAGE_MAP_PATH", image_map_path),
            ):
                self.assertEqual(app._index_signature(), "")
                self.assertTrue(app._runtime_assets_missing())

                index_dir.mkdir(parents=True)
                for name in ("metadata.json", "chunks.json", "embeddings.joblib", "tfidf.joblib"):
                    (index_dir / name).write_text("{}", encoding="utf-8")
                image_map_path.write_text("{}", encoding="utf-8")
                self.assertTrue(app._runtime_assets_missing(), "images 目录缺失应触发重建")
                self.assertTrue(app._index_signature())

                image_dir.mkdir(parents=True)
                self.assertFalse(app._runtime_assets_missing())
                (index_dir / "chunks.json").unlink()
                self.assertEqual(app._index_signature(), "")
                self.assertTrue(app._runtime_assets_missing())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_runtime_files_do_not_contain_user_machine_paths(self) -> None:
        bad_prefixes = ("C:" + "\\Users", "C:/" + "Users", "D:" + "\\software", "Desktop" + "\\ai_course")
        runtime_files = [
            PROJECT_ROOT / "app.py",
            PROJECT_ROOT / "build_index.py",
            PROJECT_ROOT / "evaluate.py",
            PROJECT_ROOT / "requirements.txt",
            PROJECT_ROOT / ".streamlit" / "config.toml",
            *sorted((PROJECT_ROOT / "src").glob("*.py")),
        ]
        for path in runtime_files:
            text = path.read_text(encoding="utf-8")
            for prefix in bad_prefixes:
                with self.subTest(path=path.name, prefix=prefix):
                    self.assertNotIn(prefix, text)

    def test_streamlit_config_has_theme_server_and_no_local_paths(self) -> None:
        import tomllib

        config_path = PROJECT_ROOT / ".streamlit" / "config.toml"
        self.assertTrue(config_path.exists())
        text = config_path.read_text(encoding="utf-8")
        parsed = tomllib.loads(text)
        self.assertIn("theme", parsed)
        self.assertIn("server", parsed)
        self.assertFalse(parsed["server"]["headless"] is False)
        self.assertNotIn("C:" + "\\Users", text)
        self.assertNotIn("C:/" + "Users", text)

    def test_gitignore_keeps_course_data_index_and_images_but_ignores_secrets(self) -> None:
        text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        active_lines = [
            line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
        ]
        for required in (
            ".env",
            ".venv/",
            "__pycache__/",
            ".idea/",
            ".streamlit/secrets.toml",
            "data/course_books_raw/",
        ):
            self.assertIn(required, active_lines)
        self.assertNotIn("storage/", active_lines)
        self.assertNotIn("storage/index/", active_lines)
        self.assertNotIn("storage/images/", active_lines)
        self.assertNotIn("data/course_ppts/", active_lines)
        self.assertNotIn("data/course_books/", active_lines)
        self.assertIn("storage/query_log.jsonl", active_lines)

    def test_requirements_parse_and_match_installed_versions(self) -> None:
        from packaging.requirements import Requirement
        from packaging.version import Version

        requirement_lines = [
            line.strip()
            for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertGreater(len(requirement_lines), 5)
        for raw in requirement_lines:
            requirement = Requirement(raw)
            with self.subTest(requirement=raw):
                installed = importlib.metadata.version(requirement.name)
                self.assertIn(Version(installed), requirement.specifier)


if __name__ == "__main__":
    unittest.main()
