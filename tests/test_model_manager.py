from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_manager import ModelManager, VISION_FILES


class FakeResponse:
    def __init__(self, *, manifest: list[dict[str, object]] | None = None, data: bytes = b"") -> None:
        self.manifest = manifest
        self.data = data

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def json(self) -> list[dict[str, object]]:
        if self.manifest is None:
            raise RuntimeError("No manifest was provided.")
        return self.manifest

    def iter_content(self, chunk_size: int) -> list[bytes]:
        self.assert_chunk_size(chunk_size)
        return [self.data]

    @staticmethod
    def assert_chunk_size(chunk_size: int) -> None:
        if chunk_size <= 0:
            raise AssertionError("Chunk size must be positive.")


class ModelManagerVisionTests(unittest.TestCase):
    def test_downloads_both_local_vision_assets_and_reports_progress(self) -> None:
        assets = {VISION_FILES[0]: b"vision-model", VISION_FILES[1]: b"projector"}
        manifest = [{"path": name, "size": len(data)} for name, data in assets.items()]
        responses = [
            FakeResponse(manifest=manifest),
            *(FakeResponse(data=data) for data in assets.values()),
        ]
        progress: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as directory:
            manager = ModelManager.__new__(ModelManager)
            manager.vision_dir = Path(directory) / "vision"
            with patch("model_manager.requests.get", side_effect=responses):
                manager._download_vision(progress.append)

            for name, data in assets.items():
                self.assertEqual((manager.vision_dir / name).read_bytes(), data)
        self.assertTrue(any(detail.get("stage") == "vision" for detail in progress))

    def test_rejects_a_vision_asset_with_an_unexpected_size(self) -> None:
        manifest = [{"path": name, "size": 20} for name in VISION_FILES]
        responses = [
            FakeResponse(manifest=manifest),
            FakeResponse(data=b"short"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            manager = ModelManager.__new__(ModelManager)
            manager.vision_dir = Path(directory) / "vision"
            with patch("model_manager.requests.get", side_effect=responses):
                with self.assertRaisesRegex(RuntimeError, "invalid size"):
                    manager._download_vision(lambda _detail: None)

            self.assertFalse(list(manager.vision_dir.glob("*.part")))


if __name__ == "__main__":
    unittest.main()
