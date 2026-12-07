"""Download and locate the offline models used by the application."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests


LLM_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
LLM_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
WHISPER_REPO = "Systran/faster-whisper-tiny.en"
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
VISION_REPO = "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF"
VISION_FILES = (
    "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
    "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
)


ProgressCallback = Callable[[dict[str, object]], None]


@dataclass(frozen=True)
class ModelPaths:
    root: Path
    llm: Path
    whisper: Path
    vision: Path | None = None
    vision_projector: Path | None = None


class ModelManager:
    def __init__(self) -> None:
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            raise RuntimeError("LOCALAPPDATA is not defined; this application requires Windows.")
        self.root = Path(local_app_data) / "OfflineAIAgent"
        self.model_dir = self.root / "models"
        self.llm_path = self.model_dir / LLM_FILENAME
        self.whisper_dir = self.model_dir / "faster-whisper-tiny.en"
        self.vision_dir = self.model_dir / "qwen2.5-vl-3b-instruct"

    def ensure_models(self, progress: ProgressCallback) -> ModelPaths:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        if not self.llm_path.is_file() or self.llm_path.stat().st_size < 1_000_000:
            self._download_llm(progress)
        if not all((self.whisper_dir / name).is_file() for name in WHISPER_FILES):
            self._download_whisper(progress)
        if not all((self.vision_dir / name).is_file() for name in VISION_FILES):
            self._download_vision(progress)
        progress({"stage": "ready", "percent": 100, "message": "Offline models are ready."})
        return ModelPaths(
            self.root,
            self.llm_path,
            self.whisper_dir,
            self.vision_dir / VISION_FILES[0],
            self.vision_dir / VISION_FILES[1],
        )

    def _download_llm(self, progress: ProgressCallback) -> None:
        url = f"https://huggingface.co/{LLM_REPO}/resolve/main/{LLM_FILENAME}?download=true"
        partial_path = self.llm_path.with_suffix(self.llm_path.suffix + ".part")
        progress({"stage": "llm", "percent": 0, "message": "Downloading the Qwen GGUF model..."})
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", "0"))
                downloaded = 0
                with partial_path.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        output.write(chunk)
                        downloaded += len(chunk)
                        percent = min(99, int(downloaded * 100 / total)) if total else 0
                        progress({
                            "stage": "llm",
                            "percent": percent,
                            "downloaded_bytes": downloaded,
                            "total_bytes": total,
                            "message": f"Downloading Qwen GGUF ({downloaded // (1024 * 1024)} MB)...",
                        })
            if partial_path.stat().st_size < 1_000_000:
                raise RuntimeError("The downloaded GGUF file is unexpectedly small.")
            if total and partial_path.stat().st_size != total:
                raise RuntimeError("The downloaded GGUF file does not match the advertised size.")
            partial_path.replace(self.llm_path)
        except (requests.RequestException, OSError, RuntimeError):
            partial_path.unlink(missing_ok=True)
            raise

    def _download_whisper(self, progress: ProgressCallback) -> None:
        self.whisper_dir.mkdir(parents=True, exist_ok=True)
        progress({"stage": "whisper", "percent": 0, "message": "Downloading the offline speech model..."})
        try:
            with requests.get(
                f"https://huggingface.co/api/models/{WHISPER_REPO}/tree/main?recursive=false",
                timeout=(20, 30),
            ) as response:
                response.raise_for_status()
                manifest = response.json()
            if not isinstance(manifest, list):
                raise RuntimeError("The speech-model repository returned an invalid file listing.")
            sizes = {
                item.get("path"): item.get("size")
                for item in manifest
                if isinstance(item, dict)
            }
            if any(not isinstance(sizes.get(name), int) for name in WHISPER_FILES):
                raise RuntimeError("The speech-model repository is missing required model files.")
            total_bytes = sum(sizes[name] for name in WHISPER_FILES)
            if total_bytes <= 0:
                raise RuntimeError("The speech-model repository reported invalid file sizes.")
            completed_bytes = sum(
                sizes[name]
                for name in WHISPER_FILES
                if (self.whisper_dir / name).is_file()
                and (self.whisper_dir / name).stat().st_size == sizes[name]
            )
            for name in WHISPER_FILES:
                destination = self.whisper_dir / name
                expected_size = sizes[name]
                if destination.is_file() and destination.stat().st_size == expected_size:
                    continue
                partial_path = destination.with_suffix(destination.suffix + ".part")
                downloaded = 0
                url = f"https://huggingface.co/{WHISPER_REPO}/resolve/main/{name}?download=true"
                with requests.get(url, stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with partial_path.open("wb") as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            output.write(chunk)
                            downloaded += len(chunk)
                            percent = min(
                                99,
                                int((completed_bytes + downloaded) * 100 / total_bytes),
                            )
                            progress({
                                "stage": "whisper",
                                "percent": percent,
                                "downloaded_bytes": completed_bytes + downloaded,
                                "total_bytes": total_bytes,
                                "message": (
                                    "Downloading offline speech model "
                                    f"({(completed_bytes + downloaded) // (1024 * 1024)} MB)..."
                                ),
                            })
                if downloaded != expected_size:
                    partial_path.unlink(missing_ok=True)
                    raise RuntimeError(f"The downloaded speech-model file '{name}' has an invalid size.")
                partial_path.replace(destination)
                completed_bytes += downloaded
        except (requests.RequestException, OSError, ValueError, RuntimeError, json.JSONDecodeError):
            for partial_path in self.whisper_dir.glob("*.part"):
                partial_path.unlink(missing_ok=True)
            raise
        if not (self.whisper_dir / "model.bin").is_file():
            raise RuntimeError("The speech-model download completed without model.bin.")

    def _download_vision(self, progress: ProgressCallback) -> None:
        self.vision_dir.mkdir(parents=True, exist_ok=True)
        progress({
            "stage": "vision",
            "percent": 0,
            "message": "Checking the local screen-understanding model (about 2.8 GB)...",
        })
        try:
            with requests.get(
                f"https://huggingface.co/api/models/{VISION_REPO}/tree/main?recursive=false",
                timeout=(20, 30),
            ) as response:
                response.raise_for_status()
                manifest = response.json()
            if not isinstance(manifest, list):
                raise RuntimeError("The vision-model repository returned an invalid file listing.")
            sizes = {
                item.get("path"): item.get("size")
                for item in manifest
                if isinstance(item, dict)
            }
            if any(not isinstance(sizes.get(name), int) for name in VISION_FILES):
                raise RuntimeError("The vision-model repository is missing required model files.")
            total_bytes = sum(sizes[name] for name in VISION_FILES)
            if total_bytes <= 0:
                raise RuntimeError("The vision-model repository reported invalid file sizes.")
            completed_bytes = sum(
                sizes[name]
                for name in VISION_FILES
                if (self.vision_dir / name).is_file()
                and (self.vision_dir / name).stat().st_size == sizes[name]
            )
            for name in VISION_FILES:
                destination = self.vision_dir / name
                expected_size = sizes[name]
                if destination.is_file() and destination.stat().st_size == expected_size:
                    continue
                partial_path = destination.with_suffix(destination.suffix + ".part")
                downloaded = 0
                url = f"https://huggingface.co/{VISION_REPO}/resolve/main/{name}?download=true"
                with requests.get(url, stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with partial_path.open("wb") as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            output.write(chunk)
                            downloaded += len(chunk)
                            progress({
                                "stage": "vision",
                                "percent": min(
                                    99,
                                    int((completed_bytes + downloaded) * 100 / total_bytes),
                                ),
                                "downloaded_bytes": completed_bytes + downloaded,
                                "total_bytes": total_bytes,
                                "message": (
                                    "Downloading local screen-understanding model "
                                    f"({(completed_bytes + downloaded) // (1024 * 1024)} MB)..."
                                ),
                            })
                if downloaded != expected_size:
                    partial_path.unlink(missing_ok=True)
                    raise RuntimeError(f"The vision-model file '{name}' has an invalid size.")
                partial_path.replace(destination)
                completed_bytes += downloaded
        except (requests.RequestException, OSError, ValueError, RuntimeError, json.JSONDecodeError):
            for partial_path in self.vision_dir.glob("*.part"):
                partial_path.unlink(missing_ok=True)
            raise
