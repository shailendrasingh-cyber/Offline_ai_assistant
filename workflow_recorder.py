"""Capture user interactions as local JSON workflows with small screenshots."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import mss
import pyautogui
from PIL import Image
from pynput import keyboard, mouse


MAX_WORKFLOW_EVENTS = 200
MAX_WORKFLOW_SECONDS = 600


class WorkflowRecorder:
    def __init__(self, on_error: Callable[[str], None] | None = None) -> None:
        local_app_data = os.environ.get("LOCALAPPDATA")
        if not local_app_data:
            raise RuntimeError("LOCALAPPDATA is not defined; workflow storage requires Windows.")
        self.workflows_dir = Path(local_app_data) / "OfflineAIAgent" / "workflows"
        self.workflows_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._events: list[dict[str, Any]] = []
        self._sequence = 0
        self._directory: Path | None = None
        self._recording = False
        self._started_at: float | None = None
        self._limit_notified = False
        self._keyboard_listener: keyboard.Listener | None = None
        self._mouse_listener: mouse.Listener | None = None
        self._pressed: set[object] = set()
        self._screenshot_lock = threading.Lock()
        self._on_error = on_error or (lambda message: None)

    @property
    def recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def events_recorded(self) -> int:
        with self._lock:
            return len(self._events)

    def start(self) -> None:
        with self._lock:
            if self._recording:
                raise RuntimeError("A workflow is already being recorded.")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._directory = self.workflows_dir / timestamp
            self._directory.mkdir(parents=True, exist_ok=False)
            (self._directory / "screenshots").mkdir()
            self._events = []
            self._sequence = 0
            self._pressed.clear()
            self._started_at = time.monotonic()
            self._limit_notified = False
            self._recording = True
            self._keyboard_listener = keyboard.Listener(
                on_press=self._on_key_press,
                on_release=self._on_key_release,
            )
            self._mouse_listener = mouse.Listener(on_click=self._on_click)
            try:
                self._keyboard_listener.start()
                self._mouse_listener.start()
            except (OSError, RuntimeError):
                self._recording = False
                self._keyboard_listener.stop()
                self._mouse_listener.stop()
                self._keyboard_listener = None
                self._mouse_listener = None
                raise

    def _next_step(self) -> tuple[int, Path] | None:
        with self._lock:
            if not self._recording or self._directory is None:
                return None
            elapsed = time.monotonic() - (self._started_at or time.monotonic())
            if (
                self._sequence >= MAX_WORKFLOW_EVENTS
                or elapsed >= MAX_WORKFLOW_SECONDS
            ):
                if not self._limit_notified:
                    self._limit_notified = True
                    self._on_error(
                        "Workflow recording reached its limit. Stop and save the recording."
                    )
                return None
            self._sequence += 1
            return self._sequence, self._directory

    def _capture_screenshot(self, sequence: int, directory: Path, x: int, y: int) -> str | None:
        path = directory / "screenshots" / f"step_{sequence:04d}.png"
        try:
            with self._screenshot_lock, mss.mss() as screen:
                monitor = screen.monitors[0]
                width, height = 640, 360
                left = max(monitor["left"], min(x - width // 2, monitor["left"] + monitor["width"] - width))
                top = max(monitor["top"], min(y - height // 2, monitor["top"] + monitor["height"] - height))
                crop_width = min(width, monitor["width"])
                crop_height = min(height, monitor["height"])
                shot = screen.grab({
                    "left": left,
                    "top": top,
                    "width": crop_width,
                    "height": crop_height,
                })
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                image.thumbnail((320, 180), Image.Resampling.LANCZOS)
                image.save(path, format="PNG", optimize=True)
        except (OSError, ValueError, mss.exception.ScreenShotError) as exc:
            self._on_error(f"Could not capture a workflow screenshot: {exc}")
            return None
        return str(path.relative_to(directory))

    def _append_event(
        self,
        event_type: str,
        details: dict[str, Any],
        x: int,
        y: int,
        capture_screenshot: bool = True,
    ) -> None:
        step = self._next_step()
        if step is None:
            return
        sequence, directory = step
        screenshot = (
            self._capture_screenshot(sequence, directory, x, y)
            if capture_screenshot
            else None
        )
        event: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            **details,
        }
        if screenshot:
            event["screenshot"] = screenshot
        with self._lock:
            if self._recording:
                self._events.append(event)

    def _on_click(self, x: int, y: int, button: mouse.Button, pressed: bool) -> None:
        if pressed:
            self._append_event(
                "click",
                {"x": int(x), "y": int(y), "button": button.name},
                int(x),
                int(y),
            )

    def _on_key_press(self, key: object) -> None:
        with self._lock:
            if not self._recording or key in self._pressed:
                return
            self._pressed.add(key)
        if isinstance(key, keyboard.KeyCode):
            key_value = key.char
            if not key_value:
                return
            key_value = key_value[:16]
        else:
            key_value = str(key).replace("Key.", "")
        try:
            x, y = pyautogui.position()
        except OSError as exc:
            self._on_error(f"Could not read the pointer position: {exc}")
            x, y = 0, 0
        self._append_event(
            "key_press",
            {"key": key_value},
            int(x),
            int(y),
            capture_screenshot=False,
        )

    def _on_key_release(self, key: object) -> None:
        with self._lock:
            self._pressed.discard(key)

    def stop_and_save(self) -> Path:
        with self._lock:
            if not self._recording or self._directory is None:
                raise RuntimeError("No workflow recording is active.")
            self._recording = False
            directory = self._directory
            events = list(self._events)
            keyboard_listener = self._keyboard_listener
            mouse_listener = self._mouse_listener
            self._keyboard_listener = None
            self._mouse_listener = None
        if keyboard_listener is not None:
            keyboard_listener.stop()
        if mouse_listener is not None:
            mouse_listener.stop()
        path = directory / "workflow.json"
        temporary_path = path.with_suffix(".json.tmp")
        payload = {
            "version": 1,
            "name": f"Routine {datetime.now().strftime('%b %d, %I:%M %p')}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "events": events,
        }
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
        temporary_path.replace(path)
        return path

    def list_workflows(self) -> list[Path]:
        return sorted(
            self.workflows_dir.glob("*/workflow.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

    def list_workflow_details(self) -> list[dict[str, Any]]:
        details: list[dict[str, Any]] = []
        for path in self.list_workflows():
            folder_id = path.parent.name
            label = folder_id
            event_count = 0
            created_at = ""
            try:
                with path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if isinstance(data, dict):
                    if isinstance(data.get("name"), str) and data["name"].strip():
                        label = data["name"].strip()
                    if isinstance(data.get("events"), list):
                        event_count = len(data["events"])
                    if isinstance(data.get("created_at"), str):
                        created_at = data["created_at"]
            except (OSError, json.JSONDecodeError):
                pass
            details.append({
                "id": folder_id,
                "name": folder_id,
                "label": label,
                "event_count": event_count,
                "created_at": created_at,
            })
        return details

    def rename_workflow(self, folder_id: str, new_name: str) -> dict[str, Any]:
        clean = new_name.strip()
        if not clean or len(clean) > 80:
            raise ValueError("Enter a routine name between 1 and 80 characters.")
        path = (self.workflows_dir / folder_id / "workflow.json").resolve()
        if not path.is_relative_to(self.workflows_dir.resolve()) or not path.is_file():
            raise ValueError("That recorded routine could not be found.")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise RuntimeError("The selected workflow has an invalid format.")
        data["name"] = clean
        temp = path.with_suffix(".json.tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        temp.replace(path)
        return {"id": folder_id, "label": clean}

    def delete_workflow(self, folder_id: str) -> None:
        import shutil

        folder = (self.workflows_dir / folder_id).resolve()
        if not folder.is_relative_to(self.workflows_dir.resolve()) or not folder.is_dir():
            raise ValueError("That recorded routine could not be found.")
        shutil.rmtree(folder)
