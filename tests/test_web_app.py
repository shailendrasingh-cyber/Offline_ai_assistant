from __future__ import annotations

import json
import hashlib
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable
from unittest.mock import patch

from model_manager import ModelManager, ModelPaths
from web_app import LocalAgentWebApp
from workflow_recorder import WorkflowRecorder


class FakeModelManager(ModelManager):
    def __init__(self, root: Path) -> None:
        self.root = root

    def ensure_models(self, progress: object) -> ModelPaths:
        return ModelPaths(
            root=self.root,
            llm=self.root / "model.gguf",
            whisper=self.root / "whisper",
        )


class FakeWorkflowRecorder(WorkflowRecorder):
    def __init__(self) -> None:
        self._recording = False
        self.saved = Path("C:/offline-agent-workflows/20261207_120000/workflow.json")

    @property
    def recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        self._recording = True

    def stop_and_save(self) -> Path:
        if not self._recording:
            raise RuntimeError("No workflow recording is active.")
        self._recording = False
        return self.saved

    def list_workflows(self) -> list[Path]:
        return [self.saved] if self.saved.exists() else []


class FakeBrowserAgent:
    def answer_browser_question(
        self,
        question: str,
        title: str,
        url: str,
        page_text: str,
        on_token: object | None = None,
    ) -> str:
        return f"{question} | {title} | {url} | {page_text}"


class FakeDesktopAgent:
    def run_command(
        self,
        _command: str,
        _workflow: Path | None,
        _confirm: Callable[[str], bool],
        status: Callable[[str], None],
    ) -> None:
        status("Plan approved and ready.")


class LocalAgentWebAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.app = LocalAgentWebApp(FakeModelManager(Path(self.temp.name)), port=0)
        self.thread = threading.Thread(target=self.app.serve_forever, daemon=True)
        self.thread.start()
        deadline = time.time() + 2
        while not self.app._status()["ready"] and time.time() < deadline:
            time.sleep(0.01)

    def tearDown(self) -> None:
        self.app.stop()
        self.app.close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def test_serves_local_chat_page(self) -> None:
        with urllib.request.urlopen(self.app.url, timeout=2) as response:
            page = response.read().decode("utf-8")
        self.assertIn("Offline AI Assistant", page)
        self.assertIn("Message your assistant", page)
        self.assertIn('id="appSelect"', page)
        self.assertIn("LOCAL · CPU", page)

    def test_lists_apps_from_the_local_api(self) -> None:
        self.app._list_installed_apps = lambda: [
            {"id": "0123456789abcdef", "name": "Visual Studio Code"}
        ]
        with urllib.request.urlopen(f"{self.app.url}api/apps", timeout=2) as response:
            result = json.loads(response.read().decode("utf-8"))
        self.assertEqual(result["apps"][0]["name"], "Visual Studio Code")

    def test_lists_launchable_start_menu_application_shortcuts(self) -> None:
        menu = Path(self.temp.name) / "Start Menu"
        menu.mkdir()
        shortcut = menu / "Visual Studio Code.lnk"
        shortcut.write_bytes(b"test shortcut")
        with patch.object(LocalAgentWebApp, "_start_menu_directories", return_value=[menu]):
            apps = self.app._list_installed_apps()

        self.assertEqual(len(apps), 1)
        self.assertEqual(apps[0]["name"], "Visual Studio Code")
        self.assertEqual(
            apps[0]["id"],
            hashlib.sha256(str(shortcut.resolve()).casefold().encode("utf-8")).hexdigest()[:16],
        )

    def test_selecting_an_app_launches_only_a_catalogued_shortcut(self) -> None:
        shortcut = Path(self.temp.name) / "Google Chrome.lnk"
        shortcut.write_bytes(b"test shortcut")
        app_id = hashlib.sha256(
            str(shortcut.resolve()).casefold().encode("utf-8")
        ).hexdigest()[:16]
        target_path = Path(self.temp.name) / "Google Chrome.exe"
        self.app._installed_apps[app_id] = shortcut
        with patch.object(
            LocalAgentWebApp,
            "_focus_application_window",
            return_value=False,
        ) as focus:
            with patch.object(
                LocalAgentWebApp,
                "_shortcut_target_path",
                return_value=target_path,
            ):
                with patch("web_app.os.startfile", create=True) as startfile:
                    result = self.app._select_installed_app({"app_id": app_id})

        startfile.assert_called_once_with(str(shortcut))
        focus.assert_called_once_with("Google Chrome", target_path)
        self.assertEqual(result["selected"], "Google Chrome")
        self.assertEqual(self.app._selected_app["id"], app_id)
        self.assertEqual(self.app._selected_app_target, target_path)

    def test_rejects_cross_origin_task_requests(self) -> None:
        request = urllib.request.Request(
            f"{self.app.url}api/tasks",
            data=json.dumps({"message": "Do something", "mode": "desktop"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": "http://example.invalid",
            },
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=2)
        self.assertEqual(error.exception.code, 403)

    def test_transcribes_audio_through_the_local_api(self) -> None:
        self.app._transcribe_audio = lambda _audio, _suffix: "hello assistant"
        request = urllib.request.Request(
            f"{self.app.url}api/transcribe",
            data=b"audio sample",
            headers={
                "Content-Type": "audio/webm",
                "Origin": self.app.url.rstrip("/"),
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            result = json.loads(response.read().decode("utf-8"))
        self.assertEqual(result["text"], "hello assistant")

    def test_selected_chrome_tab_is_attached_and_can_be_detached(self) -> None:
        extension_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
        preflight = urllib.request.Request(
            f"{self.app.url}api/browser/attach",
            headers={
                "Origin": extension_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
            method="OPTIONS",
        )
        with urllib.request.urlopen(preflight, timeout=2) as response:
            self.assertEqual(response.status, 204)
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], extension_origin)

        request = urllib.request.Request(
            f"{self.app.url}api/browser/attach",
            data=json.dumps({
                "title": "Project overview",
                "url": "https://example.test/project",
                "text": "Visible page text",
            }).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": extension_origin,
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            result = json.loads(response.read().decode("utf-8"))
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], extension_origin)
        self.assertTrue(result["attached"])

        with urllib.request.urlopen(f"{self.app.url}api/browser/status", timeout=2) as response:
            status = json.loads(response.read().decode("utf-8"))
        self.assertEqual(status["attached"]["title"], "Project overview")
        self.assertNotIn("text", status["attached"])

        detach = urllib.request.Request(
            f"{self.app.url}api/browser/detach",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": extension_origin,
            },
            method="POST",
        )
        with urllib.request.urlopen(detach, timeout=2) as response:
            self.assertTrue(json.loads(response.read().decode("utf-8"))["detached"])

    def test_browser_task_requires_an_attached_tab(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Attach a Chrome tab"):
            self.app._start_task({"message": "Summarize this page", "mode": "browser"})

    def test_browser_task_uses_only_the_attached_page_context(self) -> None:
        self.app.agent = FakeBrowserAgent()
        self.app._attach_browser_page({
            "title": "Project overview",
            "url": "https://example.test/project",
            "text": "Visible page text",
        })
        task_id = self.app._start_task({
            "message": "Summarize this page",
            "mode": "browser",
        })
        deadline = time.time() + 2
        snapshot = self.app._task_snapshot(task_id, 0)
        while snapshot is not None and not snapshot["done"] and time.time() < deadline:
            time.sleep(0.01)
            snapshot = self.app._task_snapshot(task_id, 0)
        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot["done"])
        self.assertIn(
            "Summarize this page | Project overview | https://example.test/project | Visible page text",
            [event["text"] for event in snapshot["events"]],
        )

    def test_desktop_task_targets_the_selected_shortcut_executable(self) -> None:
        app_id = "0123456789abcdef"
        target = Path("C:/Program Files/AIBO8 Studio/AIBO8 Studio.exe")
        self.app.agent = FakeDesktopAgent()
        self.app._selected_app = {"id": app_id, "name": "AIBO8 Studio"}
        self.app._selected_app_target = target
        with patch.object(
            LocalAgentWebApp,
            "_focus_application_window",
            return_value=True,
        ) as focus:
            task_id = self.app._start_task({
                "message": "Describe the selected application.",
                "mode": "desktop",
                "app_id": app_id,
            })
            deadline = time.time() + 2
            snapshot = self.app._task_snapshot(task_id, 0)
            while snapshot is not None and not snapshot["done"] and time.time() < deadline:
                time.sleep(0.01)
                snapshot = self.app._task_snapshot(task_id, 0)

        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot["done"])
        focus.assert_called_with("AIBO8 Studio", target)
        self.assertTrue(any(
            "Desktop task finished" in event["text"]
            for event in snapshot["events"]
        ))

    def test_workflow_recording_routes_start_and_save(self) -> None:
        self.app._workflow_recorder = FakeWorkflowRecorder()
        start = urllib.request.Request(
            f"{self.app.url}api/workflows/start",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": self.app.url.rstrip("/")},
            method="POST",
        )
        with urllib.request.urlopen(start, timeout=2) as response:
            self.assertTrue(json.loads(response.read().decode("utf-8"))["recording"])
        self.assertTrue(self.app._workflow_recorder.recording)

        stop = urllib.request.Request(
            f"{self.app.url}api/workflows/stop",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": self.app.url.rstrip("/")},
            method="POST",
        )
        with urllib.request.urlopen(stop, timeout=2) as response:
            self.assertFalse(json.loads(response.read().decode("utf-8"))["recording"])

    def test_routines_can_be_saved_listed_and_deleted(self) -> None:
        routines_file = Path(self.temp.name) / "routines.json"
        with patch.object(LocalAgentWebApp, "_routines_file", return_value=routines_file):
            create = urllib.request.Request(
                f"{self.app.url}api/routines",
                data=json.dumps({
                    "title": "Morning Checklist",
                    "prompt": "Open Notepad and write today's priorities.",
                    "mode": "desktop",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": self.app.url.rstrip("/")},
                method="POST",
            )
            with urllib.request.urlopen(create, timeout=2) as response:
                created = json.loads(response.read().decode("utf-8"))["routine"]

            self.assertEqual(created["title"], "Morning Checklist")
            with urllib.request.urlopen(f"{self.app.url}api/routines", timeout=2) as response:
                listed = json.loads(response.read().decode("utf-8"))["routines"]
            self.assertEqual(listed[0]["id"], created["id"])

            delete = urllib.request.Request(
                f"{self.app.url}api/routines/delete",
                data=json.dumps({"id": created["id"]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": self.app.url.rstrip("/")},
                method="POST",
            )
            with urllib.request.urlopen(delete, timeout=2) as response:
                self.assertTrue(json.loads(response.read().decode("utf-8"))["deleted"])

    def test_auto_mode_routes_draft_requests_without_manual_mode_switch(self) -> None:
        class FakeDraftAgent:
            def draft_text(self, request: str, on_token: object | None = None) -> str:
                return f"Drafted: {request}"

        self.app.agent = FakeDraftAgent()
        task_id = self.app._start_task({
            "message": "Write a short thank-you note.",
            "mode": "auto",
        })
        deadline = time.time() + 2
        snapshot = self.app._task_snapshot(task_id, 0)
        while snapshot is not None and not snapshot["done"] and time.time() < deadline:
            time.sleep(0.01)
            snapshot = self.app._task_snapshot(task_id, 0)
        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot["done"])
        self.assertEqual(snapshot["resolved_mode"], "draft")
        self.assertTrue(any("Drafted: Write a short thank-you note." in e["text"] for e in snapshot["events"]))


if __name__ == "__main__":
    unittest.main()
