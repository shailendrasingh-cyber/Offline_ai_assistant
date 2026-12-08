"""Local browser interface for the offline desktop assistant."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from agent_core import AgentCore, classify_user_intent
from model_manager import ModelManager, ModelPaths
from workflow_recorder import WorkflowRecorder


MAX_REQUEST_BYTES = 16_000
MAX_AUDIO_BYTES = 12_000_000
MAX_BROWSER_REQUEST_BYTES = 100_000
MAX_BROWSER_TEXT_CHARS = 20_000
MAX_TASK_EVENTS = 120
DEFAULT_WEB_PORT = 8765
EXTENSION_ORIGIN = re.compile(r"^chrome-extension://[a-p]{32}$")

BUILTIN_WINDOWS_APPS: dict[str, tuple[str, str]] = {
    "notepad": ("Notepad", "notepad.exe"),
    "calculator": ("Calculator", "calc.exe"),
    "calc": ("Calculator", "calc.exe"),
    "paint": ("Paint", "mspaint.exe"),
    "mspaint": ("Paint", "mspaint.exe"),
    "file explorer": ("File Explorer", "explorer.exe"),
    "explorer": ("File Explorer", "explorer.exe"),
    "wordpad": ("WordPad", "write.exe"),
    "settings": ("Settings", "ms-settings:"),
    "microsoft edge": ("Microsoft Edge", "msedge"),
    "edge": ("Microsoft Edge", "msedge"),
    "google chrome": ("Google Chrome", "chrome"),
    "chrome": ("Google Chrome", "chrome"),
}

DEFAULT_STARTER_ROUTINES: list[dict[str, Any]] = [
    {
        "id": "starter-email",
        "title": "Write a polite email",
        "description": "Draft a clear message you can copy or type into any app.",
        "mode": "draft",
        "prompt": "Write a polite, clear email asking to reschedule our meeting to tomorrow afternoon.",
        "builtin": True,
    },
    {
        "id": "starter-notepad",
        "title": "Open Notepad & take notes",
        "description": "Launches Notepad and writes a clean checklist on your screen.",
        "mode": "desktop",
        "prompt": "Open Notepad and type a clean Today's To-Do List with 3 items: Check emails, Review documents, Call team.",
        "builtin": True,
    },
    {
        "id": "starter-calculator",
        "title": "Use Windows Calculator",
        "description": "Opens Calculator and performs a quick calculation on screen.",
        "mode": "desktop",
        "prompt": "Open Calculator and calculate 245 * 18.",
        "builtin": True,
    },
    {
        "id": "starter-folder",
        "title": "Summarize a folder",
        "description": "Reads your chosen folder and creates a plain-English overview.",
        "mode": "workspace",
        "prompt": "Review the files in this folder and create a simple README.md explaining what each file is for.",
        "builtin": True,
    },
    {
        "id": "starter-webpage",
        "title": "Summarize my Chrome tab",
        "description": "Pulls out the key points from a Chrome webpage you share.",
        "mode": "browser",
        "prompt": "Summarize this webpage in simple bullet points and highlight anything important.",
        "builtin": True,
    },
]


class LocalAgentWebApp:
    def __init__(self, model_manager: ModelManager, port: int = DEFAULT_WEB_PORT) -> None:
        self.model_manager = model_manager
        self.agent: AgentCore | None = None
        self.model_paths: ModelPaths | None = None
        self._workflow_recorder: WorkflowRecorder | None = None
        self._workflow_error: str | None = None
        self._attached_browser_page: dict[str, Any] | None = None
        self._installed_apps: dict[str, Path] = {}
        self._selected_app: dict[str, str] | None = None
        self._selected_app_target: Path | None = None
        self._whisper_model: Any = None
        self._whisper_lock = threading.Lock()
        self._model_status = "Preparing your private AI assistant..."
        self._model_progress = 0.0
        self._model_error: str | None = None
        self._loading = True
        self._state_lock = threading.RLock()
        self._task_lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._active_task: str | None = None
        self._conversation_history: list[tuple[str, str]] = []
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="web-agent")
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._handler_class())
        self._server.daemon_threads = True
        host, port = self._server.server_address
        self.url = f"http://{host}:{port}/"
        self._executor.submit(self._load_models)

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _valid_host(self) -> bool:
                host_header = self.headers.get("Host", "").split(":", 1)[0].strip("[]")
                return host_header in {"127.0.0.1", "localhost"}

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                origin = self.headers.get("Origin", "")
                if (
                    urlparse(self.path).path.startswith("/api/browser/")
                    and EXTENSION_ORIGIN.fullmatch(origin)
                ):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                if content_type.startswith("text/html"):
                    self.send_header(
                        "Content-Security-Policy",
                        "default-src 'self'; img-src 'self' data:; "
                        "style-src 'self' 'unsafe-inline'; "
                        "script-src 'self' 'unsafe-inline'; connect-src 'self';",
                    )
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: int, data: dict[str, Any]) -> None:
                self._send(
                    status,
                    json.dumps(data, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )

            def _read_json(self, max_bytes: int = MAX_REQUEST_BYTES) -> dict[str, Any]:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Requests must use application/json.")
                length_text = self.headers.get("Content-Length", "")
                if not length_text.isdigit():
                    raise ValueError("A valid Content-Length header is required.")
                length = int(length_text)
                if length > max_bytes:
                    raise ValueError("The request is too large.")
                body = self.rfile.read(length)
                data = json.loads(body.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("The request body must be a JSON object.")
                return data

            def do_OPTIONS(self) -> None:
                origin = self.headers.get("Origin", "")
                route = urlparse(self.path).path
                if (
                    not self._valid_host()
                    or not route.startswith("/api/browser/")
                    or not EXTENSION_ORIGIN.fullmatch(origin)
                ):
                    self._json(403, {"error": "Cross-origin requests are not allowed."})
                    return
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "300")
                self.send_header("Vary", "Origin")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _read_audio(self) -> tuple[bytes, str]:
                content_type = self.headers.get_content_type()
                if content_type not in {"audio/webm", "audio/ogg", "audio/wav"}:
                    raise ValueError("Record audio using a supported browser format.")
                length_text = self.headers.get("Content-Length", "")
                if not length_text.isdigit():
                    raise ValueError("A valid audio length is required.")
                length = int(length_text)
                if not 0 < length <= MAX_AUDIO_BYTES:
                    raise ValueError("Audio must be shorter than one minute.")
                suffix = {
                    "audio/webm": ".webm",
                    "audio/ogg": ".ogg",
                    "audio/wav": ".wav",
                }[content_type]
                return self.rfile.read(length), suffix

            def do_GET(self) -> None:
                if not self._valid_host():
                    self._json(403, {"error": "Invalid local host."})
                    return
                route = urlparse(self.path).path
                if route == "/":
                    page = app._read_frontend()
                    if page is None:
                        self._json(500, {"error": "The local chat interface is unavailable."})
                    else:
                        self._send(200, page, "text/html; charset=utf-8")
                    return
                if route == "/api/status":
                    self._json(200, app._status())
                    return
                if route == "/api/apps":
                    with app._state_lock:
                        selected_app = dict(app._selected_app) if app._selected_app else None
                    self._json(
                        200,
                        {"apps": app._list_installed_apps(), "selected_app": selected_app},
                    )
                    return
                if route == "/api/browser/status":
                    self._json(200, app._browser_status())
                    return
                if route == "/api/workflows":
                    self._json(200, app._workflow_status())
                    return
                if route == "/api/routines":
                    self._json(200, {"routines": app._list_routines()})
                    return
                if route.startswith("/api/tasks/"):
                    task_id = route.rsplit("/", 1)[-1]
                    query = urlparse(self.path).query
                    after = 0
                    for part in query.split("&"):
                        if part.startswith("after=") and part[6:].isdigit():
                            after = int(part[6:])
                    task = app._task_snapshot(task_id, after)
                    if task is None:
                        self._json(404, {"error": "Task not found."})
                    else:
                        self._json(200, task)
                    return
                self._json(404, {"error": "Not found."})

            def do_POST(self) -> None:
                if not self._valid_host():
                    self._json(403, {"error": "Invalid local host."})
                    return
                origin = self.headers.get("Origin")
                route = urlparse(self.path).path
                extension_route = route in {"/api/browser/attach", "/api/browser/detach"}
                if origin and origin != app.url.rstrip("/") and not (
                    extension_route and EXTENSION_ORIGIN.fullmatch(origin)
                ):
                    self._json(403, {"error": "Cross-origin requests are not allowed."})
                    return
                try:
                    if route == "/api/transcribe":
                        audio, suffix = self._read_audio()
                        transcript = app._transcribe_audio(audio, suffix)
                        self._json(200, {"text": transcript})
                        return
                    if route == "/api/apps/select":
                        result = app._select_installed_app(self._read_json())
                        self._json(200, result)
                        return
                    if route == "/api/folders/browse":
                        self._read_json()
                        selected = app._browse_folder()
                        self._json(200, {"path": selected, "cancelled": selected is None})
                        return
                    if route == "/api/draft/insert":
                        result = app._insert_draft_text(self._read_json())
                        self._json(200, result)
                        return
                    if route == "/api/speak":
                        data = self._read_json()
                        text = data.get("text", "")
                        if isinstance(text, str) and text.strip():
                            app._speak_async(text.strip()[:600])
                        self._json(200, {"speaking": True})
                        return
                    if route == "/api/browser/attach":
                        page = app._attach_browser_page(
                            self._read_json(MAX_BROWSER_REQUEST_BYTES)
                        )
                        self._json(200, page)
                        return
                    if route == "/api/browser/detach":
                        self._read_json()
                        app._detach_browser_page()
                        self._json(200, {"detached": True})
                        return
                    if route == "/api/workflows/start":
                        self._read_json()
                        app._start_workflow()
                        self._json(200, {"recording": True})
                        return
                    if route == "/api/workflows/stop":
                        data = self._read_json()
                        path = app._stop_workflow(data.get("name"))
                        self._json(200, {"recording": False, "name": path.parent.name})
                        return
                    if route == "/api/workflows/rename":
                        result = app._rename_workflow(self._read_json())
                        self._json(200, result)
                        return
                    if route == "/api/workflows/delete":
                        app._delete_workflow(self._read_json())
                        self._json(200, {"deleted": True})
                        return
                    if route == "/api/routines":
                        routine = app._save_routine(self._read_json())
                        self._json(200, {"routine": routine})
                        return
                    if route == "/api/routines/delete":
                        app._delete_routine(self._read_json())
                        self._json(200, {"deleted": True})
                        return
                    data = self._read_json()
                    if route == "/api/tasks":
                        task_id = app._start_task(data)
                        self._json(202, {"task_id": task_id})
                    elif route == "/api/retry":
                        app._retry_models()
                        self._json(202, {"retrying": True})
                    elif route == "/api/approve":
                        approved = app._answer_approval(data)
                        self._json(200, {"approved": approved})
                    elif route == "/api/tasks/cancel":
                        cancelled = app._cancel_active_task()
                        self._json(200, {"cancelled": cancelled})
                    elif route == "/api/conversation/clear":
                        app._clear_conversation()
                        self._json(200, {"cleared": True})
                    elif route == "/api/shutdown":
                        self._json(200, {"stopping": True})
                        threading.Thread(target=app.stop, daemon=True).start()
                    else:
                        self._json(404, {"error": "Not found."})
                except json.JSONDecodeError:
                    self._json(400, {"error": "Invalid JSON request."})
                except ValueError as exc:
                    self._json(400, {"error": str(exc)})
                except RuntimeError as exc:
                    self._json(409, {"error": str(exc)})
                except Exception as exc:
                    self._json(500, {"error": str(exc)})

        return Handler

    def _read_frontend(self) -> bytes | None:
        if getattr(sys, "frozen", False):
            base = Path(sys._MEIPASS)
        else:
            base = Path(__file__).resolve().parent
        try:
            return (base / "web_ui" / "index.html").read_bytes()
        except OSError:
            return None

    def _status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "ready": self.agent is not None,
                "status": self._model_status,
                "progress": self._model_progress,
                "error": self._model_error,
                "browser": self._browser_summary(),
                "selected_app": self._selected_app,
            }

    @staticmethod
    def _routines_file() -> Path:
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "OfflineAIAgent"
        root.mkdir(parents=True, exist_ok=True)
        return root / "routines.json"

    def _load_custom_routines(self) -> list[dict[str, Any]]:
        path = self._routines_file()
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        valid: list[dict[str, Any]] = []
        for item in data:
            if (
                isinstance(item, dict)
                and isinstance(item.get("id"), str)
                and isinstance(item.get("title"), str)
                and isinstance(item.get("prompt"), str)
            ):
                valid.append({
                    "id": item["id"],
                    "title": item["title"][:60],
                    "description": str(item.get("description", "Your saved quick task"))[:140],
                    "mode": item.get("mode") if item.get("mode") in {"auto", "desktop", "workspace", "draft", "browser"} else "auto",
                    "prompt": item["prompt"][:2_000],
                    "builtin": False,
                })
        return valid

    def _save_custom_routines(self, routines: list[dict[str, Any]]) -> None:
        path = self._routines_file()
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(routines, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def _list_routines(self) -> list[dict[str, Any]]:
        return self._load_custom_routines() + DEFAULT_STARTER_ROUTINES

    def _save_routine(self, data: dict[str, Any]) -> dict[str, Any]:
        title = data.get("title")
        prompt = data.get("prompt")
        mode = data.get("mode", "auto")
        if not isinstance(title, str) or not title.strip() or len(title.strip()) > 60:
            raise ValueError("Enter a short name (1–60 characters) for your quick task.")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.strip()) > 2_000:
            raise ValueError("Enter task instructions (1–2,000 characters).")
        if mode not in {"auto", "desktop", "workspace", "draft", "browser"}:
            mode = "auto"
        routine = {
            "id": f"custom-{uuid.uuid4().hex[:10]}",
            "title": title.strip(),
            "description": str(data.get("description") or "Saved quick task")[:140],
            "mode": mode,
            "prompt": prompt.strip(),
            "builtin": False,
        }
        with self._state_lock:
            routines = self._load_custom_routines()
            routines.insert(0, routine)
            self._save_custom_routines(routines[:30])
        return routine

    def _delete_routine(self, data: dict[str, Any]) -> None:
        routine_id = data.get("id")
        if not isinstance(routine_id, str) or not routine_id.strip():
            raise ValueError("Choose a saved task to delete.")
        with self._state_lock:
            routines = self._load_custom_routines()
            updated = [item for item in routines if item["id"] != routine_id]
            if len(updated) == len(routines):
                raise ValueError("That saved task could not be found.")
            self._save_custom_routines(updated)

    @staticmethod
    def _browse_folder() -> str | None:
        if sys.platform != "win32":
            return None
        script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; "
            "$f.TopMost = $true; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$d.Description = 'Choose a folder for your assistant'; "
            "$d.UseDescriptionForTitle = $true; "
            "if ($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK) "
            "{ Write-Output $d.SelectedPath }; "
            "$f.Dispose()"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            creationflags=creationflags,
        )
        selected = completed.stdout.strip()
        return selected or None

    def _insert_draft_text(self, data: dict[str, Any]) -> dict[str, Any]:
        text = data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 4_000:
            raise ValueError("Nothing to insert.")
        with self._state_lock:
            selected = dict(self._selected_app) if self._selected_app else None
            target = self._selected_app_target
        if selected is not None:
            focused = self._focus_selected_app(selected["name"], target)
            if not focused:
                raise RuntimeError(
                    f"Could not bring {selected['name']} to the front. Click inside it and try again."
                )
            time.sleep(0.25)
        else:
            # Give the user 2.5 seconds to click into the window where they want the text typed.
            time.sleep(2.5)
        from voice_engine import VoiceEngine

        VoiceEngine.paste_text(text)
        return {
            "inserted": True,
            "message": f"Typed into {selected['name']}." if selected else "Typed into your active window.",
        }

    def _speak_async(self, text: str) -> None:
        def _worker() -> None:
            try:
                from voice_engine import VoiceEngine

                VoiceEngine.speak(text)
            except Exception:
                return

        self._executor.submit(_worker)

    @staticmethod
    def _start_menu_directories() -> list[Path]:
        directories: list[Path] = []
        app_data = os.environ.get("APPDATA")
        program_data = os.environ.get("PROGRAMDATA")
        if app_data:
            directories.append(
                Path(app_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            )
        if program_data:
            directories.append(
                Path(program_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            )
        return directories

    def _list_installed_apps(self) -> list[dict[str, str]]:
        catalog: dict[str, Path] = {}
        for directory in self._start_menu_directories():
            if not directory.is_dir():
                continue
            for shortcut in directory.rglob("*.lnk"):
                if shortcut.is_symlink() or any(
                    part.startswith(".") for part in shortcut.relative_to(directory).parts
                ):
                    continue
                name = shortcut.stem.strip()
                if not name or re.search(r"\b(uninstall|uninstaller|readme)\b", name, re.I):
                    continue
                app_id = hashlib.sha256(
                    str(shortcut.resolve()).casefold().encode("utf-8")
                ).hexdigest()[:16]
                catalog[app_id] = shortcut
        with self._state_lock:
            self._installed_apps = catalog
        apps = [
            {"id": app_id, "name": path.stem}
            for app_id, path in catalog.items()
        ]
        apps.sort(key=lambda item: item["name"].casefold())
        return apps[:200]

    def _select_installed_app(self, data: dict[str, Any]) -> dict[str, str]:
        app_id = data.get("app_id")
        if app_id == "":
            with self._state_lock:
                self._selected_app = None
                self._selected_app_target = None
            return {"selected": "", "launched": "false", "focused": "false", "message": "App selection cleared."}
        if not isinstance(app_id, str) or not re.fullmatch(r"[a-f0-9]{16}", app_id):
            raise ValueError("Choose an application from the list.")
        with self._state_lock:
            shortcut = self._installed_apps.get(app_id)
        if shortcut is None or not shortcut.is_file():
            raise ValueError("That application is no longer available. Refresh the list.")

        target_path = self._shortcut_target_path(shortcut)
        focused = self._focus_application_window(shortcut.stem, target_path)
        launched = False
        if not focused:
            try:
                os.startfile(str(shortcut))
            except OSError as exc:
                raise RuntimeError(f"Could not launch {shortcut.stem}: {exc}") from exc
            launched = True
        selected = {"id": app_id, "name": shortcut.stem}
        with self._state_lock:
            self._selected_app = selected
            self._selected_app_target = target_path
        return {
            "selected": shortcut.stem,
            "launched": str(launched).lower(),
            "focused": str(focused).lower(),
            "message": (
                f"{'Opened' if launched else 'Switched to'} {shortcut.stem}. "
                "Tell me what you want to do in it!"
            ),
        }

    def _launch_app_by_name(self, app_name: str) -> str | None:
        query = app_name.strip().casefold()
        if not query:
            return None
        with self._state_lock:
            catalog = dict(self._installed_apps)
        if not catalog:
            self._list_installed_apps()
            with self._state_lock:
                catalog = dict(self._installed_apps)

        # Match Start Menu apps (exact first, then substring)
        matched_id: str | None = None
        for app_id, shortcut in catalog.items():
            if shortcut.stem.strip().casefold() == query:
                matched_id = app_id
                break
        if matched_id is None:
            for app_id, shortcut in catalog.items():
                if query in shortcut.stem.strip().casefold():
                    matched_id = app_id
                    break
        if matched_id is not None:
            result = self._select_installed_app({"app_id": matched_id})
            return result["message"]

        # Match common built-in Windows apps
        builtin = BUILTIN_WINDOWS_APPS.get(query)
        if builtin is None:
            for key, value in BUILTIN_WINDOWS_APPS.items():
                if key in query:
                    builtin = value
                    break
        if builtin is not None:
            display_name, command = builtin
            if not self._focus_application_window(display_name, None):
                try:
                    os.startfile(command)
                except OSError as exc:
                    raise RuntimeError(f"Could not open {display_name}: {exc}") from exc
                time.sleep(0.9)
                self._focus_selected_app(display_name, None)
            return f"Opened {display_name}."
        return None

    def _maybe_prepare_app_from_prompt(self, message: str) -> str | None:
        match = re.search(
            r"\b(?:open|launch|start|switch to|in)\s+(notepad|calculator|calc|paint|file explorer|explorer|google chrome|chrome|microsoft edge|edge|word|excel|wordpad)\b",
            message,
            re.IGNORECASE,
        )
        if not match:
            return None
        return self._launch_app_by_name(match.group(1))

    @staticmethod
    def _shortcut_target_path(shortcut: Path) -> Path | None:
        try:
            import pywintypes
            from win32com.client import Dispatch
        except ImportError as exc:
            raise RuntimeError(
                "Windows shortcut inspection is unavailable. Reinstall the app's Windows dependencies."
            ) from exc
        try:
            shell = Dispatch("WScript.Shell")
            target = shell.CreateShortcut(str(shortcut)).TargetPath
        except pywintypes.com_error:
            return None
        if not isinstance(target, str) or not target.strip():
            return None
        target_path = Path(os.path.expandvars(target)).resolve()
        return target_path if target_path.is_file() else None

    @staticmethod
    def _focus_application_window(
        app_name: str,
        target_path: Path | None = None,
    ) -> bool:
        if sys.platform != "win32":
            return False
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.BringWindowToTop.argtypes = [wintypes.HWND]
        user32.BringWindowToTop.restype = wintypes.BOOL
        user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        user32.AttachThreadInput.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        normalized_name = app_name.casefold()
        aliases = {
            "visual studio code": ("visual studio code", "code"),
            "vs code": ("visual studio code", "code"),
            "google chrome": ("google chrome",),
            "chrome": ("google chrome",),
            "microsoft edge": ("microsoft edge", "edge"),
            "notepad": ("notepad",),
            "calculator": ("calculator",),
        }
        name_aliases = aliases.get(normalized_name, (normalized_name,))
        expected_executable = (
            os.path.normcase(str(target_path.resolve())).casefold()
            if target_path is not None
            else None
        )
        matches: list[Any] = []

        def process_image(hwnd: Any) -> str | None:
            process_id = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
            process = kernel32.OpenProcess(0x1000, False, process_id.value)
            if not process:
                return None
            try:
                path_buffer = ctypes.create_unicode_buffer(32_768)
                path_length = wintypes.DWORD(len(path_buffer))
                if not kernel32.QueryFullProcessImageNameW(
                    process,
                    0,
                    path_buffer,
                    ctypes.byref(path_length),
                ):
                    return None
                return os.path.normcase(path_buffer.value).casefold()
            finally:
                kernel32.CloseHandle(process)

        def inspect_window(hwnd: Any, _parameter: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            if expected_executable is not None and process_image(hwnd) == expected_executable:
                matches.insert(0, hwnd)
                return False
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            title = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title, len(title))
            normalized_title = title.value.casefold()
            if any(
                normalized_title == alias.strip()
                or normalized_title.endswith(f" - {alias.strip()}")
                or normalized_title.startswith(f"{alias.strip()} - ")
                for alias in name_aliases
            ):
                matches.append(hwnd)
            return True

        user32.EnumWindows(callback_type(inspect_window), 0)
        if not matches:
            return False
        hwnd = matches[0]
        user32.ShowWindow(hwnd, 9)
        if user32.GetForegroundWindow() == hwnd:
            return True

        foreground = user32.GetForegroundWindow()
        foreground_thread = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
        current_thread = kernel32.GetCurrentThreadId()
        target_thread = user32.GetWindowThreadProcessId(hwnd, None)
        attached: list[int] = []
        for thread_id in (foreground_thread, target_thread):
            if thread_id and thread_id != current_thread and thread_id not in attached:
                if user32.AttachThreadInput(current_thread, thread_id, True):
                    attached.append(thread_id)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            return user32.GetForegroundWindow() == hwnd
        finally:
            for thread_id in reversed(attached):
                user32.AttachThreadInput(current_thread, thread_id, False)

    def _browser_summary(self) -> dict[str, Any] | None:
        page = self._attached_browser_page
        if page is None:
            return None
        return {
            "title": page["title"],
            "url": page["url"],
            "truncated": page["truncated"],
        }

    def _browser_status(self) -> dict[str, Any]:
        with self._state_lock:
            return {"attached": self._browser_summary()}

    def _attach_browser_page(self, data: dict[str, Any]) -> dict[str, Any]:
        title = data.get("title")
        url = data.get("url")
        text = data.get("text")
        truncated = data.get("truncated", False)
        if (
            not isinstance(title, str) or not title.strip() or len(title) > 500
            or not isinstance(url, str) or len(url) > 2_048
            or urlparse(url).scheme not in {"http", "https"}
            or not isinstance(text, str) or len(text) > MAX_BROWSER_TEXT_CHARS
            or not isinstance(truncated, bool)
        ):
            raise ValueError("The selected tab details are invalid or too large.")
        page = {
            "title": title.strip(),
            "url": url,
            "text": text.strip(),
            "truncated": truncated,
        }
        with self._state_lock:
            self._attached_browser_page = page
        return {
            "attached": True,
            "title": page["title"],
            "url": page["url"],
            "truncated": page["truncated"],
        }

    def _detach_browser_page(self) -> None:
        with self._state_lock:
            self._attached_browser_page = None

    def _get_workflow_recorder(self) -> WorkflowRecorder:
        with self._state_lock:
            if self._workflow_recorder is None:
                self._workflow_recorder = WorkflowRecorder(
                    on_error=self._record_workflow_error
                )
            return self._workflow_recorder

    def _record_workflow_error(self, message: str) -> None:
        with self._state_lock:
            self._workflow_error = message

    def _workflow_status(self) -> dict[str, Any]:
        recorder = self._get_workflow_recorder()
        with self._state_lock:
            error = self._workflow_error
        if hasattr(recorder, "list_workflow_details"):
            workflows = recorder.list_workflow_details()[:30]
        else:
            workflows = [
                {"id": path.parent.name, "name": path.parent.name, "label": path.parent.name, "event_count": 0}
                for path in recorder.list_workflows()[:30]
            ]
        return {
            "recording": recorder.recording,
            "events_recorded": recorder.events_recorded,
            "error": error,
            "workflows": workflows,
        }

    def _start_workflow(self) -> None:
        recorder = self._get_workflow_recorder()
        with self._task_lock:
            if self._active_task is not None:
                raise RuntimeError("Wait for the current task before teaching a new routine.")
            if recorder.recording:
                raise RuntimeError("A routine is already being recorded.")
            with self._state_lock:
                self._workflow_error = None
            recorder.start()

    def _stop_workflow(self, custom_name: object = None) -> Path:
        recorder = self._get_workflow_recorder()
        with self._task_lock:
            path = recorder.stop_and_save()
        if isinstance(custom_name, str) and custom_name.strip() and hasattr(recorder, "rename_workflow"):
            try:
                recorder.rename_workflow(path.parent.name, custom_name.strip())
            except Exception:
                pass
        return path

    def _rename_workflow(self, data: dict[str, Any]) -> dict[str, Any]:
        recorder = self._get_workflow_recorder()
        folder_id = data.get("id")
        new_name = data.get("name")
        if not isinstance(folder_id, str) or not isinstance(new_name, str):
            raise ValueError("Provide a valid routine and name.")
        return recorder.rename_workflow(folder_id, new_name)

    def _delete_workflow(self, data: dict[str, Any]) -> None:
        recorder = self._get_workflow_recorder()
        folder_id = data.get("id")
        if not isinstance(folder_id, str):
            raise ValueError("Provide a valid routine ID.")
        recorder.delete_workflow(folder_id)

    def _load_models(self) -> None:
        try:
            paths = self.model_manager.ensure_models(self._download_progress)
            self._models_ready(paths)
        except Exception as exc:
            with self._state_lock:
                self._model_error = str(exc)
                self._model_status = "Setup needs attention."
                self._loading = False

    def _retry_models(self) -> None:
        with self._state_lock:
            if self._loading:
                raise RuntimeError("Setup is already running.")
            if self.agent is not None:
                raise RuntimeError("Your assistant is already ready.")
            self._loading = True
            self._model_error = None
            self._model_status = "Retrying local setup..."
            self._model_progress = 0.0
        self._executor.submit(self._load_models)

    def _download_progress(self, detail: dict[str, object]) -> None:
        percent = detail.get("percent")
        with self._state_lock:
            if isinstance(percent, (int, float)):
                self._model_progress = max(0.0, min(100.0, float(percent)))
            self._model_status = str(detail.get("message", "Preparing your private AI assistant..."))

    def _models_ready(self, paths: ModelPaths) -> None:
        with self._state_lock:
            self.model_paths = paths
            self.agent = AgentCore(paths.llm, paths.vision, paths.vision_projector)
            self._model_progress = 100.0
            self._model_error = None
            self._model_status = "Ready · 100% private on your PC"
            self._loading = False

    def _transcribe_audio(self, audio: bytes, suffix: str) -> str:
        paths = self.model_paths
        if paths is None:
            raise RuntimeError("Voice input is still getting ready.")
        with self._whisper_lock:
            if self._whisper_model is None:
                from faster_whisper import WhisperModel

                self._whisper_model = WhisperModel(
                    str(paths.whisper),
                    device="cpu",
                    compute_type="int8",
                    local_files_only=True,
                )
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
                audio_file.write(audio)
                audio_path = Path(audio_file.name)
            try:
                segments, _ = self._whisper_model.transcribe(
                    str(audio_path),
                    language="en",
                    beam_size=1,
                    vad_filter=True,
                )
                transcript = " ".join(segment.text.strip() for segment in segments).strip()
            finally:
                audio_path.unlink(missing_ok=True)
        if not transcript:
            raise RuntimeError("I didn't catch any words. Try speaking a bit closer to your mic.")
        return transcript

    def _start_task(self, data: dict[str, Any]) -> str:
        message = data.get("message")
        mode = data.get("mode", "auto")
        workspace_value = data.get("workspace")
        safety_mode = data.get("safety_mode", "ask")
        speak_reply = bool(data.get("speak_reply", False))
        if not isinstance(message, str) or not message.strip() or len(message) > 2_000:
            raise ValueError("Please enter a task (1–2,000 characters).")
        if mode not in {"auto", "desktop", "workspace", "draft", "browser"}:
            raise ValueError("Choose a supported mode.")
        if safety_mode not in {"ask", "safe_auto"}:
            safety_mode = "ask"
        with self._state_lock:
            if self.agent is None:
                raise RuntimeError(self._model_error or "Your assistant is still getting ready.")
            has_selected_app = self._selected_app is not None
            has_browser_tab = self._attached_browser_page is not None
            browser_page = dict(self._attached_browser_page) if self._attached_browser_page else None

        has_workspace = isinstance(workspace_value, str) and bool(workspace_value.strip())
        resolved_mode = mode
        if mode == "auto":
            resolved_mode = classify_user_intent(
                message,
                has_workspace=has_workspace,
                has_browser_tab=has_browser_tab,
                has_selected_app=has_selected_app,
            )

        workspace: Path | None = None
        workflow_path: Path | None = None
        if resolved_mode == "workspace":
            if not has_workspace:
                raise ValueError("Click 'Choose Folder' first so I know which folder to help with.")
            try:
                workspace = Path(str(workspace_value)).expanduser().resolve(strict=True)
            except OSError as exc:
                raise ValueError(f"Could not open that folder: {exc}") from exc
            if not workspace.is_dir():
                raise ValueError("The selected path is not a folder.")
        elif resolved_mode == "desktop":
            workflow_name = data.get("workflow")
            if workflow_name not in (None, ""):
                if not isinstance(workflow_name, str) or len(workflow_name) > 100:
                    raise ValueError("Choose a valid saved routine.")
                workflow_path = next(
                    (
                        path
                        for path in self._get_workflow_recorder().list_workflows()
                        if path.parent.name == workflow_name
                    ),
                    None,
                )
                if workflow_path is None:
                    raise ValueError("The selected routine is no longer available.")
        elif resolved_mode == "browser":
            if browser_page is None:
                raise RuntimeError(
                    "Attach a Chrome tab with the Desktop AI Chrome extension first."
                )

        with self._task_lock:
            if self._active_task is not None:
                raise RuntimeError("Please wait for the current task to finish.")
            if self._workflow_recorder is not None and self._workflow_recorder.recording:
                raise RuntimeError("Stop and save your recording before starting a task.")
            for old_task_id in list(self._tasks)[:-19]:
                self._tasks.pop(old_task_id, None)
            task_id = uuid.uuid4().hex
            with self._state_lock:
                selected_app = dict(self._selected_app) if self._selected_app else None
                selected_app_target = self._selected_app_target
            requested_app_id = data.get("app_id")
            if requested_app_id is not None and (
                selected_app is None or requested_app_id != selected_app["id"]
            ):
                raise ValueError("Select the target application again before starting this task.")
            task = {
                "events": [],
                "next_event_id": 1,
                "approvals": {},
                "done": False,
                "cancelled": False,
                "message": message,
                "resolved_mode": resolved_mode,
                "history": list(self._conversation_history[-6:]),
                "application": selected_app,
            }
            self._tasks[task_id] = task
            self._active_task = task_id
        self._executor.submit(
            self._run_task,
            task_id,
            resolved_mode,
            mode == "auto",
            message,
            workspace,
            workflow_path,
            browser_page,
            task["history"],
            selected_app,
            selected_app_target,
            safety_mode,
            speak_reply,
        )
        return task_id

    def _emit(self, task_id: str, kind: str, text: str, **extra: Any) -> None:
        with self._task_lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            event = {"id": task["next_event_id"], "kind": kind, "text": text, **extra}
            task["next_event_id"] += 1
            task["events"].append(event)
            if len(task["events"]) > MAX_TASK_EVENTS:
                task["events"] = task["events"][-MAX_TASK_EVENTS:]

    def _confirm(self, task_id: str, prompt: str) -> bool:
        approval_id = uuid.uuid4().hex
        answer = threading.Event()
        with self._task_lock:
            task = self._tasks[task_id]
            task["approvals"][approval_id] = {"event": answer, "answer": False}
        self._emit(
            task_id,
            "approval",
            prompt,
            approval_id=approval_id,
        )
        try:
            if not answer.wait(timeout=120):
                return False
            with self._task_lock:
                approval = task["approvals"].get(approval_id)
                return bool(approval and approval["answer"])
        finally:
            with self._task_lock:
                task["approvals"].pop(approval_id, None)

    def _answer_approval(self, data: dict[str, Any]) -> bool:
        task_id = data.get("task_id")
        approval_id = data.get("approval_id")
        approved = data.get("approved")
        if not isinstance(task_id, str) or not isinstance(approval_id, str) or not isinstance(approved, bool):
            raise ValueError("Invalid approval response.")
        with self._task_lock:
            task = self._tasks.get(task_id)
            approval = task["approvals"].get(approval_id) if task else None
            if approval is None:
                return False
            approval["answer"] = approved
            approval["event"].set()
            return True

    def _cancel_active_task(self) -> bool:
        with self._task_lock:
            task_id = self._active_task
            if task_id is None:
                return False
            task = self._tasks.get(task_id)
            if task is not None:
                task["cancelled"] = True
                for approval in task["approvals"].values():
                    approval["answer"] = False
                    approval["event"].set()
        if self.agent is not None:
            self.agent.cancel_generation()
        return True

    def _clear_conversation(self) -> None:
        with self._task_lock:
            if self._active_task is not None:
                raise RuntimeError("Wait for the current task to finish before starting a new chat.")
            self._conversation_history.clear()
        self._detach_browser_page()

    @staticmethod
    def _with_history(message: str, history: list[tuple[str, str]]) -> str:
        if not history:
            return message
        history_text = "\n".join(
            f"User: {user}\nAssistant: {assistant}"
            for user, assistant in history
        )
        available = max(0, 1_800 - len(message) - 48)
        history_text = history_text[-available:] if available else ""
        if not history_text:
            return message
        return f"Earlier conversation:\n{history_text}\n\nCurrent request:\n{message}"

    def _task_snapshot(self, task_id: str, after: int) -> dict[str, Any] | None:
        with self._task_lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            events = [event for event in task["events"] if event["id"] > after]
            return {"events": events, "done": task["done"], "resolved_mode": task.get("resolved_mode")}

    def _run_task(
        self,
        task_id: str,
        mode: str,
        was_auto: bool,
        message: str,
        workspace: Path | None,
        workflow_path: Path | None,
        browser_page: dict[str, Any] | None,
        history: list[tuple[str, str]],
        selected_app: dict[str, str] | None = None,
        selected_app_target: Path | None = None,
        safety_mode: str = "ask",
        speak_reply: bool = False,
    ) -> None:
        try:
            agent = self.agent
            if agent is None:
                raise RuntimeError("Your assistant is not ready yet.")
            status = lambda text: self._emit(task_id, "status", text)
            confirm = lambda prompt: self._confirm(task_id, prompt)
            on_preview = lambda image, summary: self._emit(
                task_id, "preview", summary, image=image
            )
            mode_labels = {
                "desktop": "Control My PC",
                "workspace": "My Files",
                "draft": "Write Text",
                "browser": "Webpage Helper",
            }
            if was_auto:
                status(f"Smart mode chose: {mode_labels.get(mode, mode)}")

            contextual_message = self._with_history(message, history)
            on_token = lambda text: self._emit(task_id, "partial", text)
            if mode == "draft":
                status("Writing your text locally...")
                result = agent.draft_text(contextual_message, on_token=on_token)
            elif mode == "workspace":
                if workspace is None:
                    raise RuntimeError("Please choose a folder first.")
                result = agent.run_workspace_task(workspace, contextual_message, confirm, status)
            elif mode == "browser":
                if browser_page is None:
                    raise RuntimeError("The Chrome tab is no longer shared.")
                status("Reading the shared Chrome tab...")
                result = agent.answer_browser_question(
                    contextual_message,
                    browser_page["title"],
                    browser_page["url"],
                    browser_page["text"],
                    on_token=on_token,
                )
            else:
                if selected_app is not None:
                    status(f"Switching to {selected_app['name']}...")
                    if not self._focus_selected_app(
                        selected_app["name"],
                        selected_app_target,
                    ):
                        raise RuntimeError(
                            f"Could not find or focus {selected_app['name']}. Open its window "
                            "and try again."
                        )
                else:
                    launched_msg = self._maybe_prepare_app_from_prompt(message)
                    if launched_msg:
                        status(launched_msg)
                        time.sleep(0.6)

                if workflow_path is not None and not confirm(
                    "Use your saved routine as a guide for this task?\n\n"
                    "The assistant will adapt those steps to what is currently on your screen."
                ):
                    result = "Saved routine skipped; nothing was changed on your PC."
                elif hasattr(agent, "run_desktop_agent"):
                    result = agent.run_desktop_agent(
                        contextual_message,
                        workflow_path,
                        confirm,
                        status,
                        confirm_each_step=(safety_mode == "ask"),
                        app_launcher=self._launch_app_by_name,
                        on_preview=on_preview,
                    )
                else:
                    agent.run_command(contextual_message, workflow_path, confirm, status)
                    result = "Desktop task finished. Check the target app for the result."
            self._emit(task_id, "result", result, resolved_mode=mode)
            if speak_reply and result:
                self._speak_async(result[:450])
            with self._task_lock:
                self._conversation_history.append((message, result))
                self._conversation_history = self._conversation_history[-8:]
        except Exception as exc:
            self._emit(task_id, "error", str(exc))
        finally:
            with self._task_lock:
                task = self._tasks.get(task_id)
                if task is not None:
                    task["done"] = True
                if self._active_task == task_id:
                    self._active_task = None

    def _focus_selected_app(
        self,
        app_name: str,
        target_path: Path | None,
    ) -> bool:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if self._focus_application_window(app_name, target_path):
                return True
            time.sleep(0.25)
        return False

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def stop(self) -> None:
        self._server.shutdown()

    def close(self) -> None:
        try:
            if self._workflow_recorder is not None and self._workflow_recorder.recording:
                self._stop_workflow()
        finally:
            self._server.server_close()
            self._executor.shutdown(wait=False, cancel_futures=True)

    def open_browser(self) -> None:
        webbrowser.open(self.url)
