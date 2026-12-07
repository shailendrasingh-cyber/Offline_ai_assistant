"""Local browser interface for the offline desktop assistant."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

from agent_core import AgentCore
from model_manager import ModelManager, ModelPaths
from workflow_recorder import WorkflowRecorder


MAX_REQUEST_BYTES = 16_000
MAX_AUDIO_BYTES = 12_000_000
MAX_BROWSER_REQUEST_BYTES = 100_000
MAX_BROWSER_TEXT_CHARS = 20_000
MAX_TASK_EVENTS = 100
DEFAULT_WEB_PORT = 8765
EXTENSION_ORIGIN = re.compile(r"^chrome-extension://[a-p]{32}$")


class LocalAgentWebApp:
    def __init__(self, model_manager: ModelManager, port: int = DEFAULT_WEB_PORT) -> None:
        self.model_manager = model_manager
        self.agent: AgentCore | None = None
        self.model_paths: ModelPaths | None = None
        self._workflow_recorder: WorkflowRecorder | None = None
        self._workflow_error: str | None = None
        self._attached_browser_page: dict[str, Any] | None = None
        self._whisper_model: Any = None
        self._whisper_lock = threading.Lock()
        self._model_status = "Preparing local AI models..."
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
                        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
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
                if route == "/api/browser/status":
                    self._json(200, app._browser_status())
                    return
                if route == "/api/workflows":
                    self._json(200, app._workflow_status())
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
                        self._read_json()
                        path = app._stop_workflow()
                        self._json(200, {"recording": False, "name": path.parent.name})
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
            }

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
        return {
            "recording": recorder.recording,
            "events_recorded": recorder.events_recorded,
            "error": error,
            "workflows": [
                {"name": path.parent.name}
                for path in recorder.list_workflows()[:30]
            ],
        }

    def _start_workflow(self) -> None:
        recorder = self._get_workflow_recorder()
        with self._task_lock:
            if self._active_task is not None:
                raise RuntimeError("Wait for the current task before recording a workflow.")
            if recorder.recording:
                raise RuntimeError("A workflow is already being recorded.")
            with self._state_lock:
                self._workflow_error = None
            recorder.start()

    def _stop_workflow(self) -> Path:
        recorder = self._get_workflow_recorder()
        with self._task_lock:
            return recorder.stop_and_save()

    def _load_models(self) -> None:
        try:
            paths = self.model_manager.ensure_models(self._download_progress)
            self._models_ready(paths)
        except Exception as exc:
            with self._state_lock:
                self._model_error = str(exc)
                self._model_status = "Model setup failed."
                self._loading = False

    def _retry_models(self) -> None:
        with self._state_lock:
            if self._loading:
                raise RuntimeError("Model setup is already running.")
            if self.agent is not None:
                raise RuntimeError("Local models are already ready.")
            self._loading = True
            self._model_error = None
            self._model_status = "Retrying local model setup..."
            self._model_progress = 0.0
        self._executor.submit(self._load_models)

    def _download_progress(self, detail: dict[str, object]) -> None:
        percent = detail.get("percent")
        with self._state_lock:
            if isinstance(percent, (int, float)):
                self._model_progress = max(0.0, min(100.0, float(percent)))
            self._model_status = str(detail.get("message", "Preparing local AI models..."))

    def _models_ready(self, paths: ModelPaths) -> None:
        with self._state_lock:
            self.model_paths = paths
            self.agent = AgentCore(paths.llm, paths.vision, paths.vision_projector)
            self._model_progress = 100.0
            self._model_error = None
            self._model_status = "Ready. Your requests run on this PC."
            self._loading = False

    def _transcribe_audio(self, audio: bytes, suffix: str) -> str:
        paths = self.model_paths
        if paths is None:
            raise RuntimeError("The speech model is not ready yet.")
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
            raise RuntimeError("No speech was recognized. Try recording again.")
        return transcript

    def _start_task(self, data: dict[str, Any]) -> str:
        message = data.get("message")
        mode = data.get("mode")
        workspace_value = data.get("workspace")
        if not isinstance(message, str) or not message.strip() or len(message) > 2_000:
            raise ValueError("Enter a task of 1–2,000 characters.")
        if mode not in {"desktop", "workspace", "draft", "browser"}:
            raise ValueError("Choose a supported task mode.")
        with self._state_lock:
            if self.agent is None:
                raise RuntimeError(self._model_error or "Local models are still preparing.")
        workspace: Path | None = None
        workflow_path: Path | None = None
        browser_page: dict[str, Any] | None = None
        if mode == "workspace":
            if not isinstance(workspace_value, str) or not workspace_value.strip():
                raise ValueError("Select a project folder first.")
            try:
                workspace = Path(workspace_value).expanduser().resolve(strict=True)
            except OSError as exc:
                raise ValueError(f"Could not open the project folder: {exc}") from exc
            if not workspace.is_dir():
                raise ValueError("The selected project path is not a folder.")
        elif mode == "desktop":
            workflow_name = data.get("workflow")
            if workflow_name not in (None, ""):
                if not isinstance(workflow_name, str) or len(workflow_name) > 100:
                    raise ValueError("Choose a valid saved workflow.")
                workflow_path = next(
                    (
                        path
                        for path in self._get_workflow_recorder().list_workflows()
                        if path.parent.name == workflow_name
                    ),
                    None,
                )
                if workflow_path is None:
                    raise ValueError("The selected workflow is no longer available.")
        elif mode == "browser":
            with self._state_lock:
                if self._attached_browser_page is None:
                    raise RuntimeError(
                        "Attach a Chrome tab with the Offline AI Assistant extension first."
                    )
                browser_page = dict(self._attached_browser_page)

        with self._task_lock:
            if self._active_task is not None:
                raise RuntimeError("Wait for the current task to finish.")
            if self._workflow_recorder is not None and self._workflow_recorder.recording:
                raise RuntimeError("Stop and save workflow recording before starting a task.")
            for old_task_id in list(self._tasks)[:-19]:
                self._tasks.pop(old_task_id, None)
            task_id = uuid.uuid4().hex
            task = {
                "events": [],
                "next_event_id": 1,
                "approvals": {},
                "done": False,
                "message": message,
                "history": list(self._conversation_history[-6:]),
            }
            self._tasks[task_id] = task
            self._active_task = task_id
        self._executor.submit(
            self._run_task,
            task_id,
            mode,
            message,
            workspace,
            workflow_path,
            browser_page,
            task["history"],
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
            return {"events": events, "done": task["done"]}

    def _run_task(
        self,
        task_id: str,
        mode: str,
        message: str,
        workspace: Path | None,
        workflow_path: Path | None,
        browser_page: dict[str, Any] | None,
        history: list[tuple[str, str]],
    ) -> None:
        try:
            agent = self.agent
            if agent is None:
                raise RuntimeError("The local agent is not ready.")
            status = lambda text: self._emit(task_id, "status", text)
            confirm = lambda prompt: self._confirm(task_id, prompt)
            contextual_message = self._with_history(message, history)
            if mode == "draft":
                status("Writing a draft with the local model...")
                result = agent.draft_text(contextual_message)
            elif mode == "workspace":
                if workspace is None:
                    raise RuntimeError("The project folder is missing.")
                result = agent.run_workspace_task(workspace, contextual_message, confirm, status)
            elif mode == "browser":
                if browser_page is None:
                    raise RuntimeError("The selected Chrome tab is no longer attached.")
                status("Reading the selected Chrome tab with the local model...")
                result = agent.answer_browser_question(
                    contextual_message,
                    browser_page["title"],
                    browser_page["url"],
                    browser_page["text"],
                )
            else:
                if workflow_path is not None and not confirm(
                    "Use the selected saved workflow as a reference for this desktop task?\n\n"
                    "It may contain recorded keystrokes and screenshots. The agent will plan "
                    "actions for the current screen; it will not blindly replay recorded input."
                ):
                    result = "Saved workflow use was declined; no desktop actions were run."
                else:
                    agent.run_command(contextual_message, workflow_path, confirm, status)
                    result = "Desktop task finished. Check the target app for the result."
            self._emit(task_id, "result", result)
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
