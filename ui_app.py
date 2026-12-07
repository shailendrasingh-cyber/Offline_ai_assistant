"""Compact CustomTkinter interface and background-task coordination."""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from agent_core import AgentCore
from model_manager import ModelManager, ModelPaths
from voice_engine import VoiceEngine
from workflow_recorder import WorkflowRecorder


class OfflineAIAgentApp(ctk.CTk):
    def __init__(self, model_manager: ModelManager) -> None:
        super().__init__()
        self.model_manager = model_manager
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.recorder = WorkflowRecorder(
            on_error=lambda message: self.events.put(("recording_error", message))
        )
        self.executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="agent-task")
        self.voice_engine: VoiceEngine | None = None
        self.agent: AgentCore | None = None
        self.model_paths: ModelPaths | None = None
        self._downloads_running = False
        self._closing = False
        self._pending_confirmations: list[threading.Event] = []
        self._confirmation_lock = threading.Lock()
        self._agent_busy = False
        self._workflow_paths: dict[str, Path] = {}
        self.workspace_path: Path | None = None
        self._cancel_pending_draft = threading.Event()
        self._cancel_pending_draft.set()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("Offline AI Assistant")
        self.geometry("660x680")
        self.minsize(580, 620)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self.command_entry.bind("<Return>", lambda _event: self._run_command())
        self.after(100, self._drain_events)
        self._download_models()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=24, pady=(24, 12), sticky="ew")
        self.title_label = ctk.CTkLabel(
            header,
            text="Offline AI Assistant",
            font=ctk.CTkFont(size=26, weight="bold"),
        )
        self.title_label.pack(anchor="w")
        self.subtitle_label = ctk.CTkLabel(
            header,
            text="Write, dictate, and automate with AI running locally on your PC.",
            anchor="w",
            justify="left",
        )
        self.subtitle_label.pack(anchor="w", pady=(4, 0))

        self.setup_frame = ctk.CTkFrame(self)
        self.setup_frame.grid(row=1, column=0, padx=24, pady=10, sticky="ew")
        self.setup_frame.grid_columnconfigure(0, weight=1)
        self.progress_label = ctk.CTkLabel(
            self.setup_frame,
            text="Preparing local AI models...",
            anchor="w",
        )
        self.progress_label.grid(row=0, column=0, padx=16, pady=(12, 6), sticky="ew")
        self.progress = ctk.CTkProgressBar(self.setup_frame)
        self.progress.grid(row=1, column=0, padx=16, pady=(0, 14), sticky="ew")
        self.progress.set(0)

        self.mode = ctk.StringVar(value="Write in Current App")
        self.mode_picker = ctk.CTkSegmentedButton(
            self,
            values=[
                "Voice Typer",
                "AI Desktop Agent",
                "Write in Current App",
                "VS Code Workspace",
            ],
            variable=self.mode,
            command=self._mode_changed,
        )
        self.mode_picker.grid(row=2, column=0, padx=24, pady=(18, 8), sticky="ew")

        self.mode_help = ctk.CTkLabel(
            self,
            text="Open the app and place the cursor where the draft should go.",
            anchor="w",
            justify="left",
            wraplength=600,
        )
        self.mode_help.grid(row=3, column=0, padx=24, pady=(0, 10), sticky="ew")

        self.workflow_var = ctk.StringVar(value="No workflow selected")
        self.workflow_picker = ctk.CTkOptionMenu(self, variable=self.workflow_var, values=["No workflow selected"])
        self.workflow_picker.grid(row=4, column=0, padx=24, pady=8, sticky="ew")

        self.record_button = ctk.CTkButton(self, text="Record Workflow", command=self._toggle_recording)
        self.record_button.grid(row=5, column=0, padx=24, pady=8, sticky="ew")

        self.workspace_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace_frame.grid(row=4, column=0, padx=24, pady=8, sticky="ew")
        self.workspace_frame.grid_columnconfigure(1, weight=1)
        self.workspace_button = ctk.CTkButton(
            self.workspace_frame,
            text="Choose Project Folder",
            command=self._choose_workspace,
        )
        self.workspace_button.grid(row=0, column=0, padx=(0, 12), sticky="w")
        self.workspace_label = ctk.CTkLabel(
            self.workspace_frame,
            text="No project folder selected",
            anchor="w",
            justify="left",
            wraplength=420,
        )
        self.workspace_label.grid(row=0, column=1, sticky="ew")

        self.command_entry = ctk.CTkEntry(
            self,
            height=44,
            placeholder_text="For example: Draft a polite email asking to reschedule...",
        )
        self.command_entry.grid(row=6, column=0, padx=24, pady=(20, 8), sticky="ew")
        self.run_button = ctk.CTkButton(
            self,
            text="Generate Draft",
            height=42,
            command=self._run_command,
        )
        self.run_button.grid(row=7, column=0, padx=24, pady=8, sticky="ew")

        self.status_label = ctk.CTkLabel(
            self,
            text="Setting up your assistant...",
            anchor="w",
            justify="left",
            wraplength=600,
        )
        self.status_label.grid(row=8, column=0, padx=24, pady=(18, 8), sticky="ew")
        self.refresh_button = ctk.CTkButton(self, text="Retry Model Setup", command=self._download_models)
        self.refresh_button.grid(row=9, column=0, padx=24, pady=(4, 20), sticky="ew")
        self.refresh_button.grid_remove()
        self._set_controls_enabled(False)
        self._mode_changed(self.mode.get())

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for control in (
            self.mode_picker,
            self.workflow_picker,
            self.record_button,
            self.workspace_button,
            self.run_button,
        ):
            control.configure(state=state)
        self.command_entry.configure(state=state)

    def _download_models(self) -> None:
        if self._downloads_running:
            return
        self._downloads_running = True
        self.refresh_button.configure(state="disabled")
        self.refresh_button.grid_remove()
        self.setup_frame.grid()
        self.status_label.configure(
            text="Preparing local models. First-time setup may take several minutes and needs internet access."
        )
        self.progress.set(0)
        self.progress_label.configure(text="Preparing local AI models...")
        self.executor.submit(self._download_worker)

    def _download_worker(self) -> None:
        try:
            paths = self.model_manager.ensure_models(
                lambda detail: self.events.put(("download_progress", detail))
            )
            self.events.put(("models_ready", paths))
        except Exception as exc:
            self.events.put(("download_error", str(exc)))

    def _drain_events(self) -> None:
        if self._closing:
            return
        while True:
            try:
                event, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "download_progress":
                percent = payload.get("percent")
                if isinstance(percent, (int, float)):
                    self.progress.set(max(0.0, min(1.0, float(percent) / 100)))
                self.progress_label.configure(text=str(payload.get("message", "Downloading...")))
            elif event == "models_ready":
                self._models_ready(payload)
            elif event == "download_error":
                self._downloads_running = False
                self.progress_label.configure(text="Model setup failed.")
                self.status_label.configure(text=f"Could not prepare offline models: {payload}")
                self.refresh_button.configure(state="normal")
                self.refresh_button.grid()
            elif event == "voice":
                self._handle_voice_event(payload[0], payload[1])
            elif event == "status":
                self.status_label.configure(text=str(payload))
            elif event == "automation_error":
                self.status_label.configure(text=f"Automation failed: {payload}")
                if not self._agent_busy:
                    self.record_button.configure(state="normal", text="Record Workflow")
                messagebox.showerror("Automation failed", str(payload), parent=self)
            elif event == "confirmation":
                self._show_confirmation(payload)
            elif event == "draft_ready":
                self._show_draft_preview(payload)
            elif event == "draft_inserted":
                self.status_label.configure(text="Draft inserted into the active app.")
                self._agent_finished()
            elif event == "workspace_finished":
                self._show_workspace_result(str(payload))
            elif event == "recording_state":
                self._recording_state(payload)
            elif event == "workflow_saved":
                self._recording_state(payload)
                self._refresh_workflows(payload)
            elif event == "recording_error":
                self.status_label.configure(text=str(payload))
            elif event == "agent_finished":
                self._agent_finished()
        self.after(100, self._drain_events)

    def _models_ready(self, paths: ModelPaths) -> None:
        self._downloads_running = False
        self.model_paths = paths
        self.agent = AgentCore(paths.llm, paths.vision, paths.vision_projector)
        voice_error: str | None = None
        try:
            self.voice_engine = VoiceEngine(paths.whisper, self._voice_callback)
        except (OSError, RuntimeError) as exc:
            self.voice_engine = None
            voice_error = str(exc)
        self.progress.set(1)
        self.progress_label.configure(text="Offline models are ready.")
        self.setup_frame.grid_remove()
        if self.voice_engine is None:
            self.status_label.configure(text=f"Voice hotkey setup failed: {voice_error}")
            messagebox.showerror("Voice assistant", voice_error or "Unknown voice setup error.", parent=self)
        else:
            self.status_label.configure(text="Hold Right Alt or Ctrl+Shift+V to speak.")
        self.refresh_button.configure(state="disabled")
        self.refresh_button.grid_remove()
        self._set_controls_enabled(True)
        self._mode_changed(self.mode.get())
        self._refresh_workflows()
        self.command_entry.focus_set()

    def _voice_callback(self, event: str, text: str) -> None:
        self.events.put(("voice", (event, text)))

    def _handle_voice_event(self, event: str, text: str) -> None:
        if event == "transcript":
            if self._agent_busy:
                self.status_label.configure(text="An agent task is active; the voice command was not run.")
                return
            self.status_label.configure(text=f"Recognized: {text[:140]}")
            if self.mode.get() == "Voice Typer":
                self.executor.submit(self._paste_voice_text, text)
            elif self.mode.get() == "Write in Current App":
                self._submit_draft_request(text)
            elif self.mode.get() == "VS Code Workspace":
                self._submit_workspace_task(text)
            else:
                self._submit_agent_command(text)
        elif event == "error":
            self.status_label.configure(text=text)
            messagebox.showerror("Voice assistant", text, parent=self)
        else:
            self.status_label.configure(text=text)

    def _paste_voice_text(self, text: str) -> None:
        try:
            VoiceEngine.paste_text(text)
        except Exception as exc:
            self.events.put(("automation_error", exc))

    def _mode_changed(self, value: str) -> None:
        can_run_task = value in {
            "AI Desktop Agent",
            "Write in Current App",
            "VS Code Workspace",
        } and self.agent is not None
        if value == "VS Code Workspace":
            can_run_task = can_run_task and self.workspace_path is not None
        command_state = "normal" if can_run_task else "disabled"
        self.command_entry.configure(state=command_state)
        self.run_button.configure(state=command_state)
        if value == "AI Desktop Agent":
            self.workflow_picker.grid()
            self.record_button.grid()
            self.workspace_frame.grid_remove()
        elif value == "VS Code Workspace":
            self.workflow_picker.grid_remove()
            self.record_button.grid_remove()
            self.workspace_frame.grid()
        else:
            self.workflow_picker.grid_remove()
            self.record_button.grid_remove()
            self.workspace_frame.grid_remove()
        if value == "Voice Typer":
            self.run_button.configure(text="Run Task")
            self.command_entry.configure(placeholder_text="Voice typing is active.")
            if self.voice_engine is None:
                self.mode_help.configure(
                    text="Voice input is unavailable. Check microphone and keyboard access, then restart the app."
                )
                self.status_label.configure(text="Voice input could not be initialized.")
            else:
                self.mode_help.configure(text="Hold Right Alt or Ctrl+Shift+V, then speak.")
                self.status_label.configure(text="Voice typing is active.")
        elif value == "AI Desktop Agent":
            self.run_button.configure(text="Run Task")
            self.command_entry.configure(placeholder_text="Describe a task for the desktop agent...")
            self.mode_help.configure(
                text="Describe what you want done in the open app. Review each confirmation before it proceeds. "
                "Press Enter to run."
            )
            self.status_label.configure(text="Type or speak a desktop task.")
        elif value == "VS Code Workspace":
            self.run_button.configure(text="Run Project Task")
            self.command_entry.configure(
                placeholder_text="For example: Find and fix the bug in the login flow..."
            )
            self.mode_help.configure(
                text="Choose the project folder, describe the change, and the assistant will update files. "
                "It will ask before running any command."
            )
            self.status_label.configure(text="Select a project folder to get started.")
        else:
            self.run_button.configure(text="Generate Draft")
            self.command_entry.configure(
                placeholder_text="For example: Draft a polite email asking to reschedule..."
            )
            self.mode_help.configure(
                text="Open the app and place the cursor where the draft should go. "
                "Review it before insertion; it will not be sent or submitted. Press Enter to generate."
            )
            self.status_label.configure(text="Ready when you are. Describe what you want to write.")

    def _toggle_recording(self) -> None:
        if self.recorder.recording:
            self.record_button.configure(state="disabled")
            self.executor.submit(self._save_workflow)
            return
        accepted = messagebox.askyesno(
            "Record workflow",
            "This records clicks, keystrokes, and small screenshots. Typed text and visible sensitive "
            "information may be stored locally. Continue only in a safe app.",
            parent=self,
        )
        if not accepted:
            return
        try:
            self.recorder.start()
        except (OSError, RuntimeError) as exc:
            messagebox.showerror("Workflow recorder", str(exc), parent=self)
            return
        self.record_button.configure(text="Stop & Save")
        self.status_label.configure(text="Recording interactions locally. Avoid passwords and private data.")

    def _choose_workspace(self) -> None:
        selected = filedialog.askdirectory(
            parent=self,
            title="Select a VS Code project folder",
            mustexist=True,
        )
        if not selected:
            return
        self.workspace_path = Path(selected)
        self.workspace_label.configure(text=str(self.workspace_path))
        self.run_button.configure(state="normal" if self.agent is not None else "disabled")
        self.status_label.configure(text=f"Project selected: {self.workspace_path.name}")

    def _save_workflow(self) -> None:
        try:
            path = self.recorder.stop_and_save()
            self.events.put(("workflow_saved", path))
        except (OSError, RuntimeError) as exc:
            self.events.put(("automation_error", exc))

    def _recording_state(self, payload: str) -> None:
        self.record_button.configure(state="normal")
        self.record_button.configure(text="Record Workflow")
        if isinstance(payload, Path):
            self.status_label.configure(text=f"Workflow saved: {payload.parent.name}")
        else:
            self.status_label.configure(text=str(payload))

    def _refresh_workflows(self, selected: Path | None = None) -> None:
        paths = self.recorder.list_workflows()
        self._workflow_paths = {path.parent.name: path for path in paths}
        names = ["No workflow selected"] + list(self._workflow_paths)
        self.workflow_picker.configure(values=names)
        if selected is not None:
            self.workflow_var.set(selected.parent.name)
        elif self.workflow_var.get() not in names:
            self.workflow_var.set(names[0])

    def _selected_workflow(self) -> Path | None:
        name = self.workflow_var.get()
        return self._workflow_paths.get(name)

    def _run_command(self) -> None:
        command = self.command_entry.get().strip()
        if not command:
            return
        if self.mode.get() == "VS Code Workspace" and self.workspace_path is None:
            self.status_label.configure(text="Choose the VS Code project folder before starting.")
            return
        self.command_entry.delete(0, "end")
        if self.mode.get() == "Write in Current App":
            self._submit_draft_request(command)
        elif self.mode.get() == "VS Code Workspace":
            self._submit_workspace_task(command)
        else:
            self._submit_agent_command(command)

    def _submit_draft_request(self, request: str) -> None:
        if self.agent is None:
            self.status_label.configure(text="Offline models are not ready.")
            return
        if self._agent_busy:
            self.status_label.configure(text="Another task is already running.")
            return
        if self.recorder.recording:
            self.status_label.configure(text="Stop workflow recording before drafting text.")
            return
        self._agent_busy = True
        self.mode_picker.configure(state="disabled")
        self.record_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.status_label.configure(text="Writing a draft with the local model...")
        self.executor.submit(self._draft_worker, request)

    def _draft_worker(self, request: str) -> None:
        try:
            if self.agent is None:
                raise RuntimeError("The local agent is not ready.")
            draft = self.agent.draft_text(request)
            self.events.put(("draft_ready", draft))
        except Exception as exc:
            self.events.put(("automation_error", exc))
            self.events.put(("agent_finished", None))

    def _show_draft_preview(self, draft: str) -> None:
        if self._closing:
            self._agent_finished()
            return
        dialog = ctk.CTkToplevel(self)
        dialog.title("Review your draft")
        dialog.geometry("560x500")
        dialog.transient(self)
        dialog.grid_columnconfigure(0, weight=1)
        dialog.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            dialog,
            text="Review the text below. It will only be inserted after you approve.",
            anchor="w",
            justify="left",
            wraplength=520,
        ).grid(row=0, column=0, padx=18, pady=(18, 8), sticky="ew")
        preview = ctk.CTkTextbox(dialog, wrap="word")
        preview.grid(row=1, column=0, padx=18, pady=8, sticky="nsew")
        preview.insert("1.0", draft)

        buttons = ctk.CTkFrame(dialog, fg_color="transparent")
        buttons.grid(row=2, column=0, padx=18, pady=(8, 18), sticky="e")

        def cancel() -> None:
            dialog.destroy()
            self.status_label.configure(text="Draft canceled; nothing was inserted.")
            self._agent_finished()

        def insert_draft() -> None:
            text = preview.get("1.0", "end-1c").strip()
            if not text:
                messagebox.showwarning("Empty draft", "Add some text before inserting it.", parent=dialog)
                return
            dialog.destroy()
            self._cancel_pending_draft.clear()
            self.status_label.configure(
                text="Switch to the target app now; inserting the draft in 3 seconds."
            )
            self.iconify()
            self.executor.submit(self._paste_draft_after_delay, text)

        ctk.CTkButton(buttons, text="Cancel", command=cancel, fg_color="gray").pack(
            side="right", padx=(8, 0)
        )
        ctk.CTkButton(buttons, text="Insert into active app", command=insert_draft).pack(
            side="right"
        )
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        dialog.grab_set()

    def _paste_draft_after_delay(self, draft: str) -> None:
        try:
            if self._cancel_pending_draft.wait(timeout=3):
                return
            VoiceEngine.paste_text(draft)
            self.events.put(("draft_inserted", None))
        except Exception as exc:
            self.events.put(("automation_error", exc))
            self.events.put(("agent_finished", None))

    def _submit_workspace_task(self, request: str) -> None:
        if self.agent is None:
            self.status_label.configure(text="Offline models are not ready.")
            return
        if self.workspace_path is None:
            self.status_label.configure(text="Choose a project folder before starting.")
            return
        if self._agent_busy:
            self.status_label.configure(text="Another task is already running.")
            return
        if self.recorder.recording:
            self.status_label.configure(text="Stop workflow recording before editing a project.")
            return
        self._agent_busy = True
        self.mode_picker.configure(state="disabled")
        self.workspace_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.status_label.configure(text="Reading project files and preparing changes...")
        self.executor.submit(self._workspace_worker, self.workspace_path, request)

    def _workspace_worker(self, workspace: Path, request: str) -> None:
        try:
            if self.agent is None:
                raise RuntimeError("The local agent is not ready.")
            result = self.agent.run_workspace_task(
                workspace,
                request,
                confirm=self._request_confirmation,
                status=lambda text: self.events.put(("status", text)),
            )
            self.events.put(("workspace_finished", result))
        except Exception as exc:
            self.events.put(("automation_error", exc))
        finally:
            self.events.put(("agent_finished", None))

    def _show_workspace_result(self, result: str) -> None:
        dialog = ctk.CTkToplevel(self)
        dialog.title("Project task complete")
        dialog.geometry("660x500")
        dialog.transient(self)
        dialog.grid_columnconfigure(0, weight=1)
        dialog.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(
            dialog,
            text="The project task has finished.",
            anchor="w",
        ).grid(row=0, column=0, padx=18, pady=(18, 8), sticky="ew")
        details = ctk.CTkTextbox(dialog, wrap="word")
        details.grid(row=1, column=0, padx=18, pady=8, sticky="nsew")
        details.insert("1.0", result)
        details.configure(state="disabled")
        ctk.CTkButton(dialog, text="Close", command=dialog.destroy).grid(
            row=2, column=0, padx=18, pady=(8, 18), sticky="e"
        )

    def _submit_agent_command(self, command: str) -> None:
        if self.agent is None:
            self.status_label.configure(text="Offline models are not ready.")
            return
        if self._agent_busy:
            self.status_label.configure(text="An agent task is already running.")
            return
        if self.recorder.recording:
            self.status_label.configure(text="Stop workflow recording before running an agent task.")
            return
        self._agent_busy = True
        self.mode_picker.configure(state="disabled")
        self.record_button.configure(state="disabled")
        workflow = self._selected_workflow()
        self.status_label.configure(text="Planning the task with the local model...")
        self.run_button.configure(state="disabled")
        self.executor.submit(self._agent_worker, command, workflow)

    def _agent_worker(self, command: str, workflow: Path | None) -> None:
        try:
            if self.agent is None:
                raise RuntimeError("The local agent is not ready.")
            self.agent.run_command(
                command,
                workflow,
                confirm=self._request_confirmation,
                status=lambda text: self.events.put(("status", text)),
            )
        except Exception as exc:
            self.events.put(("automation_error", exc))
        finally:
            self.events.put(("status", "Task finished. Choose another task when ready."))
            self.events.put(("agent_finished", None))

    def _request_confirmation(self, prompt: str) -> bool:
        answer = threading.Event()
        result: list[bool] = []
        with self._confirmation_lock:
            self._pending_confirmations.append(answer)
        self.events.put(("confirmation", (prompt, answer, result)))
        if self.voice_engine is not None:
            try:
                self.voice_engine.speak(f"Confirmation required. {prompt}")
            except Exception:
                self.events.put(("status", "Spoken confirmation was unavailable; use the visual prompt."))
        try:
            if not answer.wait(timeout=120):
                return False
            return bool(result and result[0])
        finally:
            with self._confirmation_lock:
                if answer in self._pending_confirmations:
                    self._pending_confirmations.remove(answer)

    def _show_confirmation(self, payload: tuple[str, threading.Event, list[bool]]) -> None:
        prompt, answer, result = payload
        if self._closing:
            result.append(False)
            answer.set()
            return
        try:
            title = (
                "Approve workspace command"
                if prompt.startswith("Run this command")
                else "Confirm desktop action"
            )
            result.append(messagebox.askyesno(title, prompt, parent=self))
        finally:
            answer.set()

    def _agent_finished(self) -> None:
        self._agent_busy = False
        self.mode_picker.configure(state="normal")
        self.record_button.configure(state="normal")
        self.workspace_button.configure(state="normal")
        command_enabled = self.agent is not None and (
            self.mode.get() in {"AI Desktop Agent", "Write in Current App"}
            or (
                self.mode.get() == "VS Code Workspace"
                and self.workspace_path is not None
            )
        )
        self.run_button.configure(state="normal" if command_enabled else "disabled")

    def _on_close(self) -> None:
        self._closing = True
        self._cancel_pending_draft.set()
        with self._confirmation_lock:
            for confirmation in self._pending_confirmations:
                confirmation.set()
        if self.voice_engine is not None:
            self.voice_engine.close()
        if self.recorder.recording:
            try:
                self.recorder.stop_and_save()
            except (OSError, RuntimeError) as exc:
                messagebox.showerror("Workflow recorder", f"Could not save the active workflow: {exc}", parent=self)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.destroy()
