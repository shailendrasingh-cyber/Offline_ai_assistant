from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_core import AgentCore
from workspace_agent import WorkspaceAgent


class FakeLLM:
    def __init__(self, plan: dict[str, object]) -> None:
        self.plan = plan

    def create_chat_completion(self, **_kwargs: object) -> dict[str, object]:
        return {
            "choices": [
                {"message": {"content": json.dumps(self.plan)}},
            ],
        }


class SequenceLLM:
    def __init__(self, responses: list[tuple[str, str]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def create_chat_completion(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        content, finish_reason = self.responses.pop(0)
        return {
            "choices": [
                {
                    "message": {"content": content},
                    "finish_reason": finish_reason,
                },
            ],
        }


class WorkspaceAgentTests(unittest.TestCase):
    def test_retries_a_malformed_model_plan_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("Project overview", encoding="utf-8")
            valid_plan = {
                "summary": "Create a clear README",
                "changes": [],
                "commands": [],
            }
            llm = SequenceLLM([
                ('{"summary":"incomplete", changes:[]}', "stop"),
                (json.dumps(valid_plan), "stop"),
            ])

            plan = WorkspaceAgent(root, llm).create_plan(
                "Review this project and create a clear README."
            )

        self.assertEqual(plan.summary, "Create a clear README")
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(llm.calls[0]["max_tokens"], 2_400)
        retry_messages = llm.calls[1]["messages"]
        self.assertIn("untrusted data", retry_messages[0]["content"])
        self.assertIn("Regenerate", retry_messages[-1]["content"])

    def test_retries_a_plan_cut_off_by_the_model_token_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("Project overview", encoding="utf-8")
            valid_plan = {
                "summary": "Create a clear README",
                "changes": [],
                "commands": [],
            }
            llm = SequenceLLM([
                ('{"summary":"incomplete"', "length"),
                (json.dumps(valid_plan), "stop"),
            ])

            plan = WorkspaceAgent(root, llm).create_plan("Create a README.")

        self.assertEqual(plan.summary, "Create a clear README")
        self.assertEqual(len(llm.calls), 2)

    def test_file_edits_create_local_backup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            root.mkdir()
            readme = root / "README.md"
            readme.write_text("Original README", encoding="utf-8")
            local_app_data = Path(directory) / "local"
            plan = {
                "summary": "Update the README",
                "changes": [{"path": "README.md", "content": "Updated README"}],
                "commands": [],
            }
            agent = WorkspaceAgent(root, FakeLLM(plan))
            workspace_plan = agent.create_plan("Update the README")
            with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}):
                backup_dir = agent.apply_changes(workspace_plan)

            self.assertEqual(readme.read_text(encoding="utf-8"), "Updated README")
            self.assertIsNotNone(backup_dir)
            self.assertEqual(
                (backup_dir / "README.md").read_text(encoding="utf-8"),
                "Original README",
            )

    def test_rejects_paths_outside_the_selected_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            root.mkdir()
            (root / "README.md").write_text("Project", encoding="utf-8")
            plan = {
                "summary": "Create a file",
                "changes": [{"path": "../outside.md", "content": "Not allowed"}],
                "commands": [],
            }
            agent = WorkspaceAgent(root, FakeLLM(plan))

            with self.assertRaisesRegex(ValueError, "stay inside"):
                agent.create_plan("Create a file")

    def test_does_not_overwrite_a_file_changed_after_planning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            root.mkdir()
            readme = root / "README.md"
            readme.write_text("Original README", encoding="utf-8")
            plan = {
                "summary": "Update the README",
                "changes": [{"path": "README.md", "content": "Model output"}],
                "commands": [],
            }
            agent = WorkspaceAgent(root, FakeLLM(plan))
            workspace_plan = agent.create_plan("Update the README")
            readme.write_text("User's concurrent edit", encoding="utf-8")

            with patch.dict(os.environ, {"LOCALAPPDATA": str(Path(directory) / "local")}):
                with self.assertRaisesRegex(RuntimeError, "changed while"):
                    agent.apply_changes(workspace_plan)

            self.assertEqual(readme.read_text(encoding="utf-8"), "User's concurrent edit")

    def test_commands_are_not_run_when_user_declines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("Project", encoding="utf-8")
            plan = {
                "summary": "Run the project tests",
                "changes": [],
                "commands": ["python -m unittest"],
            }
            core = AgentCore.__new__(AgentCore)
            core._run_lock = threading.Lock()
            core._get_llm = lambda: FakeLLM(plan)

            with patch.object(WorkspaceAgent, "run_command") as run_command:
                result = core.run_workspace_task(
                    root,
                    "Run the tests",
                    confirm=lambda _prompt: False,
                    status=lambda _message: None,
                )

            run_command.assert_not_called()
            self.assertIn("Command not run", result)


if __name__ == "__main__":
    unittest.main()
