# Offline AI Assistant

Offline AI Assistant is a Windows desktop agent with a clean, local browser chat. It can help with project folders, answer questions about a Chrome tab you explicitly share, understand the current screen for desktop tasks, record workflows, transcribe speech, and draft text. Model inference and screen understanding run on your PC.

## Requirements

- Windows 10 or later
- Python 3.9.13 or later for running from source
- An internet connection on first launch so the models can be downloaded
- A microphone for voice input
- About 2.8 GB of additional disk space for the local screen-understanding model, plus space for the language and speech models

Models are downloaded to `%LOCALAPPDATA%\OfflineAIAgent\models`. Once downloaded, prompts, screenshots, and shared tab content are processed locally.

## Start the desktop chat

For development or a local source checkout, open PowerShell in the project folder and run:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

The app opens its chat interface in your default browser. Its local service binds only to `127.0.0.1:8765`; use **Quit** in the header to stop it. Chat history stays in the current browser profile. **New conversation** clears the local conversation context and detaches the current Chrome tab.

If PowerShell prevents virtual environment activation, either allow local scripts for your user or run the interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The first launch downloads the language, speech, and screen-understanding models. The vision model alone is about 2.8 GB, so setup may take a while and CPU inference may be slow. Progress appears in the chat UI. If setup fails, select **Retry**.

## Using the assistant

Choose a task type beside the message box, describe what you need, and press **Enter** or **Send**.

### Write a draft

Ask for content, for example: `Draft a polite email asking to reschedule tomorrow's meeting`. Review the generated text in the chat and select **Copy draft** to paste it into Outlook, Notepad, or another app yourself.

Draft mode does not send emails, submit forms, or click buttons.

### Voice input

Select **Speak**, allow microphone access, talk for up to one minute, and select **Stop**. The local speech model transcribes your audio into the message box; review it before sending.

### Desktop task

Select **Desktop task** and describe the action you want performed in the open application. The local vision model analyzes a screenshot of the current screen, then plans clicks, typing, hotkeys, and waits. This mode is experimental: screenshots may show private information, coordinates can be wrong, and the assistant can interact with the active desktop. Review each confirmation and do not leave it unattended.

### Selected Chrome tab

The assistant reads only the current tab after you explicitly share it with the companion extension. It receives the page title, URL, and visible text; it does not click, navigate, or read other tabs. Shared content stays in memory until you select **Forget tab**, start a new conversation, or close the assistant.

To load the extension from a source checkout:

1. Start Offline AI Assistant.
2. In Chrome, open `chrome://extensions` and enable **Developer mode**.
3. Select **Load unpacked** and choose the project's `chrome_extension` folder.
4. Open a normal HTTP or HTTPS page, select the extension, then choose **Share this tab**.
5. In the assistant, choose **Selected Chrome tab** and ask a question about the page.

After building the executable, load `dist\ChromeExtension` instead. The extension requests temporary access to the tab only when you use it; it does not request access to every website.

### Workflow recording

In **Desktop task**, select **Record workflow** and confirm the warning before you begin. Recording is manual; it captures keyboard input and small screenshots around clicks. Avoid passwords and private information. Recordings are stored under `%LOCALAPPDATA%\OfflineAIAgent\workflows`.

Choose a saved workflow when starting a desktop task to use it as reference. The assistant asks before using it, plans actions for the current screen, and does not blindly replay recorded keystrokes. Sensitive actions still require confirmation.

### Project folder

Select **Project folder**, enter the path of a project opened in VS Code, and describe the task, such as debugging a function or creating a README. The assistant reads a bounded set of supported text files and applies its proposed changes automatically. Changed existing files are backed up under `%LOCALAPPDATA%\OfflineAIAgent\workspace-backups`. It asks for approval before running each proposed command.

This mode works on the selected folder; it does not control VS Code's editor UI. It does not delete files and it will not automatically edit sensitive configuration/key files.

Review task results and backups after each project task. Declining a command approval stops that command from running.

## Build a Windows executable

Run `build.bat` from the project folder. It installs the requirements and builds `dist\OfflineAIAgent.exe` with PyInstaller.

Building `llama-cpp-python` may require CMake and the Visual Studio C++ Build Tools. The build copies the companion extension to `dist\ChromeExtension`. The executable downloads model files on first launch; those files are stored under `%LOCALAPPDATA%\OfflineAIAgent\models`.

## Troubleshooting

- **Model setup failed:** Check internet access and available disk space, then select **Retry**.
- **Voice input does not start:** Check that Windows has a working default microphone and that microphone access is allowed.
- **Draft text needs to go into another app:** Use **Copy draft** and paste it yourself; draft mode does not type into or submit another app.
- **Chrome sharing fails:** Start the assistant before sharing. Confirm the extension was loaded from `chrome_extension` (or `dist\ChromeExtension` after building) and that the page is an HTTP or HTTPS tab.
- **Desktop actions are inaccurate:** Verify each confirmation and stop if the proposed action is not clear. The assistant's screen understanding is local but experimental.
