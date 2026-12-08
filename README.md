# Desktop AI — Offline AI Assistant

**Desktop AI** is a private Windows desktop assistant that runs on your PC. Tell it what you want in plain English (by typing or speaking), and it can automate desktop apps step by step, draft emails or notes, help organize files in a folder, learn routines you show it, and summarize a Chrome tab you share.

## Quick Start (For Anyone — 1 Click)

1. Double-click **`Start Assistant.bat`** in this folder.
2. Your browser will open automatically with the **Desktop AI** workspace.
3. On first launch only, it downloads the private local AI models to `%LOCALAPPDATA%\OfflineAIAgent\models` (once downloaded, everything runs locally on your PC).

> **Emergency Stop:** While Desktop AI is automating clicks or typing, move your mouse to the **top-left corner** of your screen (or click **Stop** in the app) to pause automation immediately.

## What You Can Do

- **Smart Auto (Default):** Just ask naturally — for example, *"Open Notepad and write a shopping list"* or *"Write a polite email to reschedule tomorrow's meeting"*. Desktop AI picks the right capability automatically.
- **Control My PC:** Automates apps on your screen using an **Observe → Plan → Confirm → Act** loop with live preview thumbnails and click-target markers. Switch between **Ask before each step (Recommended)** and **Auto-run safe steps** in the header.
- **Teach Me (Record & Replay):** Click **Teach Me (Record)**, perform a repetitive task once, give it a friendly name, and reuse it later from the **Taught Routines** sidebar.
- **Quick Tasks (1-Click):** Save any prompt you use often into the sidebar with **Save typed text as a 1-click Quick Task**.
- **Write Text:** Draft messages, emails, or notes, then click **Copy** or **Type into Open App** to insert the text directly into another window.
- **My Files:** Click **Choose Folder…** (native Windows folder picker) and ask the assistant to summarize, document, or update files safely (backups are saved under `%LOCALAPPDATA%\OfflineAIAgent\workspace-backups`).
- **Webpage (Chrome Tab):** Share the current Chrome tab using the companion extension in `chrome_extension` (or `dist\ChromeExtension` after building).

## Developer Setup & Tests

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Build a Standalone Windows Executable

Run `build.bat` to package `dist\OfflineAIAgent.exe` and `dist\ChromeExtension` via PyInstaller.
