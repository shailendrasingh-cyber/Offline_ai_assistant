"""Windows entry point for the offline desktop assistant."""

from __future__ import annotations

import ctypes
import sys
import tkinter.messagebox
from ctypes import wintypes
from web_app import LocalAgentWebApp

from model_manager import ModelManager


MUTEX_NAME = "Local\\OfflineAIAgent.SingleInstance"


def acquire_single_instance() -> int | None:
    if sys.platform != "win32":
        raise RuntimeError("Offline AI Assistant currently supports Windows only.")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    handle = kernel32.CreateMutexW(None, True, MUTEX_NAME)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return None
    return int(handle)


def release_single_instance(handle: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.ReleaseMutex.argtypes = (wintypes.HANDLE,)
    kernel32.ReleaseMutex.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.ReleaseMutex(handle)
    kernel32.CloseHandle(handle)


def main() -> int:
    mutex: int | None = None
    app: LocalAgentWebApp | None = None
    try:
        mutex = acquire_single_instance()
        if mutex is None:
            tkinter.messagebox.showinfo("Offline AI Assistant", "The assistant is already running.")
            return 0
        manager = ModelManager()
        app = LocalAgentWebApp(manager)
        app.open_browser()
        app.serve_forever()
        return 0
    except Exception as exc:
        tkinter.messagebox.showerror("Offline AI Assistant", str(exc))
        return 1
    finally:
        try:
            if app is not None:
                app.close()
        except (OSError, RuntimeError) as exc:
            tkinter.messagebox.showerror(
                "Offline AI Assistant",
                f"Could not save the active workflow recording: {exc}",
            )
        finally:
            if mutex is not None:
                release_single_instance(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
