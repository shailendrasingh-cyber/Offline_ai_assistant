# Build with: pyinstaller --clean --noconfirm build_exe.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None
project_dir = Path(SPECPATH).resolve()

hiddenimports = [
    "customtkinter",
    "faster_whisper",
    "ctranslate2",
    "sounddevice",
    "scipy.io.wavfile",
    "scipy.signal",
    "llama_cpp",
    "pyttsx3.drivers",
    "pyttsx3.drivers.sapi5",
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "win32com.client",
    "pythoncom",
    "pywintypes",
]

datas = collect_data_files("customtkinter") + [
    (str(project_dir / "web_ui" / "index.html"), "web_ui"),
]
binaries = collect_dynamic_libs("llama_cpp") + collect_dynamic_libs("ctranslate2")

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "tensorflow",
        "keras",
        "matplotlib",
        "pandas",
        "tkinter.test",
        "IPython",
        "jupyter",
        "pytest",
        "notebook",
        "sklearn",
        "sympy",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="OfflineAIAgent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=["*.dll"],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
