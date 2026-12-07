@echo off
setlocal
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed. On Windows, llama-cpp-python may require CMake and Visual Studio C++ Build Tools.
    exit /b 1
)
python -m PyInstaller --clean --noconfirm build_exe.spec
if errorlevel 1 (
    echo Build failed. Review the PyInstaller output above.
    exit /b 1
)
if not exist dist\ChromeExtension mkdir dist\ChromeExtension
xcopy /E /I /Y chrome_extension dist\ChromeExtension >nul
if errorlevel 1 (
    echo Chrome extension packaging failed.
    exit /b 1
)
echo Build complete: dist\OfflineAIAgent.exe
echo Model files are downloaded at runtime to %%LOCALAPPDATA%%\OfflineAIAgent\models
for %%I in (dist\OfflineAIAgent.exe) do if %%~zI GTR 62914560 echo WARNING: The one-file executable exceeds 60 MB because of its native CPU/audio dependencies.
endlocal
