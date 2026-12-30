@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==========================================================
echo   Compilazione BimbiSafe per Windows (.exe portatile)
echo ==========================================================
echo.

REM Individua Python 3.12 / 3.11 / 3.10 su Windows
set "PY_CMD="
py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
if not defined PY_CMD (
    py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11"
)
if not defined PY_CMD (
    py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    python --version >nul 2>&1 && set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [ERRORE] Python non trovato su questo PC Windows.
    echo Scarica e installa Python 3.12 ^(64-bit^) da https://www.python.org/downloads/
    echo ricordandoti di spuntare "Add python.exe to PATH", poi rilancia questo file.
    echo.
    pause
    exit /b 1
)

echo [1/5] Uso interprete: %PY_CMD%
if not exist ".venv_win\Scripts\python.exe" (
    echo Creazione ambiente virtuale Windows ^(.venv_win^)...
    %PY_CMD% -m venv .venv_win
    if errorlevel 1 (
        echo [ERRORE] Impossibile creare .venv_win
        pause
        exit /b 1
    )
)

echo.
echo [2/5] Installazione dipendenze e PyInstaller...
".venv_win\Scripts\python.exe" -m pip install --upgrade pip
".venv_win\Scripts\python.exe" -m pip install --prefer-binary -r requirements.txt pyinstaller
if errorlevel 1 (
    echo [ERRORE] Installazione pacchetti fallita.
    pause
    exit /b 1
)

echo.
echo [3/5] Verifica modelli AI locali...
".venv_win\Scripts\python.exe" download_models.py
if errorlevel 1 (
    echo [ERRORE] Scaricamento modelli fallito. Controlla la connessione Internet.
    pause
    exit /b 1
)

echo.
echo [4/5] Creazione eseguibile BimbiSafe.exe con PyInstaller...
if exist "build" rmdir /s /q "build"
if exist "dist\BimbiSafe" rmdir /s /q "dist\BimbiSafe"
".venv_win\Scripts\pyinstaller.exe" --noconfirm --clean BimbiSafe.spec
if errorlevel 1 (
    echo [ERRORE] Compilazione PyInstaller fallita.
    pause
    exit /b 1
)

echo.
echo [5/5] Creazione archivio ZIP portatile pronto da condividere...
if exist "dist\BimbiSafe_Windows_Portable.zip" del /f /q "dist\BimbiSafe_Windows_Portable.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\BimbiSafe' -DestinationPath 'dist\BimbiSafe_Windows_Portable.zip' -Force"

echo.
echo ==========================================================
echo   COMPILAZIONE COMPLETATA CON SUCCESSO!
echo ==========================================================
echo   Programma pronto in : dist\BimbiSafe\BimbiSafe.exe
echo   ZIP da condividere  : dist\BimbiSafe_Windows_Portable.zip
echo ==========================================================
echo.
pause
