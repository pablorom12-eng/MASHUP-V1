@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ==================================================
echo   Mashup Studio - instalacion automatica (1 clic)
echo ==================================================
echo.

set "PY="
where py >nul 2>&1 && py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PY=%LocalAppData%\Programs\Python\Python312\python.exe"
if not defined PY (
  echo [1/4] Instalando Python 3.12...
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PY=%LocalAppData%\Programs\Python\Python312\python.exe"
)
if not defined PY (
  echo No se pudo instalar Python automaticamente. Instalalo desde python.org y vuelve a ejecutar este archivo.
  pause & exit /b 1
)

echo [2/4] Creando entorno...
%PY% -m venv venv || (echo Error creando el entorno & pause & exit /b 1)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip -q

echo [3/4] Instalando la app y ffmpeg (unos minutos)...
pip install -r requirements.txt || (echo Error instalando dependencias & pause & exit /b 1)

echo [4/4] Instalando separador de voces (descarga grande, ~2 GB)...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install demucs soundfile

echo Creando acceso directo en el escritorio...
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\Mashup Studio.lnk'); $s.TargetPath='%~dp0venv\Scripts\pythonw.exe'; $s.Arguments='app.py'; $s.WorkingDirectory='%~dp0'; $s.Save()"

echo.
echo ==================================================
echo  Listo. Abre "Mashup Studio" desde el escritorio.
echo  (La primera vez que separes voces se descarga el modelo, hace falta internet)
echo ==================================================
pause
