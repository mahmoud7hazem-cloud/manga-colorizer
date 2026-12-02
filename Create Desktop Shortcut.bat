@echo off
setlocal
set "APP_DIR=%~dp0"
set "TARGET=%APP_DIR%Run Manga Colorizer.bat"
if not exist "%TARGET%" (
    echo Error: Could not find "%TARGET%"
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $lnk = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Manga Colorizer.lnk'); $lnk.TargetPath = '%TARGET%'; $lnk.WorkingDirectory = '%APP_DIR:~0,-1%'; $lnk.WindowStyle = 7; $lnk.Description = 'Manga Colorizer Studio'; $lnk.Save()"
if errorlevel 1 (
    echo Failed to create desktop shortcut.
    pause
    exit /b 1
)
echo Desktop shortcut created: "%USERPROFILE%\Desktop\Manga Colorizer.lnk"
pause
