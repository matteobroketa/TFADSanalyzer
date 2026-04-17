Param(
    [string]$PythonExe = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python executable not found: $PythonExe"
}

Write-Host "[1/3] Installing PyInstaller (if needed)..."
& $PythonExe -m pip install pyinstaller | Out-Host

Write-Host "[2/3] Building TFADS-Analysis executable..."
& $PythonExe -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --onefile `
    --name "TFADS-Analysis" `
    --collect-submodules "pyqtgraph" `
    --collect-submodules "matplotlib.backends" `
    tfads\app.py | Out-Host

Write-Host "[3/3] Build completed."
if (Test-Path "dist\TFADS-Analysis.exe") {
    Write-Host "Executable: dist\TFADS-Analysis.exe"
} else {
    Write-Warning "Expected executable not found in dist\."
}
