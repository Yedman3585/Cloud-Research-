@echo off
setlocal
cd /d "%~dp0.."
".venv\Scripts\python.exe" scripts\run_smokescreen_bounds.py --config configs\ids-place-smokescreen-x3.json --seed 2 --scope gateway --only fluid --output artifacts\bounds-smokescreen
endlocal
