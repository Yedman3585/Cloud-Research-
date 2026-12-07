@echo off
setlocal
cd /d "%~dp0.."

rem Use the active `python` on PATH: this machine's .venv is Python 3.14
rem without numba, while the user's active interpreter has the JIT packages.
set "PYTHON_EXE=python"

echo Checking that the accelerated annealer is available...
%PYTHON_EXE% -c "import numba, numpy, scipy; print('numba', numba.__version__); print('numpy', numpy.__version__); print('scipy', scipy.__version__)"
if errorlevel 1 (
  echo.
  echo ERROR: numba is not available in this virtual environment.
  echo Stopping: a 50 ms Python-fallback run is not comparable to the paper results.
  exit /b 1
)

if not exist "artifacts\ifogsim-main-20" mkdir "artifacts\ifogsim-main-20"
git rev-parse HEAD > "artifacts\ifogsim-main-20\manifest.txt"
certutil -hashfile "configs\ids-place-smokescreen-x3.json" SHA256 >> "artifacts\ifogsim-main-20\manifest.txt"

echo.
echo Starting 20-seed iFogSim main table. Completed rows are appended after each run.
%PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
  --config configs\ids-place-smokescreen-x3.json ^
  --seeds 2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 ^
  --policies ps-anneal-alerts value-greedy-alerts greedy-v2 sa-toca fog-qiea qiea-ps ps-anneal-oracle-value ^
  --decision-time none --workers 2 --resume ^
  --output artifacts\ifogsim-main-20

endlocal
