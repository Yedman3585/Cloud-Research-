@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON_EXE=python"

echo Checking accelerated annealer...
%PYTHON_EXE% -c "import numba, numpy, scipy; print('numba', numba.__version__); print('numpy', numpy.__version__); print('scipy', scipy.__version__)"
if errorlevel 1 exit /b 1

if not exist "artifacts\tonot-ifogsim-current-20" mkdir "artifacts\tonot-ifogsim-current-20"
git rev-parse HEAD > "artifacts\tonot-ifogsim-current-20\manifest.txt"
certutil -hashfile "configs\ids-place-smokescreen-tonot-x3.json" SHA256 >> "artifacts\tonot-ifogsim-current-20\manifest.txt"

echo Starting 20-seed TON-IoT iFogSim main table on the current config.
%PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
  --config configs\ids-place-smokescreen-tonot-x3.json ^
  --seeds 2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 ^
  --policies ps-anneal-alerts value-greedy-alerts greedy-v2 sa-toca fog-qiea qiea-ps ps-anneal-oracle-value ^
  --decision-time none --workers 2 --resume ^
  --output artifacts\tonot-ifogsim-current-20
endlocal
