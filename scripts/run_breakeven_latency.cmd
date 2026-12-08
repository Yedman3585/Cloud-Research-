@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON_EXE=python"

rem Break-even decision latency: fixed delay charged to the simulated clock.
rem Fixed delays are machine-independent, so two workers are fine.

%PYTHON_EXE% -c "import numba, numpy, scipy; print('numba', numba.__version__)"
if errorlevel 1 (
  echo ERROR: numba is not available. Stopping.
  exit /b 1
)

set "OUT=artifacts\breakeven-latency"
if not exist "%OUT%" mkdir "%OUT%"
git rev-parse HEAD > "%OUT%\manifest.txt"
for %%F in (ids-place-smokescreen-x3 sa-toca-ids-place-smokescreen-x3 sa-toca-x3-drift sa-toca-x3-load-x2 sa-toca-x3-extract-1us) do (
  certutil -hashfile "configs\%%F.json" SHA256 >> "%OUT%\manifest.txt"
)
wmic cpu get name > "%OUT%\machine.txt"
ver >> "%OUT%\machine.txt"

echo === x3, 20 seeds, fixed delays ===
%PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
  --config configs\ids-place-smokescreen-x3.json ^
  --seeds 2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 ^
  --policies ps-anneal-alerts ^
  --decision-time 0.002 0.005 0.01 0.02 0.035 0.05 ^
  --workers 2 --resume --output "%OUT%"
if errorlevel 1 exit /b 1

echo === shifted conditions, 5 seeds, fixed delays ===
for %%V in (load-x2 extract-1us drift) do (
  %PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
    --config configs\ids-place-smokescreen-x3.json --variant %%V ^
    --seeds 2 3 4 5 6 ^
    --policies ps-anneal-alerts ^
    --decision-time 0.002 0.005 0.01 0.02 0.035 0.05 ^
    --workers 2 --resume --output "%OUT%"
  if errorlevel 1 exit /b 1
)
echo Done. Rows are in %OUT%\runs.jsonl
endlocal
