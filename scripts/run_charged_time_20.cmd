@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON_EXE=python"

rem Charged decision time (section 5.10 follow-up). Measured decision time is
rem added to the simulated clock, so run ONE worker at a time and close other
rem heavy programs: CPU contention would inflate the measured times.
rem Record the CPU/OS of this machine in artifacts\charged-time-20\machine.txt.

echo Checking accelerated annealer...
%PYTHON_EXE% -c "import numba, numpy, scipy; print('numba', numba.__version__); print('numpy', numpy.__version__); print('scipy', scipy.__version__)"
if errorlevel 1 (
  echo ERROR: numba is not available. Stopping.
  exit /b 1
)

set "OUT=artifacts\charged-time-20"
if not exist "%OUT%" mkdir "%OUT%"
git rev-parse HEAD > "%OUT%\manifest.txt"
for %%F in (ids-place-smokescreen-x3 sa-toca-ids-place-smokescreen-x3 sa-toca-x3-drift sa-toca-x3-load-x2 sa-toca-x3-extract-1us) do (
  certutil -hashfile "configs\%%F.json" SHA256 >> "%OUT%\manifest.txt"
)
wmic cpu get name > "%OUT%\machine.txt"
ver >> "%OUT%\machine.txt"

echo.
echo === Stage A: base x3, 20 seeds, decision time charged ===
%PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
  --config configs\ids-place-smokescreen-x3.json ^
  --seeds 2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 ^
  --policies sa-toca ps-anneal-alerts ps-anneal-alerts-10ms qiea-ps fog-qiea value-greedy-alerts ^
  --decision-time measured --workers 1 --resume --output "%OUT%"
if errorlevel 1 exit /b 1

echo.
echo === Stage B: shifted conditions, 5 seeds, decision time charged ===
for %%V in (load-x2 extract-1us drift) do (
  echo --- variant %%V ---
  %PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
    --config configs\ids-place-smokescreen-x3.json --variant %%V ^
    --seeds 2 3 4 5 6 ^
    --policies sa-toca sa-toca-own ps-anneal-alerts ps-anneal-alerts-10ms qiea-ps ^
    --decision-time measured --workers 1 --resume --output "%OUT%"
  if errorlevel 1 exit /b 1
)

echo.
echo === Stage C (control): same shifted conditions, decision time NOT charged, 5 seeds ===
for %%V in (load-x2 extract-1us) do (
  %PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
    --config configs\ids-place-smokescreen-x3.json --variant %%V ^
    --seeds 2 3 4 5 6 ^
    --policies sa-toca sa-toca-own ps-anneal-alerts qiea-ps ^
    --decision-time none --workers 2 --resume --output "%OUT%"
  if errorlevel 1 exit /b 1
)

echo Done. Rows are in %OUT%\runs.jsonl
endlocal
