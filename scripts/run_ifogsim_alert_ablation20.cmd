@echo off
setlocal EnableExtensions
cd /d "%~dp0.."
set "PYTHON_EXE=python"
set "OUT=artifacts\ifogsim-alert-ablation-20"
set "SEEDS=2 3 4 5 6 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41"

if not exist "%OUT%" mkdir "%OUT%"
echo Started: %date% %time% > "%OUT%\run-status.txt"

echo Checking numba, SciPy, and compiled iFogSim driver...
%PYTHON_EXE% -c "import sys; sys.path.insert(0,'src'); import numba, scipy; from fogids import bridge; j=bridge._ifogsim(); assert (j.CLASSES/'org/fogids/IdsStaged.class').is_file(); print('numba',numba.__version__,'scipy',scipy.__version__,'iFogSim driver OK')"
if errorlevel 1 goto :failed

%PYTHON_EXE% -c "import hashlib, pathlib, subprocess; out=pathlib.Path('%OUT%')/'manifest.txt'; rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(); cfg=['configs/ids-place-smokescreen-x3.json','configs/sa-toca-x3-drift.json']; out.write_text('git_revision='+rev+'\n'+'\n'.join(p+' sha256='+hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in cfg)+'\n',encoding='utf-8')"
if errorlevel 1 goto :failed

echo.
echo ================================================================
echo  1/2 Base x3: PS annealer without alert evidence, 20 seeds
echo ================================================================
%PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
  --config configs\ids-place-smokescreen-x3.json --seeds %SEEDS% ^
  --policies ps-anneal --decision-time none --workers 1 --resume ^
  --output "%OUT%\base"
if errorlevel 1 goto :failed

echo.
echo ================================================================
echo  2/2 Drift: PS annealer without alert evidence, 20 seeds
echo ================================================================
%PYTHON_EXE% scripts\smokescreen_ifogsim.py ^
  --config configs\ids-place-smokescreen-x3.json --variant drift --seeds %SEEDS% ^
  --policies ps-anneal --decision-time none --workers 1 --resume ^
  --output "%OUT%\drift"
if errorlevel 1 goto :failed

echo Completed: %date% %time% >> "%OUT%\run-status.txt"
echo.
echo ALERT-EVIDENCE ABLATION COMPLETED.
exit /b 0

:failed
echo Failed: %date% %time% >> "%OUT%\run-status.txt"
echo.
echo A STEP FAILED. Completed JSONL rows remain; rerun this file to resume.
exit /b 1
