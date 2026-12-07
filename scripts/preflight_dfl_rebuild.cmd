@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON_EXE=python"
%PYTHON_EXE% -c "from pathlib import Path; paths=[Path('artifacts/value-data'),Path('artifacts/models/value-gbm.pkl'),Path('artifacts/models/dfl.json')]; [print(('FOUND  ' if p.exists() else 'MISSING ')+str(p)) for p in paths]"
echo.
echo DFL evaluation must not start until value-data and model checkpoints are present.
echo If they are missing, regenerate value-data first, then train GBM, then train DFL.
endlocal
