@echo off
setlocal EnableExtensions
cd /d "%~dp0.."

if not exist "artifacts\overnight-next" mkdir "artifacts\overnight-next"
echo Started: %date% %time% > "artifacts\overnight-next\run-status.txt"
echo.
echo ================================================================
echo  1/4 PS-window bound: CICIoT x3, seed 2
echo ================================================================
call scripts\run_ps_window_bound.cmd
if errorlevel 1 goto :failed

echo.
echo ================================================================
echo  2/4 iFogSim drift table: 20 seeds
echo ================================================================
call scripts\run_ifogsim_drift20.cmd
if errorlevel 1 goto :failed

echo.
echo ================================================================
echo  3/4 TON-IoT current-config main table: 20 seeds
echo ================================================================
call scripts\run_tonot_main20.cmd
if errorlevel 1 goto :failed

echo.
echo ================================================================
echo  4/4 DFL reproducibility preflight (no training is started)
echo ================================================================
call scripts\preflight_dfl_rebuild.cmd

echo Completed: %date% %time% >> "artifacts\overnight-next\run-status.txt"
echo.
echo ALL OVERNIGHT STEPS COMPLETED.
exit /b 0

:failed
echo Failed: %date% %time% >> "artifacts\overnight-next\run-status.txt"
echo.
echo A STEP FAILED. Earlier JSONL rows are retained; rerun this file to resume.
exit /b 1
