@echo off
REM Bandwidth Benchmark Rerun
REM Reruns only bandwidth benchmarks (FP32 and FP16) and updates existing CSV

echo ====================================================================
echo BANDWIDTH BENCHMARK RERUN
echo ====================================================================
echo.
echo This will rerun bandwidth benchmarks only (FP32 and FP16)
echo and update results\20251125_015902_overnight_9caps\raw_data.csv
echo.
echo Estimated time: ~30 minutes
echo.
echo IMPORTANT: Make sure you are running this as Administrator!
echo.
pause

REM Activate virtual environment and run
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python rerun_bandwidth_only.py

echo.
echo ====================================================================
echo Bandwidth rerun complete! CSV has been updated.
echo ====================================================================
pause

