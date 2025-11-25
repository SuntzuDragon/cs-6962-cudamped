@echo off
REM Overnight Benchmark Runner
REM Run this with Administrator privileges before going to sleep!

echo ====================================================================
echo OVERNIGHT GPU BENCHMARK - Extended Power Cap Sweep
echo ====================================================================
echo.
echo This will test 7 power caps (100, 125, 150, 175, 200, 250, 285W) across all precisions
echo Estimated time: ~2.5 hours (5 iterations per config for smoother results)
echo.
echo IMPORTANT: Make sure you are running this as Administrator!
echo.
pause

REM Activate virtual environment and run
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python scripts\overnight_benchmark.py

echo.
echo ====================================================================
echo Benchmark complete! Check the results directory.
echo ====================================================================
pause
