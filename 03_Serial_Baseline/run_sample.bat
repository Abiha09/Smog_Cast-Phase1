@echo off
REM Build + self-test + run the 64x64 reference case + compare with the shipped reference output
call build.bat || exit /b 1
serial.exe --selftest || exit /b 1
serial.exe --data data\SmogCast_Dataset --out my_output || exit /b 1
python verify\compare_outputs.py sample_output my_output 1e-9 1e-9
