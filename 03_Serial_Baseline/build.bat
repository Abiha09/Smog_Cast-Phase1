@echo off
REM Windows with MinGW-w64 g++ (VS Code):  build.bat
g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra serial.cpp -o serial.exe || exit /b 1
g++ -O2 -std=c++17 scripts\membw.cpp -o membw.exe || exit /b 1
echo built: serial.exe  membw.exe
