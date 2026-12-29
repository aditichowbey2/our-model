@echo off
rem Windows: double click on this file, or type  .\run.bat  in the terminal. One start does everything.
rem .\run.bat --test = a short test of the whole program
rem The first start installs the libraries. After a stop, start it again and it continues.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3 -m venv .venv || python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
    echo STOP: Python was not found. Please install Python 3.11 or newer from https://www.python.org/downloads/
    goto end
)
.venv\Scripts\python.exe steps\install.py
if errorlevel 1 goto end
.venv\Scripts\python.exe main.py %*
:end
pause
