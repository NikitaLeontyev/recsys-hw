@echo off
setlocal
cd /d "%~dp0"
if not exist "data\user_ratings.gz" (
    echo Put user_ratings.gz and item_meta.gz into hw2\data first.
    goto fail
)
if not exist "data\item_meta.gz" (
    echo Missing data\item_meta.gz.
    goto fail
)
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 py -3.11 -m venv .venv
    if errorlevel 1 python -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m ipykernel install --sys-prefix --name zen-hw2 --display-name "Python (zen-hw2)"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=zen-hw2 experiments.ipynb
if errorlevel 1 goto fail
echo.
echo SUCCESS: experiments.ipynb has been executed and saved.
pause
exit /b 0
:fail
echo.
echo ERROR: see the messages above. Send the error text for troubleshooting.
pause
exit /b 1
