@echo off
echo. [1/4] Creating Folders 'Data', 'Models', 'src'...
if not exist "Data" mkdir "Data"
if not exist "Models" mkdir "Models"
if not exist "src" mkdir "src"

echo. [2/4] Creating Python Virtual Environment (.venv)...
python -m venv .venv

echo. [3/4] Installing requirements inside .venv...
call .venv\Scripts\activate
pip install -r requirements.txt

echo. [4/4] Setup complete! 
echo. To activate environment, run: .venv\Scripts\activate
pause
