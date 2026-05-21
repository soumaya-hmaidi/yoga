@echo off
if not exist "venv\" python -m venv venv
call venv\Scripts\activate.bat
pip install -r requirements.txt --quiet
streamlit run app\app.py
pause
