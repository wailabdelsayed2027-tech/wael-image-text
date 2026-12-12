@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==============================================
echo   Wael Abdel Sayed - Image Text Separator
echo ==============================================
python --version >nul 2>&1
if errorlevel 1 (
  echo Python is not installed. Install it from https://www.python.org/downloads/
  echo and tick "Add Python to PATH" during setup.
  pause
  exit /b
)
if not exist ".installed" (
  echo Installing required packages - first time only...
  python -m pip install --upgrade pip
  python -m pip install streamlit opencv-python scikit-image pillow python-docx pytesseract arabic-reshaper python-bidi pandas
  if errorlevel 1 (
    echo Package install failed. Check your internet connection and run again.
    pause
    exit /b
  )
  echo ok> ".installed"
)
python wael_image_text_desktop.py
pause
