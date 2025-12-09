@echo off
echo ==========================================
echo Starting Emotion-Based Chatbot A/B Testing
echo ==========================================
echo.

echo Checking Python installation...
python --version
echo.

echo Installing/Updating dependencies...
pip install -r requirements.txt
echo.

echo Starting Streamlit application...
echo.
echo The application will open in your default browser.
echo Press Ctrl+C to stop the server.
echo.

streamlit run app.py

pause
