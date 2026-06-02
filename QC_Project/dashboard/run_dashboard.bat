@echo off
cd /d "%~dp0"
echo Starting Agrocel Industrial AI Control Center...
python -m streamlit run 🏭_Plant_Health_Overview.py --server.port 8501
pause
