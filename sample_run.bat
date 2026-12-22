@echo off
call venv\Scripts\activate.bat || (echo Run setup.ps1 first & exit /b 1)
python -m pipeline.orchestrator "A calm ocean at dawn" -d 0.2 --offline --backend local --skip-audio
