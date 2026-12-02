# Starts the FastAPI backend and the React frontend in two windows.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\app'; & '$root\.venv\Scripts\python.exe' -m uvicorn app:app --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\app\frontend'; npm start"
Write-Host "Backend: http://127.0.0.1:8000/docs   Frontend: http://localhost:3000"
