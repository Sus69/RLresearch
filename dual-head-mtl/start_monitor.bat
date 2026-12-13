@echo off
rem Start the live training monitor (dashboard server + graph snapshotter).
rem Both run detached from this window; close them via Task Manager or:
rem   taskkill /IM python.exe   (careful: kills training runs too)
cd /d "%~dp0"
set PY=C:\Users\manaa\Documents\RLresearch\.venv\Scripts\python.exe

netstat -ano | findstr :8765 | findstr LISTENING >nul
if errorlevel 1 (
  start "viz-server" /min cmd /c ""%PY%" -m http.server 8765 --bind 127.0.0.1"
  echo Dashboard server started on http://localhost:8765/vis.html
) else (
  echo Dashboard server already running on http://localhost:8765/vis.html
)

start "viz-snapshotter" /min cmd /c ""%PY%" -u src\snap_viz.py"
echo Graph snapshotter started: results\snapshots\latest.png refreshes every 5 min,
echo timestamped copies + CHECKPOINT_^<run^>.png on every run completion.
pause
