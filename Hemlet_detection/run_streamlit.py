"""Runner script to launch Streamlit dashboard UI."""

import sys
import subprocess

if __name__ == "__main__":
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py"]
    print(f"Starting Streamlit dashboard on http://localhost:8501 ...")
    subprocess.run(cmd)
