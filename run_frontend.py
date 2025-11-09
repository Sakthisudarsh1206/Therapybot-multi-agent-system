"""
TherapyBot SLP Launcher
Quick start script for the Streamlit frontend
"""

import subprocess
import sys
import os

def main():
    print("="*70)
    print("🚀 Starting TherapyBot SLP")
    print("="*70)
    print("\nThis will open the chat interface in your browser...")
    print("Press Ctrl+C to stop the application\n")
    
    # Get the frontend directory
    frontend_path = os.path.join(os.path.dirname(__file__), "frontend", "app.py")
    
    # Run streamlit
    try:
        subprocess.run([
            sys.executable,
            "-m",
            "streamlit",
            "run",
            frontend_path,
            "--server.port=8501",
            "--server.headless=false",
            "--browser.gatherUsageStats=false"
        ])
    except KeyboardInterrupt:
        print("\n\n👋 TherapyBot stopped. Take care!")

if __name__ == "__main__":
    main()
