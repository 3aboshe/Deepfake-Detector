#!/usr/bin/env python3
"""
Simple startup script for Deepfake Detector
Run this file to start the web application
"""

import os
import sys
import subprocess
import webbrowser
import time

def check_dependencies():
    """Check if required packages are installed"""
    try:
        import torch
        import flask
        import cv2
        import numpy
        print("✅ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def start_server():
    """Start the Flask server"""
    print("🚀 Starting Deepfake Detector...")
    
    # Check if app.py exists
    if not os.path.exists("app.py"):
        print("❌ app.py not found. Please run this script from the project directory.")
        return False
    
    # Start the server
    try:
        print("🌐 Starting web server on http://localhost:5000")
        print("📱 Open your browser to view the application")
        print("⏹️  Press Ctrl+C to stop the server")
        print("-" * 50)
        
        # Start the Flask app
        subprocess.run([sys.executable, "app.py"])
        
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return False
    
    return True

def main():
    """Main function"""
    print("=" * 50)
    print("🤖 Deepfake Detector - Startup Script")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Start server
    start_server()

if __name__ == "__main__":
    main()
