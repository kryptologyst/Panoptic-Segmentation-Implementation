#!/usr/bin/env python3
"""
Setup script for panoptic segmentation project.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False


def check_python_version() -> bool:
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def install_dependencies() -> bool:
    """Install project dependencies."""
    print("\n📦 Installing dependencies...")
    
    # Install basic requirements
    if not run_command("pip install -r requirements.txt", "Installing basic dependencies"):
        return False
    
    # Install Detectron2
    system = platform.system().lower()
    if system == "linux":
        detectron2_cmd = "pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.2/index.html"
    elif system == "darwin":  # macOS
        detectron2_cmd = "pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cpu/torch2.2/index.html"
    else:  # Windows
        detectron2_cmd = "pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.2/index.html"
    
    if not run_command(detectron2_cmd, "Installing Detectron2"):
        print("⚠️  Detectron2 installation failed. You may need to install it manually.")
        print("   Visit: https://detectron2.readthedocs.io/en/latest/tutorials/install.html")
    
    return True


def create_directories() -> bool:
    """Create necessary directories."""
    print("\n📁 Creating directories...")
    
    directories = [
        "data/input",
        "data/output", 
        "models",
        "logs",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True


def run_tests() -> bool:
    """Run the test suite."""
    print("\n🧪 Running tests...")
    
    if not run_command("python -m pytest tests/ -v", "Running test suite"):
        print("⚠️  Some tests failed. Check the output above for details.")
        return False
    
    return True


def main():
    """Main setup function."""
    print("🚀 Setting up Panoptic Segmentation Project")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Setup failed during dependency installation")
        sys.exit(1)
    
    # Run tests
    run_tests()
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Test the CLI: python cli.py --synthetic --output test_result.jpg")
    print("2. Launch web app: streamlit run web_app/app.py")
    print("3. Check the README.md for detailed usage instructions")
    
    print("\n🔧 Configuration:")
    print("- Edit config/config.yaml to customize settings")
    print("- Place input images in data/input/")
    print("- Output images will be saved to data/output/")


if __name__ == "__main__":
    main()
