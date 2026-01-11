#!/bin/bash
# Installation script for Apple Silicon (M1/M2/M3) Macs
# Stereo Vision Obstacle Detection System

set -e  # Exit on error

echo "=========================================="
echo "Stereo Vision Obstacle Detection System"
echo "M1/M2/M3 Mac Installation"
echo "=========================================="
echo ""

# Check if running on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo "❌ Error: This script is for macOS only"
    exit 1
fi

# Check if running on Apple Silicon
ARCH=$(uname -m)
if [[ "$ARCH" != "arm64" ]]; then
    echo "⚠️  Warning: Not running on Apple Silicon (detected: $ARCH)"
    echo "This script is optimized for M1/M2/M3 Macs"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check Python version
echo "Checking Python version..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.10+ first:"
    echo "   brew install python@3.10"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
PYTHON_MAJOR=$(python3 -c 'import sys; print(sys.version_info[0])')
PYTHON_MINOR=$(python3 -c 'import sys; print(sys.version_info[1])')

if [[ $PYTHON_MAJOR -eq 3 && $PYTHON_MINOR -ge 10 ]]; then
    echo "✓ Python $PYTHON_VERSION detected"
else
    echo "❌ Python 3.10+ required (found: $PYTHON_VERSION)"
    echo "   Install with: brew install python@3.10"
    exit 1
fi

# Check Homebrew
echo ""
echo "Checking Homebrew..."
if ! command -v brew &> /dev/null; then
    echo "❌ Homebrew not found. Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
else
    echo "✓ Homebrew installed"
fi

# Install portaudio
echo ""
echo "Installing system dependencies..."
if brew list portaudio &>/dev/null; then
    echo "✓ portaudio already installed"
else
    echo "Installing portaudio (required for audio)..."
    brew install portaudio
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment already exists"
    read -p "Remove and recreate? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        python3 -m venv venv
        echo "✓ Virtual environment created"
    else
        echo "Using existing virtual environment"
    fi
else
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install dependencies
echo ""
echo "Installing Python dependencies..."
echo "This may take a few minutes..."
pip install -r requirements.txt

# Check if YOLO model exists
echo ""
echo "Checking YOLO model..."
if ls models/*.onnx 1> /dev/null 2>&1; then
    echo "✓ YOLO model found"
else
    echo "⚠️  YOLO model not found"
    read -p "Download YOLOv8n model now? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Downloading and exporting YOLOv8n..."
        pip install ultralytics
        python3 << EOF
from ultralytics import YOLO
print("Downloading YOLOv8n...")
model = YOLO('yolov8n.pt')
print("Exporting to ONNX...")
model.export(format='onnx', dynamic=False, simplify=True)
print("Done!")
EOF
        mv yolov8n.onnx models/
        echo "✓ Model downloaded and exported"
    else
        echo "⚠️  You'll need to download a YOLO model manually"
        echo "   See INSTALL_M1.md for instructions"
    fi
fi

# Run verification
echo ""
echo "Running setup verification..."
python verify_setup.py

# Summary
echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Configure cameras in config.yaml"
echo "3. Run calibration: python calibrate.py"
echo "4. Start detection: python main.py"
echo ""
echo "For detailed instructions, see:"
echo "  - INSTALL_M1.md (M1-specific guide)"
echo "  - QUICKSTART.md (Quick start guide)"
echo "  - README.md (Full documentation)"
echo ""
echo "Performance tips for M1 Mac:"
echo "  - Use YOLOv8n (fastest) model"
echo "  - Lower processing resolution in config.yaml"
echo "  - Expected FPS: 10-15 on M1, 15-20 on M1 Pro/Max/M2/M3"
echo ""

