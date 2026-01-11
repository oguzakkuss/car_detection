#!/usr/bin/env python3
"""Verify system setup and dependencies"""

import sys
import importlib
from pathlib import Path


def check_import(module_name, package_name=None):
    """Check if a module can be imported"""
    try:
        importlib.import_module(module_name)
        print(f"✓ {package_name or module_name}")
        return True
    except ImportError:
        print(f"✗ {package_name or module_name} - NOT INSTALLED")
        return False


def check_file(filepath, description):
    """Check if a file exists"""
    if Path(filepath).exists():
        print(f"✓ {description}")
        return True
    else:
        print(f"✗ {description} - NOT FOUND")
        return False


def main():
    """Run setup verification"""
    print("=" * 60)
    print("Stereo Vision Obstacle Detection - Setup Verification")
    print("=" * 60)
    print()
    
    all_ok = True
    
    # Check Python version
    print("Python Version:")
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} - Need 3.10+")
        all_ok = False
    print()
    
    # Check required packages
    print("Required Packages:")
    packages = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('yaml', 'PyYAML'),
        ('scipy', 'scipy'),
        ('filterpy', 'filterpy'),
    ]
    
    for module, package in packages:
        if not check_import(module, package):
            all_ok = False
    print()
    
    # Check ONNX Runtime
    print("ONNX Runtime:")
    has_onnx = check_import('onnxruntime', 'onnxruntime (CPU)')
    if not has_onnx:
        has_onnx = check_import('onnxruntime_gpu', 'onnxruntime-gpu')
    if not has_onnx:
        all_ok = False
    print()
    
    # Check audio backends
    print("Audio Backend (at least one required):")
    has_audio = check_import('sounddevice', 'sounddevice')
    if not has_audio:
        has_audio = check_import('pyaudio', 'pyaudio')
    if not has_audio:
        print("  Warning: No audio backend found. Audio warnings will be disabled.")
    print()
    
    # Check directories
    print("Project Structure:")
    dirs = [
        ('src/stereo', 'Source: stereo module'),
        ('src/detection', 'Source: detection module'),
        ('src/tracking', 'Source: tracking module'),
        ('data/calibration', 'Data: calibration directory'),
        ('logs', 'Logs directory'),
        ('models', 'Models directory'),
    ]
    
    for dirpath, description in dirs:
        if not check_file(dirpath, description):
            all_ok = False
    print()
    
    # Check configuration
    print("Configuration:")
    if not check_file('config.yaml', 'Configuration file'):
        all_ok = False
    print()
    
    # Check model
    print("YOLO Model:")
    model_found = False
    for ext in ['*.onnx']:
        models = list(Path('models').glob(ext))
        if models:
            print(f"✓ Found model: {models[0].name}")
            model_found = True
            break
    
    if not model_found:
        print("✗ No YOLO model found in models/")
        print("  Run: make download-model")
        print("  Or manually download YOLOv8 ONNX model")
        all_ok = False
    print()
    
    # Check calibration
    print("Camera Calibration:")
    calib_file = 'data/calibration/stereo_calibration.npz'
    if not check_file(calib_file, 'Calibration file'):
        print("  Note: Run calibration before first use: python calibrate.py")
    print()
    
    # Summary
    print("=" * 60)
    if all_ok:
        print("✓ All required components are installed!")
        print()
        print("Next steps:")
        if not Path(calib_file).exists():
            print("1. Run calibration: python calibrate.py")
            print("2. Start detection: python main.py")
        else:
            print("1. Start detection: python main.py")
    else:
        print("✗ Some components are missing. Please install required dependencies.")
        print()
        print("Run: pip install -r requirements.txt")
    print("=" * 60)
    
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())

