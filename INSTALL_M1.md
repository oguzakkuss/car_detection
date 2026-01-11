# Installation Guide for Apple Silicon (M1/M2/M3) Macs

This guide provides specific instructions for setting up the stereo vision system on Apple Silicon Macs.

## Prerequisites

- macOS 11.0 (Big Sur) or later
- Python 3.10+ (ARM64 native version recommended)
- Homebrew package manager
- Xcode Command Line Tools

## Step 1: Install Homebrew (if not already installed)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

## Step 2: Install System Dependencies

```bash
# Install portaudio for audio support
brew install portaudio

# Install Python 3.10+ (ARM64 native)
brew install python@3.10

# Verify Python is ARM64
python3 --version
file $(which python3)  # Should show "arm64"
```

## Step 3: Create Virtual Environment

```bash
cd /Users/oguzakkus/Desktop/car_detection

# Use ARM64 native Python
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

## Step 4: Upgrade pip and setuptools

```bash
pip install --upgrade pip setuptools wheel
```

## Step 5: Install Dependencies

The `requirements.txt` file has been optimized for Apple Silicon:

```bash
pip install -r requirements.txt
```

### Expected Installation Notes:

- **numpy**: Will use Apple's Accelerate framework (optimized for ARM64)
- **opencv-python**: ARM64 wheel available, may use Metal acceleration
- **onnxruntime**: Will use Apple's Accelerate framework for CPU inference
- **torch/torchvision**: ARM64 optimized versions install automatically
- **sounddevice**: Preferred audio backend for M1 Macs

### If You Encounter Issues:

**Problem**: `sounddevice` installation fails
```bash
# Ensure portaudio is installed
brew install portaudio

# Reinstall sounddevice
pip install --no-cache-dir sounddevice
```

**Problem**: OpenCV import error
```bash
# Install dependencies
brew install cmake pkg-config

# Reinstall opencv
pip uninstall opencv-python opencv-contrib-python
pip install opencv-python opencv-contrib-python
```

**Problem**: NumPy/SciPy errors
```bash
# Install with pre-built wheels
pip install --upgrade --force-reinstall numpy scipy
```

## Step 6: Download YOLO Model

```bash
# Install ultralytics
pip install ultralytics

# Export YOLOv8 to ONNX
python3 << EOF
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', dynamic=False, simplify=True)
EOF

# Move model to models directory
mv yolov8n.onnx models/
```

## Step 7: Verify Installation

```bash
python verify_setup.py
```

## Performance Optimization for M1/M2/M3

### Apple Silicon Specific Settings

The default `config.yaml` is already configured for M1 Macs:

```yaml
detection:
  use_gpu: false    # M1 doesn't support CUDA
  fp16: false       # CPU inference doesn't use FP16
```

### Expected Performance

**M1 Mac (8-core)**:
- YOLO inference: 30-50ms (CPU)
- SGBM depth: 40-60ms
- Total pipeline: 10-15 FPS

**M1 Pro/Max/Ultra** or **M2/M3**:
- Better performance due to more CPU cores
- Expected: 15-20 FPS

### Performance Tips

1. **Use YOLOv8n (nano)**: Smallest and fastest model
   ```yaml
   detection:
     model_path: "models/yolov8n.onnx"
   ```

2. **Lower processing resolution**:
   ```yaml
   stereo:
     processing_resolution:
       width: 640
       height: 360
   ```

3. **Reduce disparity range**:
   ```yaml
   stereo:
     disparity:
       num_disparities: 96  # Lower = faster
   ```

4. **Disable WLS filter** (for speed):
   ```yaml
   stereo:
     wls_filter:
       enabled: false
   ```

## Camera Setup on macOS

### Finding Camera Indices

macOS cameras typically start at index 0:
- Built-in FaceTime camera: 0
- First USB camera: 1
- Second USB camera: 2

```bash
# Test camera access
python3 << EOF
import cv2
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera {i}: Available")
        cap.release()
    else:
        print(f"Camera {i}: Not available")
EOF
```

### Camera Permissions

macOS requires camera permissions:

1. First run will prompt for camera access
2. Allow access in System Preferences → Security & Privacy → Camera
3. Grant access to Terminal or your Python application

## Known Issues on Apple Silicon

### Issue: "ImportError: No module named 'cv2'"

**Solution**:
```bash
pip uninstall opencv-python opencv-contrib-python
pip install opencv-python opencv-contrib-python
```

### Issue: "Symbol not found" errors with NumPy/SciPy

**Solution**: Ensure you're using ARM64 native Python, not Rosetta:
```bash
# Check architecture
python3 -c "import platform; print(platform.machine())"
# Should output: arm64
```

If it says `x86_64`, you're using Rosetta. Install ARM64 native Python:
```bash
arch -arm64 brew install python@3.10
```

### Issue: Audio warnings not working

**Solution**:
```bash
# Install portaudio
brew install portaudio

# Reinstall sounddevice
pip install --no-cache-dir sounddevice

# Test audio
python3 -c "import sounddevice; print(sounddevice.query_devices())"
```

### Issue: Low FPS / High latency

**Optimization**:
1. Ensure you're not running under Rosetta
2. Close other applications (especially Chrome/browsers)
3. Use Activity Monitor to check CPU usage
4. Lower processing resolution
5. Use YOLOv8n model

## Running the System

```bash
# 1. Calibrate (first time only)
python calibrate.py

# 2. Run detection
python main.py

# 3. Monitor performance
# Press Q to quit, check logs/telemetry_*.json for FPS stats
```

## Benchmarking

To test performance on your M1 Mac:

```bash
# Run with logging
python main.py --log-level DEBUG

# After running, check average FPS
python3 << EOF
import json
with open('logs/telemetry_*.json', 'r') as f:
    data = json.load(f)
    fps_values = [frame['fps'] for frame in data]
    print(f"Average FPS: {sum(fps_values)/len(fps_values):.2f}")
EOF
```

## Additional Resources

- [Apple Silicon Python Guide](https://developer.apple.com/documentation/apple-silicon)
- [ONNX Runtime on macOS](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- [OpenCV on Apple Silicon](https://github.com/opencv/opencv/wiki/Mac)

## Getting Help

If you encounter issues specific to M1 Mac:
1. Check this guide first
2. Verify Python architecture: `python3 -c "import platform; print(platform.machine())"`
3. Check installed packages: `pip list`
4. Review system logs: `Console.app`

---

**Note**: This system is optimized for CPU inference on Apple Silicon. While performance is good, it won't match NVIDIA GPU performance on comparable systems. For best results, use the performance optimization tips above.

