# 🍎 M1/M2/M3 Mac Quick Reference

This is your quick reference for running the Stereo Vision Obstacle Detection System on Apple Silicon Macs.

## ⚡ Super Quick Start (5 Minutes)

```bash
# 1. Run automated installer
./install_m1.sh

# 2. Activate environment
source venv/bin/activate

# 3. Update camera indices in config.yaml
# Edit: cameras.camera_indices: [0, 1]

# 4. Calibrate
python calibrate.py

# 5. Run!
python main.py
```

## 📋 Key Points for M1 Mac

### ✅ What Works Well
- ✓ CPU inference via Apple's Accelerate framework (optimized)
- ✓ All OpenCV operations (may use Metal acceleration)
- ✓ Audio warnings via sounddevice
- ✓ Real-time performance: 10-15 FPS (M1), 15-20 FPS (M1 Pro/Max/M2/M3)

### ⚠️ What's Different from NVIDIA Systems
- ✗ No CUDA/GPU support (M1 doesn't have NVIDIA GPU)
- ✗ No FP16 inference (CPU-based)
- ✓ But: Apple's Accelerate framework provides good CPU performance

### 🎯 Optimal Settings for M1 Mac

Your `config.yaml` is already configured with optimal settings:

```yaml
detection:
  use_gpu: false    # Correct for M1
  fp16: false       # Correct for M1 CPU
  model_path: "models/yolov8n.onnx"  # Use nano for speed

stereo:
  processing_resolution:
    width: 960      # Good balance
    height: 540
```

## 🚀 Performance Expectations

| Mac Model | Expected FPS | Notes |
|-----------|--------------|-------|
| M1 (8-core) | 10-15 FPS | Good for development |
| M1 Pro/Max | 15-18 FPS | More CPU cores help |
| M2/M3 | 15-20 FPS | Best performance |

## 🔧 Quick Troubleshooting

### Issue: "Camera not found"
```bash
# Find your cameras
python3 -c "import cv2; [print(f'Camera {i}: {cv2.VideoCapture(i).isOpened()}') for i in range(5)]"

# Update config.yaml with correct indices
```

### Issue: Audio not working
```bash
brew install portaudio
pip install --no-cache-dir sounddevice
```

### Issue: Low FPS
1. Use YOLOv8n (not YOLOv8s or larger)
2. Lower resolution:
   ```yaml
   stereo:
     processing_resolution:
       width: 640
       height: 360
   ```
3. Disable WLS filter:
   ```yaml
   stereo:
     wls_filter:
       enabled: false
   ```

### Issue: Python architecture warning
```bash
# Check if running native ARM64
python3 -c "import platform; print(platform.machine())"
# Should output: arm64

# If it says x86_64, install ARM64 Python:
arch -arm64 brew install python@3.10
```

## 📦 What's Installed

The `requirements.txt` includes:
- `onnxruntime` (not onnxruntime-gpu) - Uses Accelerate
- `sounddevice` (not pyaudio) - Better M1 support
- ARM64-optimized wheels for numpy, opencv, torch

## 📚 Documentation

- **INSTALL_M1.md** - Detailed M1 installation guide
- **QUICKSTART.md** - General quick start
- **README.md** - Full documentation

## 🎮 Keyboard Controls

When running `python main.py`:
- **Q** - Quit
- **A** - Toggle audio
- **R** - Reset trackers

## 📊 Checking Performance

After running:
```bash
# Check logs
cat logs/telemetry_*.json | grep fps

# Or use Python
python3 << EOF
import json, glob
files = glob.glob('logs/telemetry_*.json')
if files:
    with open(files[-1]) as f:
        data = json.load(f)
        fps = [d['fps'] for d in data]
        print(f"Average FPS: {sum(fps)/len(fps):.1f}")
EOF
```

## 🆘 Need Help?

1. Check **INSTALL_M1.md** for detailed troubleshooting
2. Run `python verify_setup.py` to check installation
3. Review logs in `logs/` directory
4. Check system.log file

## 🎯 Optimization Checklist

For best M1 performance:
- [ ] Using YOLOv8n model
- [ ] CPU inference enabled (`use_gpu: false`)
- [ ] Processing resolution ≤ 960x540
- [ ] Close other heavy applications
- [ ] Using ARM64 native Python (not Rosetta)
- [ ] Audio warnings working (portaudio installed)

## 🔄 Quick Commands

```bash
# Reinstall everything
./install_m1.sh

# Verify setup
python verify_setup.py

# Calibrate cameras
python calibrate.py

# Run detection
python main.py

# Clean logs
make clean

# Check Python architecture
python3 -c "import platform; print(platform.machine())"
```

---

**Your system is optimized for M1 Mac!** 🎉

All configuration files have been updated for Apple Silicon. Just follow the Super Quick Start above and you're ready to go!

