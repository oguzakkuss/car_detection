# Quick Start Guide

Get up and running in 5 minutes!

## Prerequisites

- Python 3.10+
- 2× USB cameras (or use replay mode with videos)
- Checkerboard pattern (print from `docs/checkerboard_9x6_25mm.pdf` if available)

## Installation

### For Apple Silicon (M1/M2/M3) Mac Users

**⚠️ See [INSTALL_M1.md](INSTALL_M1.md) for detailed M1-specific instructions**

Quick install:
```bash
# 1. Install portaudio (required for audio on M1)
brew install portaudio

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies (already optimized for M1)
pip install -r requirements.txt

# 4. Download YOLO model
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx')"
mv yolov8n.onnx models/

# 5. Verify setup
python verify_setup.py
```

### For Linux/Windows

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download YOLO model
make download-model

# 4. Verify setup
python verify_setup.py
```

## First Run

### Step 1: Configure Cameras

Edit `config.yaml`:

```yaml
cameras:
  camera_indices: [0, 1]  # Update these!
```

To find your camera indices:
- **Linux**: `ls /dev/video*`
- **Windows**: Check Device Manager
- **macOS**: Try different indices (0, 1, 2, etc.)

### Step 2: Calibrate

```bash
python calibrate.py
```

1. Position checkerboard in view of both cameras
2. Press **SPACE** to capture (20+ captures recommended)
3. Move checkerboard to different positions/angles
4. Press **C** when done to compute calibration

### Step 3: Run Detection

```bash
python main.py
```

**Controls:**
- **Q**: Quit
- **A**: Toggle audio on/off
- **R**: Reset trackers

## Testing Without Cameras (Replay Mode)

1. Place stereo videos in `data/recordings/`:
   - `left.mp4`
   - `right.mp4`

2. Edit `config.yaml`:
```yaml
replay:
  enabled: true
  video_left: "data/recordings/left.mp4"
  video_right: "data/recordings/right.mp4"
```

3. Run:
```bash
python main.py
```

## Troubleshooting

### "Camera not found"
- Check `camera_indices` in config
- Try different indices (0, 1, 2, etc.)
- Ensure cameras are connected

### "Model not found"
```bash
make download-model
```

### "Calibration file not found"
```bash
python calibrate.py
```

### Low FPS
- Use smaller model: `yolov8n.onnx`
- Reduce resolution in config
- Enable GPU (install `onnxruntime-gpu`)

### No audio
```bash
pip install sounddevice
```

## Configuration Tips

### For Best Performance

```yaml
stereo:
  processing_resolution:
    width: 640    # Lower = faster
    height: 360

detection:
  model_path: "models/yolov8n.onnx"  # Use nano model
  use_gpu: true
  fp16: true

stereo:
  wls_filter:
    enabled: false  # Disable for speed
```

### For Best Accuracy

```yaml
stereo:
  processing_resolution:
    width: 960    # Higher = better
    height: 540

  disparity:
    num_disparities: 128  # More disparities
    block_size: 11

  wls_filter:
    enabled: true  # Enable post-filtering

detection:
  model_path: "models/yolov8s.onnx"  # Use small model
  confidence_threshold: 0.5
```

## Next Steps

- Read full documentation: `README.md`
- Adjust thresholds in `config.yaml`
- Check logs in `logs/` directory
- Review event CSV and telemetry JSON

## Support

For detailed information, see:
- `README.md` - Full documentation
- `config.yaml` - All configuration options
- `logs/` - System logs and events

## Common Commands

```bash
make help          # Show all commands
make calibrate     # Run calibration
make run          # Run detection
make clean        # Clean logs
python verify_setup.py  # Verify installation
```

