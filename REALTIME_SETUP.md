# Real-Time Camera Setup Guide

This guide will help you set up and test the system with real-time cameras.

## Quick Start

### Step 1: Detect Your Cameras

First, let's see what cameras are available on your system:

```bash
source venv/bin/activate
python detect_cameras.py
```

This will show you:
- All available camera indices (usually 0, 1, 2, etc.)
- Camera resolution and FPS
- How many cameras you have

### Step 2: Setup Camera Configuration

You have two options:

#### Option A: Quick Setup (Recommended)
```bash
python setup_realtime_cameras.py
```

This interactive script will:
- Detect your cameras automatically
- Help you configure mono or stereo mode
- Update `config.yaml` automatically

#### Option B: Manual Setup

Edit `config.yaml`:

```yaml
cameras:
  camera_indices: [0, 1]  # Change these to your camera indices
  resolution:
    width: 1280
    height: 720
  fps: 30

replay:
  enabled: false  # Make sure this is false for real-time
```

### Step 3: Choose Your Mode

#### Mono Camera Mode (Single Camera)

If you only have one camera, you can test object detection without depth:

```bash
# Setup mono mode
python setup_realtime_cameras.py
# Choose option 1 (Mono camera mode)
```

**Note:** Mono mode won't provide accurate depth estimation, but you can still:
- Test object detection
- See bounding boxes and labels
- Test the tracking system

#### Stereo Camera Mode (Two Cameras)

For full stereo vision with depth estimation:

1. **Setup cameras:**
   ```bash
   python setup_realtime_cameras.py
   # Choose option 2 (Stereo cameras)
   ```

2. **Calibrate your stereo cameras:**
   ```bash
   python calibrate.py
   ```
   
   Follow the calibration instructions:
   - Print a checkerboard pattern (or display on screen)
   - Capture at least 20-30 stereo image pairs
   - The calibration file will be saved automatically

3. **Run the system:**
   ```bash
   python main.py
   ```

### Step 4: Run Real-Time Detection

Once configured, start the system:

```bash
source venv/bin/activate
python main.py
```

**Controls:**
- Press `q` to quit
- Press `space` to pause/unpause
- The system will show:
  - Left camera feed
  - Detected objects with bounding boxes
  - Depth information (if stereo calibrated)
  - Audio warnings (if objects are too close)

## Troubleshooting

### Camera Not Detected

1. **Check permissions:**
   - macOS: System Preferences > Privacy & Security > Camera
   - Grant permission to Terminal/Python

2. **Check if another app is using the camera:**
   - Close Zoom, FaceTime, Photo Booth, etc.

3. **Try different indices:**
   - Your built-in camera is usually index `0`
   - External USB cameras might be `1`, `2`, etc.
   - Use `python detect_cameras.py` to find available indices

### Calibration Required Error

If you see "Calibration file not found":

**For mono testing (without depth):**
- The system currently requires calibration even for mono mode
- You can create a dummy calibration file (see below)

**For stereo vision:**
- You MUST calibrate: `python calibrate.py`

### Camera Preview

To test a specific camera without running the full system:

```bash
python detect_cameras.py 0  # Preview camera 0
python detect_cameras.py 1  # Preview camera 1
```

## Configuration Options

### Camera Settings in config.yaml

```yaml
cameras:
  camera_indices: [0, 1]      # Left and right camera indices
  resolution:
    width: 1280                # Camera resolution
    height: 720
  fps: 30                      # Target FPS
  baseline_mm: 300            # Distance between cameras (for stereo)
```

### Adjusting Detection Sensitivity

```yaml
detection:
  confidence_threshold: 0.4   # Lower = more detections (also more false positives)
  nms_threshold: 0.5          # Non-maximum suppression threshold
  target_classes:              # Classes to detect
    - "person"
    - "bicycle"
    - "car"
    - "motorcycle"
    - "truck"
```

## Tips for Best Results

1. **Lighting:** Ensure good lighting for better detection
2. **Camera Position:** 
   - For stereo: Keep cameras at same height, parallel to each other
   - Mount cameras securely to avoid movement
3. **Calibration Quality:**
   - Take calibration images from various angles
   - Ensure checkerboard is clearly visible
   - Use 20-30+ image pairs for better accuracy
4. **Performance:**
   - Lower resolution (e.g., 640x480) = faster processing
   - Higher resolution = better detection quality
   - Adjust based on your hardware

## Next Steps

After getting cameras working:
- Test object detection accuracy
- Calibrate stereo cameras for depth estimation
- Test audio warnings at different distances
- Fine-tune risk thresholds in `config.yaml`

## Need Help?

- Check the logs: `system.log`
- Verify camera indices: `python detect_cameras.py`
- Test single camera: `python detect_cameras.py 0`


