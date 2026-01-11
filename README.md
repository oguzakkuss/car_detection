# Stereo Vision Obstacle Detection System

A real-time stereo vision system for detecting and warning about roadway obstacles (pedestrians, bicycles, cars, and other vehicles) using depth estimation and audio alerts.

## Overview

This system uses a stereo camera pair (30 cm baseline) to estimate depth and detect obstacles in real-time. It provides context-aware audio warnings when proximity or Time-to-Collision (TTC) thresholds are violated.

### Key Features

- **Real-time Stereo Depth Estimation**: SGBM-based dense disparity computation with WLS filtering
- **Object Detection**: YOLO-based detection (ONNX) for person, bicycle, car, motorcycle, truck
- **Multi-Object Tracking**: SORT tracker with Kalman filtering
- **Depth-Detection Fusion**: Associates depth with tracked objects for distance estimation
- **Risk Assessment**: Distance and TTC-based warning system with hysteresis
- **Audio Warnings**: Tone-based alerts with three risk levels (Near, Close, Critical)
- **Visual Debug UI**: Real-time overlay with bounding boxes, distances, and FPS
- **Event Logging**: CSV/JSON logging for detections and warnings

### System Architecture

```
Stereo Cameras → Rectification → Depth Estimation (SGBM)
                                        ↓
Left Camera → Object Detection (YOLO) → Tracking (SORT) → Fusion → Risk Assessment → Audio Warning
                                                                                    ↓
                                                                               UI Overlay
                                                                                    ↓
                                                                               Logging
```

## Hardware Requirements

### Cameras
- 2× 720p USB webcams (UVC compatible)
- Fixed 300mm (30cm) baseline mounting
- Field of view: 60-90°
- Global shutter preferred (but rolling shutter works)

### Compute
- Laptop with NVIDIA GPU (recommended) or strong CPU
- Minimum 16GB RAM
- USB 3.0 ports for cameras

### Mounting
- Rigid mounting bar (30cm)
- Windshield/dashboard mount (suction or adhesive)
- Vibration damping recommended

### Calibration
- Checkerboard pattern (9×6 internal corners recommended)
- Square size: 25mm (configurable)
- A4 or A3 paper size

## Software Requirements

- Python 3.10 or higher
- OpenCV 4.8+
- ONNX Runtime (GPU or CPU)
- NumPy, SciPy, FilterPy
- PyYAML
- sounddevice or pyaudio (for audio)

See `requirements.txt` for complete list.

## Installation

### Quick Installation

```bash
cd car_detection

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Platform-Specific Notes

**Apple Silicon (M1/M2/M3) Mac Users**: 
- See **[INSTALL_M1.md](INSTALL_M1.md)** for detailed M1-specific instructions
- The `requirements.txt` is already optimized for Apple Silicon
- Use CPU inference (no CUDA support on M1)

**Linux/Windows with NVIDIA GPU**:
- To use GPU acceleration, edit `requirements.txt`:
  - Change `onnxruntime==1.16.3` to `onnxruntime-gpu==1.16.3`
  - Ensure CUDA 11.x or 12.x is installed
- Update `config.yaml`: Set `detection.use_gpu: true` and `fp16: true`

**CPU-Only Systems**:
- Default installation works out of the box
- Expect 8-12 FPS on modern CPUs

### 4. Download YOLO Model

Download a YOLOv8 ONNX model and place it in the `models/` directory:

```bash
# Using ultralytics package:
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx')"
mv yolov8n.onnx models/
```

Or download pre-exported models from the [Ultralytics repository](https://github.com/ultralytics/ultralytics).

### 5. Configure System

Edit `config.yaml` to match your camera indices and preferences:

```yaml
cameras:
  camera_indices: [0, 1]  # Update to match your camera device indices
```

## Usage

### Step 1: Calibrate Cameras

Before first use, calibrate your stereo camera pair:

```bash
python calibrate.py
```

**Instructions**:
1. Print a checkerboard pattern (9×6, 25mm squares by default)
2. Position the pattern in various poses covering the camera view
3. Press **SPACE** to capture each view (capture at least 20 views)
4. Press **C** to compute calibration
5. Calibration will be saved to `data/calibration/stereo_calibration.npz`

### Step 2: Run Detection System

```bash
python main.py
```

**Keyboard Controls**:
- **Q**: Quit
- **A**: Toggle audio warnings on/off
- **R**: Reset trackers

### Replay Mode (Offline Testing)

To test with recorded video:

1. Edit `config.yaml`:
```yaml
replay:
  enabled: true
  video_left: "data/recordings/left.mp4"
  video_right: "data/recordings/right.mp4"
```

2. Run:
```bash
python main.py
```

## Configuration

The `config.yaml` file contains all system parameters:

### Key Parameters

#### Depth Estimation
- `num_disparities`: Disparity search range (must be divisible by 16)
- `block_size`: Matching block size (odd number)
- `depth_range`: Min/max valid depth in meters

#### Object Detection
- `model_path`: Path to YOLO ONNX model
- `confidence_threshold`: Detection confidence threshold (0.4 recommended)
- `target_classes`: Classes to detect (person, bicycle, car, etc.)

#### Risk Assessment
- `near_m`: Near warning threshold (8m default)
- `close_m`: Close warning threshold (5m default)
- `critical_m`: Critical warning threshold (3m default)
- `critical_ttc_s`: Time-to-collision threshold (1.5s default)

#### Audio Warnings
- `volume`: Warning volume (0.0-1.0)
- `enabled`: Enable/disable audio

## Output and Logs

### Event Logs

Events are logged to `logs/events_YYYYMMDD_HHMMSS.csv`:

```csv
timestamp,event_type,track_id,class_name,distance_m,velocity_ms,ttc_s,risk_level,confidence,bbox_x1,bbox_y1,bbox_x2,bbox_y2
```

### Telemetry

Frame-level telemetry is saved to `logs/telemetry_YYYYMMDD_HHMMSS.json`:

```json
{
  "timestamp": 1234567890.123,
  "fps": 15.2,
  "num_detections": 3,
  "num_warnings": 1,
  "processing_time_ms": 65.4
}
```

## Performance

### Target Performance
- **FPS**: ≥10 FPS (target 15-20 FPS)
- **Latency**: ≤120ms end-to-end (stretch: ≤80ms)
- **Detection Accuracy**: mAP@0.5 ≥0.60
- **Range Accuracy**: ±0.5m for 2-10m range

### Optimization Tips

1. **Use GPU**: Enable CUDA for ONNX Runtime
2. **Lower Resolution**: Reduce processing resolution in config
3. **Smaller Model**: Use YOLOv8n (nano) instead of YOLOv8s/m
4. **Disable WLS Filter**: Set `wls_filter.enabled: false`
5. **Reduce Disparities**: Lower `num_disparities` (e.g., 96 or 80)

## Troubleshooting

### Cameras Not Found

- Check camera indices with `ls /dev/video*` (Linux) or Device Manager (Windows)
- Update `camera_indices` in `config.yaml`
- Ensure cameras have different indices

### Low FPS

- Enable GPU support (CUDA)
- Reduce processing resolution
- Use smaller YOLO model (YOLOv8n)
- Disable WLS filtering
- Close other applications

### Poor Depth Quality

- Recalibrate cameras
- Ensure good lighting
- Check stereo baseline (30cm recommended)
- Increase `num_disparities`
- Enable WLS filtering

### False Warnings

- Increase distance thresholds
- Adjust `confidence_threshold` for detection
- Tune `min_hits` for tracking
- Enable rate limiting

### No Audio

- Install `sounddevice`: `pip install sounddevice`
- Check system audio settings
- Verify `audio.enabled: true` in config

## Project Structure

```
car_detection/
├── config.yaml              # Main configuration
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── main.py                 # Main pipeline script
├── calibrate.py            # Calibration tool
├── src/                    # Source code
│   ├── stereo/            # Stereo vision module
│   │   ├── calibration.py
│   │   └── depth_estimator.py
│   ├── detection/         # Object detection
│   │   └── yolo_detector.py
│   ├── tracking/          # Object tracking
│   │   └── sort_tracker.py
│   ├── fusion/            # Depth-detection fusion
│   │   └── depth_fusion.py
│   ├── risk/              # Risk assessment
│   │   └── risk_assessor.py
│   ├── audio/             # Audio warnings
│   │   └── audio_engine.py
│   ├── ui/                # Visualization
│   │   └── visualizer.py
│   └── utils/             # Utilities
│       ├── logger.py
│       └── camera.py
├── data/                   # Data directory
│   ├── calibration/       # Calibration files
│   └── recordings/        # Video recordings
├── logs/                   # Event and telemetry logs
└── models/                 # YOLO models
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ *.py
flake8 src/ *.py
```

### Adding Custom Classes

Edit `config.yaml`:

```yaml
detection:
  target_classes: ["person", "bicycle", "car", "motorcycle", "truck", "bus"]
```

## Known Limitations

- **Lighting**: Performance degrades in low light or night conditions
- **Range**: Effective range 0.7-25m (configurable)
- **Vibration**: Excessive vibration may affect depth quality
- **Occlusion**: Cannot detect fully occluded objects
- **Processing**: Single-threaded pipeline (can be optimized)

## Future Enhancements

- [ ] ROS2 integration
- [ ] Multi-threaded pipeline
- [ ] ByteTrack tracker option
- [ ] Text-to-speech warnings
- [ ] Recording/replay functionality
- [ ] Real-time calibration refinement
- [ ] Side/rear camera support
- [ ] Lane detection integration

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License (or specify your license)

## References

- [YOLOv8](https://github.com/ultralytics/ultralytics)
- [SORT Tracker](https://github.com/abewley/sort)
- [OpenCV Stereo Vision](https://docs.opencv.org/4.x/dd/d53/tutorial_py_depthmap.html)

## Contact

For questions or issues, please open an issue on the repository.

---

**Safety Notice**: This system is for research and development purposes. Do not rely on it as a primary safety system while driving. Always maintain proper attention and follow traffic laws.

