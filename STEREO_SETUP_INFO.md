# Stereo Camera Setup Information

## Your Configuration
- **Camera Setup**: Two identical cameras on a linear stick
- **Baseline**: 28 cm (280 mm)
- **Camera Indices**: [1, 3]
- **Resolution**: 1280x720 @ 30 FPS

## Current Settings

### Display Mode: `both`
Both cameras are now displayed side-by-side in the visualization window:
- **Left side**: Left camera feed with detections and overlays
- **Right side**: Right camera feed (raw feed for reference)

### Processing Pipeline
The system processes **both cameras simultaneously**:

1. **Stereo Rectification** (Line 140):
   - Both left and right frames are rectified using calibration
   - This aligns the images for accurate depth estimation

2. **Depth Estimation** (Line 143):
   - Uses **both** rectified images to compute depth/disparity
   - This is the core stereo vision processing

3. **Object Detection** (Line 146):
   - Runs on the left rectified image (standard for stereo)
   - Detections are then fused with depth from both cameras

4. **Visualization** (Line 264-271):
   - Shows both left and right camera feeds
   - Depth map can also be displayed if you change to "depth" mode

## Camera Focus/Intersection

With your linear stick setup (28 cm baseline), both cameras should:
- Have parallel optical axes (good for stereo vision)
- Capture overlapping fields of view
- The intersection area is where depth estimation works best

### To Improve Focus/Alignment:
1. **Run proper calibration**: `python calibrate.py`
   - This will account for any slight misalignment
   - Improves depth estimation accuracy significantly

2. **Visual Alignment Check**:
   - Look at the side-by-side display
   - Objects should appear at similar vertical positions
   - Horizontal offset is normal (parallax)

## Display Mode Options

You can change `display_mode` in `config.yaml`:
- `both`: Side-by-side view (current setting)
- `left`: Left camera only (with overlays)
- `right`: Right camera only
- `depth`: Left camera + depth visualization

## Next Steps for Accurate Depth

1. **Calibrate your stereo pair**:
   ```bash
   python calibrate.py
   ```
   - Print/display a checkerboard pattern
   - Capture 20+ stereo pairs from various angles
   - This will create accurate calibration for your 28cm setup

2. **Test depth accuracy**:
   - Place objects at known distances (e.g., 2m, 5m, 10m)
   - Verify depth readings match actual distances

## Troubleshooting

### If cameras don't show:
- Verify camera indices with: `python detect_cameras.py`
- Make sure both cameras are connected and accessible

### If depth is inaccurate:
- Dummy calibration is not accurate - run proper calibration
- Check camera alignment on the stick
- Verify baseline distance is exactly 28cm

### If processing is slow:
- Reduce resolution in `config.yaml`
- Reduce `processing_resolution` in stereo settings
- Lower `num_disparities` (currently 128)


