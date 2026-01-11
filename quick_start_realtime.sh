#!/bin/bash
# Quick start script for real-time camera testing

echo "=========================================="
echo "Real-Time Camera Setup"
echo "=========================================="
echo ""

# Activate virtual environment
source venv/bin/activate

echo "Step 1: Detecting cameras..."
python detect_cameras.py

echo ""
echo "Step 2: Configuring for real-time..."
echo "Setting replay.enabled = false in config.yaml"
python3 -c "
import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

config['replay']['enabled'] = False

with open('config.yaml', 'w') as f:
    yaml.safe_dump(config, f, indent=2, default_flow_style=False)

print('✅ Config updated: replay.enabled = false')
"

echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo ""
echo "Option 1: Mono camera (single camera, no depth)"
echo "  Edit config.yaml and set: camera_indices: [1, 1]"
echo "  Then run: python main.py"
echo ""
echo "Option 2: Setup with helper script"
echo "  python setup_realtime_cameras.py"
echo ""
echo "Option 3: Manual setup"
echo "  Edit config.yaml:"
echo "    - Set camera_indices: [left_index, right_index]"
echo "    - Set replay.enabled: false"
echo "  Then run: python main.py"
echo ""
echo "Note: For stereo vision, you'll need to calibrate:"
echo "  python calibrate.py"
echo ""


