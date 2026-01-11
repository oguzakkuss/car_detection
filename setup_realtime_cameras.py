#!/usr/bin/env python3
"""Setup script for real-time camera configuration"""

import yaml
import os
import sys
from pathlib import Path

def setup_mono_camera(camera_index: int = 0, config_path: str = "config.yaml"):
    """Setup for single camera (mono mode) - useful for testing"""
    print(f"\nSetting up mono camera mode (using camera {camera_index} for both streams)...")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set same camera for both left and right (mono mode)
    config['cameras']['camera_indices'] = [camera_index, camera_index]
    
    # Disable replay mode
    config['replay']['enabled'] = False
    
    # Save config
    with open(config_path, 'w') as f:
        yaml.safe_dump(config, f, indent=2, default_flow_style=False)
    
    print(f"✅ Config updated:")
    print(f"   camera_indices: [{camera_index}, {camera_index}]")
    print(f"   replay.enabled: False")
    print(f"\n⚠️  Note: Mono mode won't provide accurate depth estimation.")
    print(f"   You can still test object detection without depth.")
    
    return True


def setup_stereo_cameras(left_index: int, right_index: int, config_path: str = "config.yaml"):
    """Setup for stereo cameras"""
    print(f"\nSetting up stereo cameras (Left: {left_index}, Right: {right_index})...")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set stereo camera indices
    config['cameras']['camera_indices'] = [left_index, right_index]
    
    # Disable replay mode
    config['replay']['enabled'] = False
    
    # Check if calibration exists
    calib_file = config['stereo']['calibration_file']
    if not Path(calib_file).exists():
        print(f"\n⚠️  WARNING: Calibration file not found: {calib_file}")
        print(f"   You need to calibrate your stereo cameras before running.")
        print(f"   Run: python calibrate.py")
        print(f"\n   Continuing setup anyway...")
    
    # Save config
    with open(config_path, 'w') as f:
        yaml.safe_dump(config, f, indent=2, default_flow_style=False)
    
    print(f"✅ Config updated:")
    print(f"   camera_indices: [{left_index}, {right_index}]")
    print(f"   replay.enabled: False")
    
    return True


def main():
    print("=" * 60)
    print("Real-Time Camera Setup Tool")
    print("=" * 60)
    
    # First, detect available cameras
    print("\n1. Detecting available cameras...")
    import subprocess
    result = subprocess.run([sys.executable, "detect_cameras.py"], 
                          capture_output=True, text=True)
    print(result.stdout)
    
    if result.returncode != 0:
        print("\n❌ Camera detection failed")
        return 1
    
    # Ask user for setup mode
    print("\n" + "=" * 60)
    print("Setup Options:")
    print("=" * 60)
    print("1. Mono camera mode (single camera, no depth)")
    print("2. Stereo cameras (two cameras for depth estimation)")
    print("3. Manual config (edit config.yaml yourself)")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        camera_index = input("Enter camera index (usually 0): ").strip()
        try:
            camera_index = int(camera_index)
            setup_mono_camera(camera_index)
        except ValueError:
            print("Invalid camera index")
            return 1
    
    elif choice == "2":
        left = input("Enter left camera index: ").strip()
        right = input("Enter right camera index: ").strip()
        try:
            left = int(left)
            right = int(right)
            setup_stereo_cameras(left, right)
        except ValueError:
            print("Invalid camera index")
            return 1
    
    elif choice == "3":
        print("\nYou can manually edit config.yaml:")
        print("  - Set camera_indices: [left_index, right_index]")
        print("  - Set replay.enabled: false")
        return 0
    
    else:
        print("Invalid choice")
        return 1
    
    print("\n" + "=" * 60)
    print("Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. For stereo: Run calibration: python calibrate.py")
    print("  2. Start real-time detection: python main.py")
    print("\nPress Ctrl+C to stop the program when running.")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())


