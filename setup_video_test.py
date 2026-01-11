#!/usr/bin/env python3
"""Helper script to set up video testing"""

import os
import sys
import yaml
import shutil
from pathlib import Path

def setup_mono_video(video_path):
    """Setup for single video testing"""
    print(f"Setting up mono video test with: {video_path}")
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found: {video_path}")
        return False
    
    # Copy video to data/recordings if needed
    video_name = Path(video_path).name
    target_dir = Path("data/recordings")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    target_path = target_dir / video_name
    
    if not target_path.exists():
        print(f"📁 Copying video to {target_path}")
        shutil.copy2(video_path, target_path)
    
    print(f"✅ Mono video ready: {target_path}")
    print(f"\n🚀 To test with mono video:")
    print(f"   python test_video.py {target_path}")
    print(f"\n📝 Or with output video:")
    print(f"   python test_video.py {target_path} --output output.mp4")
    
    return True

def setup_stereo_video(left_video, right_video):
    """Setup for stereo video testing"""
    print(f"Setting up stereo video test:")
    print(f"  Left:  {left_video}")
    print(f"  Right: {right_video}")
    
    if not os.path.exists(left_video):
        print(f"❌ Error: Left video not found: {left_video}")
        return False
    
    if not os.path.exists(right_video):
        print(f"❌ Error: Right video not found: {right_video}")
        return False
    
    # Copy videos to data/recordings
    target_dir = Path("data/recordings")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    left_name = Path(left_video).name
    right_name = Path(right_video).name
    
    left_target = target_dir / "left.mp4"
    right_target = target_dir / "right.mp4"
    
    print(f"📁 Copying videos to data/recordings/")
    shutil.copy2(left_video, left_target)
    shutil.copy2(right_video, right_target)
    
    # Update config for replay mode
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    config['replay']['enabled'] = True
    config['replay']['video_left'] = str(left_target)
    config['replay']['video_right'] = str(right_target)
    
    with open('config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✅ Stereo videos ready!")
    print(f"✅ Config updated for replay mode")
    print(f"\n🚀 To test with stereo video:")
    print(f"   python main.py")
    print(f"\n⚠️  Note: You'll need calibration data first:")
    print(f"   python calibrate.py")
    
    return True

def main():
    """Main setup function"""
    print("=" * 60)
    print("Video Testing Setup")
    print("=" * 60)
    
    if len(sys.argv) == 2:
        # Mono video
        video_path = sys.argv[1]
        setup_mono_video(video_path)
    
    elif len(sys.argv) == 3:
        # Stereo videos
        left_video = sys.argv[1]
        right_video = sys.argv[2]
        setup_stereo_video(left_video, right_video)
    
    else:
        print("Usage:")
        print("  Mono video:  python setup_video_test.py video.mp4")
        print("  Stereo videos: python setup_video_test.py left.mp4 right.mp4")
        print()
        print("Examples:")
        print("  python setup_video_test.py my_video.mp4")
        print("  python setup_video_test.py left_camera.mp4 right_camera.mp4")

if __name__ == '__main__':
    main()
