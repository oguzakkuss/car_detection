#!/usr/bin/env python3
"""Detect available cameras on the system"""

import cv2
import sys

def detect_cameras(max_cameras=10):
    """Detect all available cameras"""
    print("=" * 60)
    print("Camera Detection Tool")
    print("=" * 60)
    print("\nScanning for available cameras...\n")
    
    available_cameras = []
    
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # Try to read a frame to confirm it works
            ret, frame = cap.read()
            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                available_cameras.append({
                    'index': i,
                    'width': width,
                    'height': height,
                    'fps': fps
                })
                
                print(f"✅ Camera {i}: {width}x{height} @ {fps:.1f} FPS")
            else:
                print(f"⚠️  Camera {i}: Opened but failed to read frame")
        cap.release()
    
    print(f"\n{'=' * 60}")
    print(f"Found {len(available_cameras)} available camera(s)")
    print(f"{'=' * 60}\n")
    
    if len(available_cameras) == 0:
        print("❌ No cameras detected!")
        print("\nTroubleshooting:")
        print("  1. Make sure your camera is connected")
        print("  2. Check if camera permissions are granted (macOS: System Preferences > Privacy)")
        print("  3. Try closing other applications using the camera")
        return False
    elif len(available_cameras) == 1:
        print("ℹ️  Only one camera detected.")
        print("   For stereo vision, you need two cameras.")
        print("   You can still test with mono detection using a single camera.")
        print(f"\n   Recommended config: camera_indices: [0, 0]  # Use same camera for both")
    else:
        print(f"✅ Found {len(available_cameras)} cameras - ready for stereo vision!")
        print(f"\n   Recommended config: camera_indices: [{available_cameras[0]['index']}, {available_cameras[1]['index']}]")
    
    print("\n" + "=" * 60)
    return True


def test_camera_preview(index: int):
    """Preview a specific camera"""
    print(f"\nPreviewing camera {index}...")
    print("Press 'q' to quit")
    
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"❌ Failed to open camera {index}")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break
        
        cv2.putText(frame, f"Camera {index}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow(f"Camera {index}", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    if len(sys.argv) > 1:
        # Preview specific camera
        try:
            camera_index = int(sys.argv[1])
            test_camera_preview(camera_index)
        except ValueError:
            print(f"Invalid camera index: {sys.argv[1]}")
            sys.exit(1)
    else:
        # Detect all cameras
        detect_cameras()


