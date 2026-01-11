#!/usr/bin/env python3
"""Test if the pipeline initializes correctly"""

import sys
import yaml
import logging

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

try:
    from main import ObstacleDetectionPipeline, load_config
    
    print("Loading configuration...")
    config = load_config('config.yaml')
    
    print("Initializing pipeline...")
    pipeline = ObstacleDetectionPipeline(config)
    
    print("\n✅ SUCCESS! Pipeline initialized correctly!")
    print("\nYour system is ready to run:")
    print("  python main.py")
    print("\nPress Ctrl+C to stop when running.")
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


