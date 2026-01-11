# Makefile for Stereo Vision Obstacle Detection System

.PHONY: help install setup calibrate run clean test format lint

help:
	@echo "Stereo Vision Obstacle Detection System"
	@echo ""
	@echo "Available commands:"
	@echo "  make install      - Install dependencies"
	@echo "  make setup        - Setup project (create directories, download model)"
	@echo "  make calibrate    - Run camera calibration"
	@echo "  make run          - Run main detection system"
	@echo "  make clean        - Clean logs and temporary files"
	@echo "  make test         - Run tests"
	@echo "  make format       - Format code with black"
	@echo "  make lint         - Run linter"

install:
	pip install -r requirements.txt

setup:
	@echo "Creating directories..."
	mkdir -p data/calibration data/recordings logs models
	@echo "Directories created"
	@echo ""
	@echo "Next steps:"
	@echo "1. Download YOLOv8 ONNX model to models/ directory"
	@echo "2. Run 'make calibrate' to calibrate cameras"
	@echo "3. Run 'make run' to start detection system"

calibrate:
	python calibrate.py

run:
	python main.py

clean:
	@echo "Cleaning logs and temporary files..."
	rm -rf logs/*.csv logs/*.json
	rm -rf __pycache__ src/__pycache__ src/*/__pycache__
	rm -rf .pytest_cache
	rm -f system.log
	@echo "Cleaned"

test:
	pytest tests/ -v

format:
	black src/ *.py

lint:
	flake8 src/ *.py --max-line-length=120

download-model:
	@echo "Downloading YOLOv8n model..."
	pip install ultralytics
	python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx')"
	mv yolov8n.onnx models/
	@echo "Model downloaded to models/yolov8n.onnx"

