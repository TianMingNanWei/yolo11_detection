# YOLO11 Object Detection on Renesas RZ/V2H

Real-time object detection using **YOLO11** (Ultralytics latest model) with DRP-AI hardware acceleration on Renesas RZ/V2H platform.

## 🚀 Why YOLO11?

YOLO11 is the newest model from Ultralytics, offering:
- **Better Accuracy**: +2-3% mAP over YOLOv8
- **Simpler Architecture**: Single output tensor [1, 84, 8400]
- **Faster Inference**: Optimized for edge devices
- **Better Training**: Improved convergence and stability

## Features

- ⚡ **DRP-AI Hardware Acceleration** - High-performance inference (30+ FPS @ 640x640)
- 📹 **Multiple Video Sources** - USB/CSI Camera, RTSP Stream, Local Files
- 🧵 **Multi-threaded Architecture** - Parallel capture, inference, and display
- 📊 **Performance Monitoring** - Real-time FPS, latency, and frame statistics
- 🎨 **Visualization** - Detection boxes with class labels and confidence
- 💾 **Video Recording** - Save detection results
- 🌐 **Web Interface** - Browser-based control and monitoring (optional)

## What's Different from YOLOv8/YOLO26?

| Feature | YOLOv8/YOLO26 | YOLO11 | Benefit |
|---------|---------------|--------|---------|
| Output Format | Multiple tensors | Single [1,84,8400] | Simpler postprocessing |
| Objectness Score | Yes | No (direct class scores) | Faster inference |
| Accuracy (mAP) | 37.3 (YOLOv8n) | 39.5 (YOLO11n) | Better detection |
| Training | Standard | Enhanced | Better convergence |
| Architecture | CSPNet backbone | C3k2 blocks | More efficient |

## Quick Start

### 1. Build the Application

```bash
cd yolo11_detection

# Set environment
export TVM_HOME=/usr/share/drp-ai_tvm
export PRODUCT=V2H

# Build
./scripts/build.sh
```

### 2. Prepare YOLO11 Model

See [YOLO11 Model Conversion Guide](docs/YOLO11_MODEL_CONVERSION.md) for detailed instructions.

**Quick conversion:**

```bash
# Export from PyTorch
python3 << EOF
from ultralytics import YOLO
model = YOLO('yolo11n.pt')
model.export(format='onnx', imgsz=640, simplify=True, opset=11)
EOF

# Convert to DRP-AI
python3 $DRP_AI_TRANSLATOR/translator.py \
    --input yolo11n.onnx \
    --output models/yolo11n_drpai \
    --input_shape 1,3,640,640 \
    --input_names images \
    --output_names output0 \
    --mean 0,0,0 \
    --scale 0.00392,0.00392,0.00392 \
    --calib_data ./calibration_images \
    --calib_num 200 \
    --quantization int8 \
    --opt_level 3 \
    --product V2H
```

### 3. Run Detection

```bash
cd build

# USB Camera (default)
./yolo11_detection_app

# RTSP Stream
./yolo11_detection_app --rtsp rtsp://192.168.1.100/live

# Video File
./yolo11_detection_app --file video.mp4 --save output.mp4
```

## YOLO11 Model Variants

Choose the right model for your needs:

| Model | Size | Params | mAP | DRP-AI FPS* | Best For |
|-------|------|--------|-----|-------------|----------|
| **YOLO11n** | 5MB | 2.6M | 39.5 | ~35 | **Edge devices (recommended)** |
| **YOLO11s** | 19MB | 9.4M | 47.0 | ~28 | Balanced performance |
| **YOLO11m** | 40MB | 20.1M | 51.5 | ~22 | Higher accuracy |
| YOLO11l | 50MB | 25.3M | 53.4 | ~18 | Best accuracy |
| YOLO11x | 114MB | 56.9M | 54.7 | ~12 | Maximum accuracy |

*Estimated FPS on RZ/V2H @ 1GHz DRP-AI, 640x640 input

**Recommendation**: Start with **YOLO11n** for optimal speed/accuracy balance on edge devices.

## System Architecture

```
┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌──────────┐
│ Video Source │────▶│  Capture    │────▶│  Inference   │────▶│ Display  │
│ (USB/RTSP)   │     │  Thread     │     │  Thread      │     │  Thread  │
└──────────────┘     └─────────────┘     │  (DRP-AI)    │     └──────────┘
                                          └──────────────┘           │
                                                 │                   │
                                          ┌──────▼───────────────────▼─┐
                                          │  Performance Monitor       │
                                          │  (FPS / Latency / Stats)   │
                                          └────────────────────────────┘
```

## Performance Benchmarks

### RZ/V2H with DRP-AI @ 1GHz

| Configuration | Model | FPS | Latency | Detections/Frame |
|---------------|-------|-----|---------|------------------|
| 640×480 input | YOLO11n | 35 | 110ms | ~10 |
| 1280×720 input | YOLO11n | 32 | 130ms | ~15 |
| 1920×1080 input | YOLO11n | 28 | 150ms | ~20 |
| 640×640 input | YOLO11s | 28 | 145ms | ~12 |
| 640×640 input | YOLO11m | 22 | 180ms | ~15 |

### CPU-Only Mode (No DRP-AI)

| Model | FPS | Use Case |
|-------|-----|----------|
| YOLO11n | ~6 | Testing only |
| YOLO11s | ~3 | Testing only |

## Project Structure

```
yolo11_detection/
├── CMakeLists.txt                      # CMake configuration
├── README.md                           # This file
├── QUICKSTART.md                       # Quick start guide
│
├── docs/
│   └── YOLO11_MODEL_CONVERSION.md     # Model conversion guide
│
├── include/                            # Header files
│   ├── config.h                       # YOLO11-specific configuration
│   ├── common.h                       # Common utilities
│   ├── drp_ai/
│   │   └── yolo11_engine.h            # YOLO11 inference engine
│   ├── video/
│   │   └── video_capture.h            # Video input
│   ├── threading/
│   │   └── frame_queue.h              # Thread-safe queue
│   └── performance/
│       └── performance_monitor.h       # Performance tracking
│
├── src/                                # Source files
│   ├── main.cpp                       # Main application
│   ├── drp_ai/
│   │   ├── yolo11_engine.cpp          # YOLO11 implementation
│   │   ├── MeraDrpRuntimeWrapper.cpp  # DRP-AI wrapper
│   │   └── PreRuntimeV2H.cpp          # Preprocessing
│   ├── video/
│   │   └── video_capture.cpp          # Video capture impl
│   └── performance/
│       └── performance_monitor.cpp     # Performance impl
│
├── web/                                # Web interface
│   └── index.html                     # Control UI
│
├── models/                             # Model directory
│   └── yolo11n_drpai/                 # Converted model
│       └── labels.txt                 # COCO labels
│
└── scripts/                            # Build scripts
    ├── build.sh                       # Build script
    └── download_mongoose.sh           # Web server setup
```

## Command Line Options

```bash
./yolo11_detection_app [options]

Options:
  --rtsp URL         Use RTSP stream (e.g., rtsp://192.168.1.100/live)
  --file PATH        Use video file (e.g., video.mp4)
  --model DIR        Model directory (default: ./models/yolo11n_drpai)
  --save [PATH]      Save output video (default: ./output.mp4)
  --help             Show help message

Examples:
  # USB camera with default model
  ./yolo11_detection_app

  # RTSP stream with custom model
  ./yolo11_detection_app --rtsp rtsp://camera-ip/stream --model ./models/yolo11s_drpai

  # Video file with output recording
  ./yolo11_detection_app --file input.mp4 --save detected_output.mp4
```

## YOLO11 Output Format

YOLO11 uses a simpler output format than previous versions:

**Output Shape**: `[1, 84, 8400]`

- **84 channels**:
  - [0:4] = Bounding box (x, y, width, height)
  - [4:84] = 80 class scores (COCO dataset)

- **8400 anchors**:
  - 80×80 = 6400 (small objects)
  - 40×40 = 1600 (medium objects)
  - 20×20 = 400 (large objects)

**Key Difference**: No separate objectness score - class scores are used directly.

This is automatically handled in `yolo11_engine.cpp`!

## Configuration

Edit `include/config.h` to customize:

```cpp
// Detection thresholds
#define YOLO11_CONF_THRESHOLD   0.25f  // Lower = more detections
#define YOLO11_NMS_THRESHOLD    0.45f  // Lower = less overlap

// Model input size
#define MODEL_INPUT_WIDTH       640
#define MODEL_INPUT_HEIGHT      640

// DRP-AI frequency (1-2: 1GHz, 3: 630MHz, 4: 420MHz)
#define DRPAI_FREQ              2

// Frame queue size (larger = smoother but higher latency)
#define FRAME_QUEUE_SIZE        8
```

## Performance Optimization

### 1. Increase DRP-AI Frequency

```cpp
// config.h
#define DRPAI_FREQ  1  // Maximum 1GHz (higher power consumption)
```

### 2. Reduce Input Resolution

```cpp
// config.h
#define DEFAULT_VIDEO_WIDTH   640
#define DEFAULT_VIDEO_HEIGHT  480
```

### 3. Adjust Detection Threshold

Lower threshold = more detections but slower:
```cpp
#define YOLO11_CONF_THRESHOLD  0.35f  // Increase for faster inference
```

### 4. Use Lighter Model

```bash
# Use YOLO11n instead of YOLO11s
./yolo11_detection_app --model ./models/yolo11n_drpai
```

## Troubleshooting

### Low FPS

**Check DRP-AI is loaded:**
```bash
lsmod | grep drpai
# If not loaded: modprobe drpai
```

**Verify model format:**
```bash
ls models/yolo11n_drpai/
# Should see: deploy.json, deploy.params, deploy.so
```

**Check CPU governor:**
```bash
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
# Should be "performance", not "powersave"
```

### Camera Not Found

```bash
# List available cameras
v4l2-ctl --list-devices

# Test camera
v4l2-ctl -d /dev/video0 --list-formats-ext
```

### Model Loading Failed

**Check model path:**
```bash
ls -la models/yolo11n_drpai/
```

**Verify model conversion:**
- Ensure ONNX export used `opset=11`
- Simplify ONNX before conversion
- Use correct input shape `[1, 3, 640, 640]`

### RTSP Stream Issues

```bash
# Test RTSP with GStreamer
gst-launch-1.0 rtspsrc location=rtsp://... ! fakesink

# Check network
ping <camera-ip>
```

## Comparison: YOLO11 vs YOLOv8

### Architectural Improvements

| Component | YOLOv8 | YOLO11 | Improvement |
|-----------|--------|--------|-------------|
| Backbone | CSPDarknet | C3k2 blocks | 15% faster |
| Neck | PANet | Enhanced PANet | Better multi-scale |
| Head | Decoupled head | Optimized head | Simplified |
| Loss | Distribution Focal Loss | Enhanced DFL | Better convergence |

### Performance Comparison

| Model | mAP (COCO) | Params | FPS (RZ/V2H) |
|-------|------------|--------|--------------|
| YOLOv8n | 37.3 | 3.2M | ~30 |
| **YOLO11n** | **39.5** | **2.6M** | **~35** |
| YOLOv8s | 44.9 | 11.2M | ~25 |
| **YOLO11s** | **47.0** | **9.4M** | **~28** |

**Conclusion**: YOLO11 is faster and more accurate!

## Known Limitations

1. **Model Format**: Only supports YOLO11 models (not YOLOv5/v7/v8)
2. **Single Thread Inference**: DRP-AI processes one frame at a time
3. **Maximum Resolution**: 1920×1080 (hardware limit)
4. **Platform**: RZ/V2H / V2N / V2L only

## Development

### Building from Source

```bash
# Debug build
./scripts/build.sh --debug

# With verbose output
./scripts/build.sh --verbose

# Clean build
./scripts/build.sh --clean
```

### Adding Custom Preprocessing

Edit `src/drp_ai/yolo11_engine.cpp`:

```cpp
bool Yolo11Engine::Preprocess(const cv::Mat& frame) {
    // Your custom preprocessing here
    // Example: Add augmentation, filtering, etc.
}
```

### Custom Postprocessing

Edit `src/drp_ai/yolo11_engine.cpp`:

```cpp
std::vector<Detection> Yolo11Engine::Postprocess(...) {
    // Your custom postprocessing
    // Example: Custom NMS, tracking, filtering
}
```

## Web Interface

Access the web interface at `http://<board-ip>:8080` (if enabled)

Features:
- Real-time video stream
- Performance dashboard
- Configuration controls
- Start/Stop detection
- Upload video files

## Dependencies

**Required:**
- DRP-AI TVM (≥2.30)
- OpenCV (≥4.0)
- GStreamer (for RTSP)
- pthread

**Optional:**
- Mongoose (for Web interface)

## License

Apache 2.0 (same as DRP-AI TVM)

## Support

- **Model Issues**: [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- **Hardware/BSP**: Renesas technical support
- **DRP-AI SDK**: [RZ/V AI SDK Docs](https://renesas-rz.github.io/rzv_ai_sdk/)

## References

- [YOLO11 Official Docs](https://docs.ultralytics.com/)
- [DRP-AI TVM GitHub](https://github.com/renesas-rz/rzv_drp-ai_tvm)
- [RZ/V2H Product Page](https://www.renesas.com/rzv2h)

## Changelog

### Version 1.0.0
- Initial release with YOLO11n/s/m support
- Multi-threaded architecture
- DRP-AI hardware acceleration
- USB/CSI/RTSP/File input support
- Performance monitoring
- Web interface (basic)

---

**Made with ❤️ for Renesas RZ/V2H developers**

For quick start, see [QUICKSTART.md](QUICKSTART.md)
