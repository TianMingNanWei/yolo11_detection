# YOLO11 Detection - Quick Start Guide

Get YOLO11 object detection running on RZ/V2H in 5 minutes!

## Prerequisites

- ✅ RZ/V2H board with BSP installed
- ✅ USB camera or video source
- ✅ DRP-AI TVM SDK (`/usr/share/drp-ai_tvm`)
- ✅ YOLO11 model converted to DRP-AI format

## Step 1: Get the Code

```bash
cd /home/root
# Copy or git clone yolo11_detection
cd yolo11_detection
```

## Step 2: Prepare YOLO11 Model

### Option A: Use Pre-converted Model (Fastest)

```bash
# If you already have a converted YOLO11 model
cp -r /path/to/yolo11n_drpai models/

# Verify
ls models/yolo11n_drpai/
# Should see: deploy.json, deploy.params, deploy.so, labels.txt
```

### Option B: Convert YOLO11 Model

**On your PC** (with PyTorch):

```bash
# 1. Export to ONNX
python3 << EOF
from ultralytics import YOLO
model = YOLO('yolo11n.pt')  # or download from ultralytics
model.export(format='onnx', imgsz=640, simplify=True, opset=11)
EOF

# 2. Simplify
python3 -m onnxsim yolo11n.onnx yolo11n_simplified.onnx

# 3. Convert to DRP-AI
python3 ${DRP_AI_TRANSLATOR}/translator.py \
    --input yolo11n_simplified.onnx \
    --output yolo11n_drpai \
    --input_shape 1,3,640,640 \
    --input_names images \
    --output_names output0 \
    --mean 0,0,0 \
    --scale 0.00392,0.00392,0.00392 \
    --calib_data ./calibration_images \
    --calib_num 100 \
    --quantization int8 \
    --opt_level 3 \
    --product V2H

# 4. Copy to board
scp -r yolo11n_drpai root@<board-ip>:/home/root/yolo11_detection/models/
```

See [YOLO11_MODEL_CONVERSION.md](docs/YOLO11_MODEL_CONVERSION.md) for detailed instructions.

## Step 3: Build

```bash
# Set environment
export TVM_HOME=/usr/share/drp-ai_tvm
export PRODUCT=V2H

# Build
./scripts/build.sh

# Or manually:
# mkdir build && cd build
# cmake .. -DCMAKE_BUILD_TYPE=Release
# make -j4
```

## Step 4: Run!

### Test with USB Camera

```bash
cd build
./yolo11_detection_app
```

**What you should see:**
- Window showing camera feed
- Detection boxes around objects
- FPS and latency on screen
- Console: "FPS=35, Latency=110ms"

Press **ESC** to exit.

### Test with RTSP Stream

```bash
./yolo11_detection_app --rtsp rtsp://192.168.1.100/live
```

### Test with Video File

```bash
./yolo11_detection_app --file /path/to/video.mp4
```

### Save Output Video

```bash
./yolo11_detection_app --save output.mp4
```

## Expected Performance

### First Run Output

```
[INFO] YOLO11 Engine initialized successfully
[INFO]   Model input: 640x640
[INFO]   Output shape: [1, 84, 8400]
[INFO]   Classes: 80
[INFO] Video capture opened: /dev/video0 (1280x720 @ 30 FPS)
[INFO] Application running. Press ESC in window or Ctrl+C to exit.
[INFO] Performance: FPS=35.2, Latency=110ms, Frames=1000, Dropped=5
```

### Performance Targets

| Configuration | Expected FPS | Latency |
|---------------|--------------|---------|
| 640x480 + YOLO11n | ~35 FPS | ~110ms |
| 1280x720 + YOLO11n | ~32 FPS | ~130ms |
| 640x640 + YOLO11s | ~28 FPS | ~145ms |

If you see lower FPS, check troubleshooting below.

## Quick Troubleshooting

### 1. Camera Not Found

```bash
# List cameras
ls /dev/video*

# Test camera
v4l2-ctl -d /dev/video0 --list-formats
```

**Fix**: Ensure camera is connected and `/dev/video0` exists.

### 2. Model Not Found

```bash
# Check model files
ls models/yolo11n_drpai/

# Expected: deploy.json, deploy.params, deploy.so
```

**Fix**:
```bash
# Specify model path explicitly
./yolo11_detection_app --model ../models/yolo11n_drpai
```

### 3. Low FPS (< 20)

```bash
# Check DRP-AI driver
lsmod | grep drpai
# If not loaded:
modprobe drpai

# Check CPU governor
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
# Should be "performance", not "powersave"
```

**Fix**:
```bash
# Set performance mode
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

### 4. Application Crashes

```bash
# Check memory
free -h

# Check CMA memory
cat /proc/meminfo | grep Cma
```

**Fix**: Ensure sufficient CMA memory (at least 256MB)

### 5. Build Errors

```bash
# Clean and rebuild
./scripts/build.sh --clean
./scripts/build.sh --verbose
```

**Common issues:**
- Missing TVM_HOME: `export TVM_HOME=/usr/share/drp-ai_tvm`
- Missing OpenCV: Install RZ/V BSP packages
- Wrong PRODUCT: `export PRODUCT=V2H`

## YOLO11 vs YOLOv8 Quick Comparison

| Feature | YOLOv8n | YOLO11n | Advantage |
|---------|---------|---------|-----------|
| Accuracy (mAP) | 37.3 | 39.5 | +2.2% |
| Speed (RZ/V2H) | ~30 FPS | ~35 FPS | +16% faster |
| Model Size | 6MB | 5MB | Smaller |
| Output Format | Complex | Simple [1,84,8400] | Easier |

**Verdict**: YOLO11 is better!

## Configuration Quick Tips

Edit `include/config.h` before building:

### Increase Speed

```cpp
// Use lower threshold (fewer detections)
#define YOLO11_CONF_THRESHOLD   0.35f  // Default: 0.25

// Reduce input resolution
#define DEFAULT_VIDEO_WIDTH     640
#define DEFAULT_VIDEO_HEIGHT    480
```

### Increase Accuracy

```cpp
// Lower threshold (more detections)
#define YOLO11_CONF_THRESHOLD   0.20f

// Higher NMS threshold (more boxes)
#define YOLO11_NMS_THRESHOLD    0.50f
```

### Adjust DRP-AI Frequency

```cpp
// Higher freq = faster but more power
#define DRPAI_FREQ  1  // 1=1GHz, 2=1GHz, 3=630MHz
```

## Model Selection Guide

Choose based on your needs:

### For High Speed (≥30 FPS)
```bash
# Use YOLO11n with 640x640 or lower
./yolo11_detection_app --model models/yolo11n_drpai
```

### For Better Accuracy
```bash
# Use YOLO11s (still real-time)
./yolo11_detection_app --model models/yolo11s_drpai
```

### For Best Accuracy (slower)
```bash
# Use YOLO11m
./yolo11_detection_app --model models/yolo11m_drpai
```

## Command Line Cheat Sheet

```bash
# Basic usage
./yolo11_detection_app

# Custom model
./yolo11_detection_app --model /path/to/model

# RTSP stream
./yolo11_detection_app --rtsp rtsp://camera-ip/stream

# Video file with recording
./yolo11_detection_app --file input.mp4 --save output.mp4

# Multiple options
./yolo11_detection_app --rtsp rtsp://... --model ./models/yolo11s_drpai --save result.mp4
```

## Monitoring Performance

### On-Screen Display

The application shows:
- **FPS**: Current frames per second
- **Latency**: Total pipeline delay
- **Inference**: DRP-AI processing time
- **Detections**: Number of objects found
- **Frames**: Total processed
- **Dropped**: Frames skipped

### Console Logs

Every 5 seconds:
```
[INFO] Performance: FPS=35.2, Latency=110ms, Frames=1050, Dropped=8
```

### Interpreting Results

| Metric | Good | Acceptable | Poor | Action |
|--------|------|------------|------|--------|
| FPS | >30 | 20-30 | <20 | Optimize model/resolution |
| Latency | <150ms | 150-250ms | >250ms | Check processing pipeline |
| Dropped Frames | <2% | 2-5% | >5% | Increase queue size |

## Next Steps

### 1. Optimize Performance

- Try different YOLO11 variants (n/s/m)
- Adjust input resolution
- Tune detection thresholds
- Optimize DRP-AI frequency

### 2. Integrate into Your Application

```cpp
#include "drp_ai/yolo11_engine.h"

// Initialize
Yolo11Engine engine;
engine.Initialize("./models/yolo11n_drpai", true);

// Run inference
std::vector<Detection> detections;
engine.Inference(frame, detections);

// Process results
for (const auto& det : detections) {
    std::cout << det.class_name << ": " << det.confidence << std::endl;
}
```

### 3. Add Custom Features

- Object tracking (SORT/DeepSORT)
- Region of interest filtering
- Alert system
- Multi-camera support
- Database logging

### 4. Web Interface

Enable web interface for remote monitoring:

```bash
# Edit config.h
#define WEB_SERVER_PORT "8080"

# Rebuild and run
# Access: http://<board-ip>:8080
```

## Common Use Cases

### Security Camera

```bash
# RTSP with recording
./yolo11_detection_app \
    --rtsp rtsp://192.168.1.10/stream \
    --save /mnt/recordings/$(date +%Y%m%d_%H%M%S).mp4
```

### Traffic Monitoring

```bash
# High accuracy model for vehicle detection
./yolo11_detection_app \
    --model models/yolo11m_drpai \
    --file traffic_video.mp4 \
    --save analyzed_traffic.mp4
```

### Industrial Inspection

```bash
# USB camera with custom model
./yolo11_detection_app \
    --model models/custom_industrial_drpai
```

## Getting Help

### Check Logs

```bash
# View application logs
tail -f yolo11_detection.log
```

### Debug Build

```bash
# Build with debug symbols
./scripts/build.sh --debug

# Run with gdb
gdb ./build/yolo11_detection_app
```

### Resources

- **Full Documentation**: [README.md](README.md)
- **Model Conversion**: [YOLO11_MODEL_CONVERSION.md](docs/YOLO11_MODEL_CONVERSION.md)
- **YOLO11 Official**: https://docs.ultralytics.com/
- **RZ/V AI SDK**: https://renesas-rz.github.io/rzv_ai_sdk/

## Success Checklist

After completing this guide, you should have:

- ✅ Application built successfully
- ✅ YOLO11 model loaded
- ✅ Video input working (camera/file/RTSP)
- ✅ Real-time detection running
- ✅ FPS ≥ 30 (with YOLO11n @ 640x640)
- ✅ Objects detected correctly

**Congratulations! You now have YOLO11 running on RZ/V2H!** 🎉

---

**Pro Tips:**
1. Start with YOLO11n for best speed
2. Use 640x640 input for balanced performance
3. Lower confidence threshold if missing detections
4. Increase NMS threshold if too many overlapping boxes
5. Monitor dropped frames - should be < 2%

For advanced features and optimization, see the [full README](README.md).
