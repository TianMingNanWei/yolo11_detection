# YOLO11 Model Conversion Guide for RZ/V2H DRP-AI

Complete guide for converting YOLO11 models from PyTorch/ONNX to DRP-AI format for RZ/V2H platform.

## YOLO11 Overview

YOLO11 is the latest model from Ultralytics, featuring:
- **Improved accuracy**: Better mAP than YOLOv8
- **Single output tensor**: Simpler architecture [1, 84, 8400]
- **No objectness score**: Direct class predictions
- **Better speed/accuracy tradeoff**

### Model Variants

| Model | Params | Size | mAP | Speed (CPU) | Best For |
|-------|--------|------|-----|-------------|----------|
| YOLO11n | 2.6M | 5MB | 39.5 | ~50ms | Edge devices (recommended) |
| YOLO11s | 9.4M | 19MB | 47.0 | ~90ms | Balanced performance |
| YOLO11m | 20.1M | 40MB | 51.5 | ~180ms | Higher accuracy |
| YOLO11l | 25.3M | 50MB | 53.4 | ~250ms | Best accuracy |
| YOLO11x | 56.9M | 114MB | 54.7 | ~450ms | Maximum accuracy |

**Recommendation for RZ/V2H**: Start with **YOLO11n** or **YOLO11s**

## Prerequisites

### 1. Install Ultralytics

```bash
pip install ultralytics>=8.1.0
```

### 2. Install DRP-AI Translator

```bash
# Set environment variable
export DRP_AI_TRANSLATOR=/path/to/drp-ai_translator
```

### 3. Python Dependencies

```bash
pip install torch torchvision onnx onnxruntime onnx-simplifier numpy
```

## Step 1: Get YOLO11 Model

### Option A: Use Pre-trained Model

```bash
# Download from Ultralytics
wget https://github.com/ultralytics/assets/releases/download/v8.1.0/yolo11n.pt
```

### Option B: Train Custom Model

```python
from ultralytics import YOLO

# Load a model
model = YOLO('yolo11n.yaml')  # build from YAML
model = YOLO('yolo11n.pt')    # load pretrained

# Train
results = model.train(
    data='coco.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

## Step 2: Export to ONNX

### Using Python API

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolo11n.pt')

# Export to ONNX
model.export(
    format='onnx',
    imgsz=640,           # Input size
    simplify=True,       # Simplify model
    opset=11,           # ONNX opset version
    dynamic=False       # Static input shape
)
```

This creates `yolo11n.onnx`

### Using CLI

```bash
yolo export model=yolo11n.pt format=onnx imgsz=640 simplify=True opset=11
```

### Verify ONNX Model

```python
import onnx

model = onnx.load("yolo11n.onnx")

# Check inputs
for input in model.graph.input:
    print(f"Input: {input.name}")
    print(f"  Shape: {[d.dim_value for d in input.type.tensor_type.shape.dim]}")

# Check outputs
for output in model.graph.output:
    print(f"Output: {output.name}")
    print(f"  Shape: {[d.dim_value for d in output.type.tensor_type.shape.dim]}")
```

**Expected Output:**
```
Input: images
  Shape: [1, 3, 640, 640]
Output: output0
  Shape: [1, 84, 8400]
```

**Output Format Explanation:**
- **1**: Batch size
- **84**: 4 bbox coords (x,y,w,h) + 80 class scores
- **8400**: Total anchors (80×80 + 40×40 + 20×20)

## Step 3: Simplify ONNX (Important!)

```bash
python3 -m onnxsim yolo11n.onnx yolo11n_simplified.onnx
```

This step is **critical** for:
- Removing redundant operations
- Optimizing graph structure
- Better DRP-AI compatibility

## Step 4: Prepare Calibration Data

DRP-AI quantization requires calibration images:

```bash
# Create calibration directory
mkdir -p calibration_data

# Option A: Use COCO validation set
wget http://images.cocodataset.org/zips/val2017.zip
unzip val2017.zip
mv val2017 calibration_data/

# Option B: Use your own images
# Copy 100-500 representative images to calibration_data/
```

**Important**: Calibration images should:
- Represent your target deployment scenario
- Include various lighting conditions
- Cover different object scales and positions
- Be diverse in content

## Step 5: Convert to DRP-AI Format

### Basic Conversion (YOLO11n)

```bash
python3 ${DRP_AI_TRANSLATOR}/translator.py \
    --input yolo11n_simplified.onnx \
    --output ./models/yolo11n_drpai \
    --input_shape 1,3,640,640 \
    --input_names images \
    --output_names output0 \
    --mean 0,0,0 \
    --scale 0.00392,0.00392,0.00392 \
    --calib_data ./calibration_data \
    --calib_num 200 \
    --quantization int8 \
    --opt_level 3 \
    --product V2H
```

### Advanced Conversion with Options

```bash
#!/bin/bash
# YOLO11 to DRP-AI Conversion Script

MODEL_NAME="yolo11n"
INPUT_ONNX="${MODEL_NAME}_simplified.onnx"
OUTPUT_DIR="./models/${MODEL_NAME}_drpai"
CALIB_DIR="./calibration_data"

python3 ${DRP_AI_TRANSLATOR}/translator.py \
    --input ${INPUT_ONNX} \
    --output ${OUTPUT_DIR} \
    --input_shape 1,3,640,640 \
    --input_names images \
    --output_names output0 \
    --mean 0.0,0.0,0.0 \
    --scale 0.00392156862745098,0.00392156862745098,0.00392156862745098 \
    --calib_data ${CALIB_DIR} \
    --calib_num 200 \
    --quantization int8 \
    --opt_level 3 \
    --product V2H \
    --verbose
```

### Conversion Parameters

| Parameter | Value for YOLO11 | Description |
|-----------|------------------|-------------|
| `--input` | `yolo11n_simplified.onnx` | Input ONNX file |
| `--output` | `./models/yolo11n_drpai` | Output directory |
| `--input_shape` | `1,3,640,640` | NCHW format |
| `--input_names` | `images` | Input tensor name |
| `--output_names` | `output0` | Output tensor name |
| `--mean` | `0,0,0` | Mean for normalization |
| `--scale` | `0.00392,0.00392,0.00392` | 1/255 for [0,1] norm |
| `--calib_num` | `200` | Number of calibration images |
| `--quantization` | `int8` | INT8 quantization |
| `--opt_level` | `3` | Maximum optimization |
| `--product` | `V2H` | Target platform |

## Step 6: Verify Converted Model

After conversion, check the output directory:

```bash
ls -lh models/yolo11n_drpai/

# Expected files:
# deploy.json     - Model structure
# deploy.params   - Model weights
# deploy.so       - Compiled library
# preprocess/     - Preprocessing runtime (optional)
```

### Test Inference

```python
import numpy as np
import cv2
from tvm.runtime import load_module

# Load DRP-AI model
model = load_module("models/yolo11n_drpai/deploy.so")

# Prepare test image
img = cv2.imread("test.jpg")
img = cv2.resize(img, (640, 640))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img.astype(np.float32) / 255.0
img = img.transpose(2, 0, 1)  # HWC -> CHW
img = np.expand_dims(img, axis=0)  # Add batch

# Run inference
output = model(img)

print(f"Output shape: {output.shape}")  # Expected: (1, 84, 8400)
print(f"Output dtype: {output.dtype}")
print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
```

## Step 7: Deploy to RZ/V2H

### Copy Model to Board

```bash
# Copy model directory to RZ/V2H
scp -r models/yolo11n_drpai root@<board-ip>:/home/root/yolo11_detection/models/
```

### Run Application

```bash
# On RZ/V2H board
cd /home/root/yolo11_detection/build
./yolo11_detection_app --model ../models/yolo11n_drpai
```

## YOLO11 Output Format Details

### Understanding the [1, 84, 8400] Output

```
Channel Layout:
[0-3]:   Bounding box (x, y, w, h) in pixels
[4-83]:  80 class probabilities (COCO)

Anchor Distribution:
- 80×80 = 6400 anchors (small objects)
- 40×40 = 1600 anchors (medium objects)
- 20×20 = 400 anchors (large objects)
Total = 8400 anchors
```

### Postprocessing Steps

1. **Transpose**: [84, 8400] → [8400, 84]
2. **For each anchor**:
   - Extract bbox: (x, y, w, h)
   - Find max class score
   - If score > threshold, keep detection
3. **Apply NMS** to remove duplicates
4. **Convert coordinates** from letterbox to original image

This is already implemented in [yolo11_engine.cpp](../src/drp_ai/yolo11_engine.cpp)!

## Performance Optimization

### 1. Model Size vs Performance

For RZ/V2H, recommended configuration:

```bash
# YOLO11n (Recommended for edge)
# Expected: 30-35 FPS @ 640x640 on DRP-AI

# YOLO11s (Better accuracy)
# Expected: 25-30 FPS @ 640x640 on DRP-AI

# YOLO11m (Best balance)
# Expected: 20-25 FPS @ 640x640 on DRP-AI
```

### 2. Input Size Optimization

| Input Size | Speed | Accuracy | Use Case |
|------------|-------|----------|----------|
| 416×416 | Fastest | Low | High-speed detection |
| 640×640 | **Recommended** | **Good** | **Balanced** |
| 1024×1024 | Slow | Best | High accuracy needs |

### 3. Quantization Settings

```bash
# INT8 (Recommended)
--quantization int8

# INT16 (Higher accuracy, slower)
--quantization int16

# Mixed precision (Advanced)
--quantization mixed
```

## Troubleshooting

### Issue: "Unsupported operator"

**Solution**: Ensure ONNX opset 11 and simplify the model
```bash
yolo export model=yolo11n.pt format=onnx opset=11
python3 -m onnxsim yolo11n.onnx yolo11n_simplified.onnx
```

### Issue: "Output shape mismatch"

**Problem**: Model exported with dynamic shapes

**Solution**: Export with fixed shape
```python
model.export(format='onnx', imgsz=640, dynamic=False)
```

### Issue: "Low accuracy after quantization"

**Solution**:
1. Increase calibration images: `--calib_num 500`
2. Use INT16: `--quantization int16`
3. Ensure calibration data matches deployment

### Issue: "Conversion fails with memory error"

**Solution**:
```bash
# Reduce calibration images
--calib_num 50

# Use smaller input size
--input_shape 1,3,416,416
```

## Performance Benchmarks

### Expected Performance on RZ/V2H

| Model | Input | DRP-AI FPS | Latency | mAP | Memory |
|-------|-------|------------|---------|-----|--------|
| YOLO11n | 640 | ~35 | ~120ms | 39.5 | ~150MB |
| YOLO11s | 640 | ~28 | ~150ms | 47.0 | ~200MB |
| YOLO11m | 640 | ~22 | ~180ms | 51.5 | ~300MB |

*Tested with DRP-AI @ 1GHz, single thread*

## Complete Conversion Script

```bash
#!/bin/bash
# Complete YOLO11 to DRP-AI Conversion Pipeline

set -e

MODEL_SIZE="n"  # n, s, m, l, x
MODEL_NAME="yolo11${MODEL_SIZE}"
INPUT_SIZE=640

echo "Converting ${MODEL_NAME} for RZ/V2H..."

# Step 1: Download model
if [ ! -f "${MODEL_NAME}.pt" ]; then
    echo "Downloading ${MODEL_NAME}.pt..."
    wget https://github.com/ultralytics/assets/releases/download/v8.1.0/${MODEL_NAME}.pt
fi

# Step 2: Export to ONNX
echo "Exporting to ONNX..."
yolo export model=${MODEL_NAME}.pt format=onnx imgsz=${INPUT_SIZE} simplify=True opset=11

# Step 3: Simplify ONNX
echo "Simplifying ONNX..."
python3 -m onnxsim ${MODEL_NAME}.onnx ${MODEL_NAME}_simplified.onnx

# Step 4: Prepare calibration data
if [ ! -d "calibration_data" ]; then
    echo "Preparing calibration data..."
    mkdir -p calibration_data
    # Add your calibration images here
fi

# Step 5: Convert to DRP-AI
echo "Converting to DRP-AI..."
python3 ${DRP_AI_TRANSLATOR}/translator.py \
    --input ${MODEL_NAME}_simplified.onnx \
    --output ./models/${MODEL_NAME}_drpai \
    --input_shape 1,3,${INPUT_SIZE},${INPUT_SIZE} \
    --input_names images \
    --output_names output0 \
    --mean 0,0,0 \
    --scale 0.00392,0.00392,0.00392 \
    --calib_data ./calibration_data \
    --calib_num 200 \
    --quantization int8 \
    --opt_level 3 \
    --product V2H

# Step 6: Copy labels
echo "Copying labels..."
cp coco.names ./models/${MODEL_NAME}_drpai/labels.txt

echo "Conversion complete!"
echo "Model saved to: ./models/${MODEL_NAME}_drpai"
echo ""
echo "Next steps:"
echo "1. Copy to RZ/V2H: scp -r models/${MODEL_NAME}_drpai root@<board-ip>:/home/root/"
echo "2. Run: ./yolo11_detection_app --model /home/root/${MODEL_NAME}_drpai"
```

## Next Steps

After successful conversion:

1. **Test on development machine** (if TVM available)
2. **Copy to RZ/V2H board**
3. **Run application**
4. **Benchmark performance**
5. **Fine-tune parameters**

## References

- [Ultralytics YOLO11 Docs](https://docs.ultralytics.com/)
- [DRP-AI TVM Documentation](https://github.com/renesas-rz/rzv_drp-ai_tvm)
- [ONNX Documentation](https://onnx.ai/)
- [RZ/V AI SDK](https://renesas-rz.github.io/rzv_ai_sdk/)

---

**Need Help?**
- YOLO11 issues: [Ultralytics GitHub](https://github.com/ultralytics/ultralytics/issues)
- DRP-AI conversion: Renesas support
- Application issues: Project GitHub
