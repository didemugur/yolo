# YOLO Model Optimization Project

This project contains scripts and resources for optimizing YOLO models, including pruning, quantization, and evaluation. It supports working with PyTorch and ONNX models, and provides datasets for training and validation.

## Project Structure
- `vino.py` — Main script (custom logic)
- `prune_model.py` — Script for pruning YOLO models
- `quantize_model.py` — Script for quantizing YOLO models
- `onnx_quantize.py` — Script for ONNX model quantization
- `datasets/` — Training and validation datasets
- `yolo11n.pt`, `yolov11_pruned.pt`, `yolov11_quantized.onnx` — Model files
- `README.md` — Project documentation

## Environment Setup
1. **Install Python**
   - Recommended: Python 3.9 or 3.10
   - Download from https://www.python.org/downloads/

2. **Create a Virtual Environment** (optional but recommended)
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   - Install required packages:
   ```bash
   pip install torch torchvision onnx onnxruntime opencv-python numpy
   ```
   - If you encounter dependency conflicts (e.g., between opencv-python and numpy), try:
   ```bash
   pip install numpy==1.26.4 opencv-python==4.12.0.88
   ```

## Usage
- Run pruning:
  ```bash
  python prune_model.py
  ```
- Run quantization:
  ```bash
  python quantize_model.py
  ```
- Quantize ONNX model:
  ```bash
  python onnx_quantize.py
  ```
- Custom logic (edit and run):
  ```bash
  python vino.py
  ```

## Notes
- Place your datasets in the `datasets/` directory as structured.
- Model weights are provided in the root directory.
- For more details, refer to comments in each script.

## Troubleshooting
- If you see errors about package versions, ensure you are using compatible versions as listed above.
- For GPU support, install the appropriate version of PyTorch for your CUDA version (see https://pytorch.org/get-started/locally/).

---

Feel free to modify the scripts for your specific use case.

