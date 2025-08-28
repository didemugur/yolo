import torch
from ultralytics import YOLO

# Path to your fine-tuned, pruned model
MODEL_PATH = "yolov11_optimized_cpu/pruned_finetune/weights/best.pt"

# Load the model
model = YOLO(MODEL_PATH)

# Export the model to ONNX format (without quantization)
model.export(format='onnx', simplify=True)

print("Export to ONNX complete. The model is saved as best.onnx.")