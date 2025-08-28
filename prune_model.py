import torch
from ultralytics import YOLO
from torch.nn.utils import prune

# Path to your fine-tuned baseline model
MODEL_PATH = "yolov11_baseline_cpu/bncool_run_cpu7/weights/best.pt"

# Load the model
model = YOLO(MODEL_PATH)

# Get the PyTorch model
model_torch = model.model.float()

# Select which layers to prune.
modules_to_prune = []
for name, module in model_torch.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        modules_to_prune.append((module, 'weight'))

# Apply global unstructured pruning.
prune.global_unstructured(
    modules_to_prune,
    pruning_method=prune.L1Unstructured,
    amount=0.3  # Prune 30% of the weights
)

# Make the pruning permanent.
for module, name in modules_to_prune:
    prune.remove(module, name)

# Save the pruned model using the YOLO save method
model.save("yolov11_pruned.pt")
print("Pruning complete. Model saved as yolov11_pruned.pt")