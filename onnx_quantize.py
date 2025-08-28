from onnxruntime.quantization import quantize_dynamic, QuantType

# Path to the ONNX model from Step 1
onnx_model_path = "yolov11_optimized_cpu/pruned_finetune/weights/best.onnx"
quantized_model_path = "yolov11_quantized.onnx"

# Perform dynamic quantization
quantize_dynamic(
    model_input=onnx_model_path, model_output=quantized_model_path, weight_type=QuantType.QInt8,
)

print("Dynamic INT8 quantization complete. Quantized model saved to:", quantized_model_path)