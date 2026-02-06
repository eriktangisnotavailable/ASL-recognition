import onnxruntime as ort
import numpy as np
import time
import torch

load_path = "models/dense_net_169_100_fine_tune_02.pth"
save_path = "models/dense_net_169_100_onnx_02.onnx"

model = torch.load(load_path)
model.eval()
model.to('cpu')


dummy_input = torch.randn(1, 2, 60, 67)
torch.onnx.export(
    model, 
    dummy_input, 
    save_path, 
    input_names=['input'], 
    output_names=['output'], 
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
    opset_version=11  # adjust if needed
)