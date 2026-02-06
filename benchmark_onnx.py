import os
import time
import psutil
import data_loading as dl
import torch
import onnx
import numpy as np
import onnxruntime as ort
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---- CONFIGURATION ----
ONNX_MODEL_PATH = "models/dense_net_169_100_onnx_quant_02.onnx"
BATCH_SIZE = 1
NUM_WARMUP = 10
NUM_BENCHMARK_RUNS = 100
classes = 100
USE_GPU = False  # ONNX inference device

# ------------------------
def load_model():
    providers = ["CUDAExecutionProvider"] if USE_GPU else ["CPUExecutionProvider"]
    session = ort.InferenceSession(ONNX_MODEL_PATH, providers=providers)
    return session

def benchmark_inference(session):
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    input_shape = [s if isinstance(s, int) else 1 for s in input_shape]  # replace dynamic dims
    input_data = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(NUM_WARMUP):
        session.run(None, {input_name: input_data})

    start = time.time()
    for _ in range(NUM_BENCHMARK_RUNS):
        session.run(None, {input_name: input_data})
    end = time.time()

    avg_time = (end - start) / NUM_BENCHMARK_RUNS * 1000
    print(f"✅ Inference time: {avg_time:.2f} ms/sample")

def count_flops(model_path, input_shape=(1, 3, 224, 224)):
    model = onnx.load(model_path)
    total_flops = 0

    for node in model.graph.node:
        if node.op_type == "Conv":
            attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
            group = attrs.get("group", 1)
            for input_tensor in model.graph.initializer:
                if input_tensor.name == node.input[1]:  # weights
                    w = np.frombuffer(input_tensor.raw_data, dtype=np.float32).reshape(input_tensor.dims)
                    out_channels, in_channels, kH, kW = w.shape
                    batch_size, in_C, in_H, in_W = input_shape
                    stride = attrs.get("strides", [1, 1])
                    padding = attrs.get("pads", [0, 0, 0, 0])

                    out_H = (in_H + padding[0] + padding[2] - kH) // stride[0] + 1
                    out_W = (in_W + padding[1] + padding[3] - kW) // stride[1] + 1
                    flops_per_instance = kH * kW * in_channels * out_channels * out_H * out_W / group
                    total_flops += flops_per_instance
        # You can extend for other ops (MatMul, etc.)
    return total_flops / 1e9  # GFLOPs

def topk_accuracy(session, classes=100):

    input_name = session.get_inputs()[0].name
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    test_dataset = dl.loadData(classes, pad=False, split='test', data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json')
    test_loader = DataLoader(test_dataset, batch_size=32, pin_memory=True)

    top1 = top5 = total = 0

    for images, labels in test_loader:
        ort_outs = session.run(None, {input_name: images.numpy()})
        output = torch.tensor(ort_outs[0])
        _, pred_top5 = output.topk(5, dim=1)
        label = labels.view(-1)

        top1 += (pred_top5[:, 0] == label).sum().item()
        top5 += sum([label[i] in pred_top5[i] for i in range(len(label))])
        total += label.size(0)

    print(f"Top-1 Accuracy: {top1 / total * 100:.2f}%")
    print(f"Top-5 Accuracy: {top5 / total * 100:.2f}%")

def count_parameters():
    model = onnx.load(ONNX_MODEL_PATH)
    num_params = sum(np.prod(init.dims) for init in model.graph.initializer)
    print(f"✅ Parameters: {num_params:,}")

def measure_memory():
    process = psutil.Process(os.getpid())
    mem_mb = process.memory_info().rss / 1024**2
    print(f"✅ Memory usage (current Python process): {mem_mb:.2f} MB")

def estimate_flops():
    gflops = count_flops(ONNX_MODEL_PATH, input_shape=(1, 3, 224, 224))
    print(f"Estimated FLOPs: {gflops:.2f} GFLOPs")

def main():
    print(f"Loading ONNX model from: {ONNX_MODEL_PATH}")
    session = load_model()

    print("\n Running benchmarks...\n")
    benchmark_inference(session)
    count_parameters()
    measure_memory()
    topk_accuracy(session)


if __name__ == "__main__":
    main()
