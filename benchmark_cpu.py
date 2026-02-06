import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader
from thop import profile
import time
import torchvision

# Your custom data loader module
import data_loading as dl

def compute_accuracy(output, target, topk=(1, 5)):
    """Compute top-k accuracy"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    return [(correct[:k].reshape(-1).float().sum(0) / batch_size).item() * 100 for k in topk]

def load_model(weights_path):
    model = torchvision.models.densenet169(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.classifier.in_features, 100)
    )
    state_dict = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(state_dict)
    return model

def benchmark_model(model, test_loader, timing_iterations=100):
    device = torch.device('cpu')
    model = model.to(device).eval()

    # Accuracy benchmark on real data
    top1_total, top5_total, total_samples = 0, 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            top1, top5 = compute_accuracy(outputs, labels)
            top1_total += top1 * inputs.size(0)
            top5_total += top5 * inputs.size(0)
            total_samples += inputs.size(0)

    top1_avg = top1_total / total_samples
    top5_avg = top5_total / total_samples

    # FLOPs and Params (use a single sample from loader)
    sample_input, _ = next(iter(test_loader))
    sample_input = sample_input[0].unsqueeze(0).to(device)  # shape (1, 3, 224, 224)
    flops, params = profile(model, inputs=(sample_input,), verbose=False)

    # Inference time with batch size 1
    with torch.no_grad():
        for _ in range(10):  # warm-up
            _ = model(sample_input)

    start = time.time()
    with torch.no_grad():
        for _ in range(timing_iterations):
            _ = model(sample_input)
    end = time.time()

    avg_time_ms = (end - start) / timing_iterations * 1000

    print(f"\n--- Benchmark Results ---")
    print(f"Top-1 Accuracy: {top1_avg:.2f}%")
    print(f"Top-5 Accuracy: {top5_avg:.2f}%")
    print(f"Inference Time (batch=1): {avg_time_ms:.2f} ms/sample")
    print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
    print(f"Parameters: {params / 1e6:.2f} M")

if __name__ == "__main__":
    classes = 100
    save_path = "models/dense_net_169_100_fine_tune_02.pth"

    test_dataset = dl.loadData(classes, split='test', pad=False, data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json')
    test_loader = DataLoader(test_dataset, batch_size=32, pin_memory=False)
    model = torch.load(save_path, map_location='cpu')
    benchmark_model(model, test_loader, timing_iterations=100)
