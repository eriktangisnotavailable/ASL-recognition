import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import data_loading as dl
import torchvision
from torchvision.models import DenseNet169_Weights
import torch.nn.utils.prune as prune
import torch_pruning as tp



classes = 100
epochs = 100
save_path = "models/dense_net_169_100_pruning_02.pth"
load_path = "models/dense_net_169_100_no_pad.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the base DenseNet-169 model architecture
model = torch.load(load_path)

def structured_prune_model_v2(model, example_input, ch_sparsity=0.4):
    model.eval()
    
    # Set importance metric (L1-norm for pruning)
    imp = tp.importance.MagnitudeImportance(p=1)

    # Create a pruner
    pruner = tp.pruner.MagnitudePruner(
        model=model,
        example_inputs=(example_input,),
        importance=imp,
        ch_sparsity=ch_sparsity,
        ignored_layers=[model.classifier],  # don't prune final classification layer
    )

    # Run the pruning step
    pruner.step()

    return model

# Use a dummy input to build the dependency graph
example_input = torch.randn(1, 2, 60, 67).to(device)
model = structured_prune_model_v2(model, example_input, ch_sparsity=0.2)

torch.save(model, save_path)