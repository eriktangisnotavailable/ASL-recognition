import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import data_loading as dl
import torchvision
from torchvision.models import DenseNet169_Weights

from torchinfo import summary
import matplotlib.pyplot as plt

# Setup
classes = 2000
epochs = 50
save_path = "models/dense_net_169_2000_clip.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = torchvision.models.densenet169(weights=DenseNet169_Weights.DEFAULT)
old_conv = model.features.conv0
old_weights = old_conv.weight.data  # shape: [64, 3, 7, 7]

# Create new conv0 with 2 input channels
new_conv = nn.Conv2d(in_channels=2, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)

# Copy the first 2 input channels from the original weights
new_conv.weight.data = old_weights[:, :2, :, :].clone()

# Replace the conv0 layer
model.features.conv0 = new_conv
# Update classifier for 2000 classes
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.classifier.in_features, classes)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

train_dataset = dl.loadDataClip(classes, split='train', data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json')
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True)

val_dataset = dl.loadDataClip(classes, split='val', data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json')
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=True, pin_memory=True)

test_dataset = dl.loadDataClip(classes, split='test', data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json')
test_loader = DataLoader(test_dataset, batch_size=32, pin_memory=True)

optimizer = optim.Adam(model.parameters(), lr=0.0002, weight_decay=1e-4)

max_acc = 0
min_epoch = 0

#summary(model, input_size=(1, 2, 60, 67))

train_loss_list = []
val_loss_list = []


# Training loop
for epoch in range(epochs):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(train_loader):

        inputs, labels = inputs.to(device), labels.to(device)

        if epoch == 0 and batch_idx == 0:
            print("Model is on device:", next(model.parameters()).device)
            print("Inputs are on device:", inputs.device)

        # Forward
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    

    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss /= val_total
    val_acc = val_correct / val_total
    if val_acc > max_acc:
        max_acc = val_acc
        min_epoch = epoch+1
        torch.save(model, save_path)

    print(f"Epoch {epoch+1} | Loss: {running_loss / total:.4f}, Accuracy: {correct / total:.4f} | "
          f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
    
    train_loss_list.append(running_loss)
    val_loss_list.append(val_loss)

model = torch.load(save_path)


model.eval()            # Set model to evaluation mode
correct = 0             # RESET correct
total = 0               # RESET total

with torch.no_grad():   # Disable gradient calculation
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = correct / total
print(f"Test Accuracy: {accuracy:.4f}")
print(min_epoch)

fig, ax1 = plt.subplots()

ax1.plot(train_loss_list, label='Train Loss', color='blue')
ax1.set_ylabel('Train Loss', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
ax2.plot(val_loss_list, label='Validation Loss', color='orange')
ax2.set_ylabel('Val Loss', color='orange')
ax2.tick_params(axis='y', labelcolor='orange')

plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.grid(True)
plt.tight_layout()
plt.show()