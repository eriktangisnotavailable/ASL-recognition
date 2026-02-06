import torch
from torch.utils.data import Dataset
import numpy as np
import os
import json

class loadData(Dataset):
    def __init__(self, classes, split, pad=True, data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json', noise_std=0):
        self.data_path = data_path
        self.noise_std = noise_std
        self.split = split
        self.pad = pad

        # Load metadata only (paths and labels)
        self.samples = []  # List of (filepath, label)
        f = json.load(open(json_path, 'r'))
        for i, x in enumerate(f[:classes]):
            for y in x['instances']:
                if y['split'] == split:
                    self.samples.append((x['gloss'] + '/' + y['video_id'] + '.npy', i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        full_path = os.path.join(self.data_path, path)

        # Lazy load: only read file when needed
        data = np.load(full_path)  # shape like (2, 60, 67) or (3, 64, 64)
        data = torch.tensor(np.transpose(data, (2, 0, 1)), dtype=torch.float32)
        
        if self.pad:
            zero_channel = torch.zeros((1, data.shape[1], data.shape[2]), dtype=data.dtype)
            data = torch.cat([data, zero_channel], dim=0)

        if self.split == 'train' and self.noise_std > 0:
            noise = torch.randn_like(data) * self.noise_std
            data += noise

        return data, label
    
class loadDataClip(Dataset):
    def __init__(self, classes, split, data_path='WLASL2000/landmarks/', json_path='WLASL2000/WLASL_v0.3.json'):
        self.data_path = data_path
        self.split = split

        # Load metadata only (paths and labels)
        self.samples = []  # List of (filepath, label)
        f = json.load(open(json_path, 'r'))
        for i, x in enumerate(f[:classes]):
            for y in x['instances']:
                if y['split'] == split:
                    self.samples.append((x['gloss'] + '/' + y['video_id'] + '.npy', i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        full_path = os.path.join(self.data_path, path)

        # Lazy load: only read file when needed
        data = np.load(full_path)  # shape like (2, 60, 67) or (3, 64, 64)
        data = torch.tensor(np.transpose(data[:,:57,:], (2, 0, 1)), dtype=torch.float32)
        
        return data, label