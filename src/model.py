import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

def get_beta_schedule(T, beta_start=1e-4, beta_end=0.04):
    return torch.linspace(beta_start, beta_end, T)

T = 100
beta = get_beta_schedule(T)
alpha = 1 - beta
alpha_cumprod = torch.cumprod(alpha, dim=0)
sqrt_alphas = torch.sqrt(alpha_cumprod)
sqrt_minus_alphas = torch.sqrt(1 - alpha_cumprod)

class ImageDataset(Dataset):
    def __init__(self, images):
        self.data = torch.tensor(images, dtype=torch.float32) 
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx].unsqueeze(0)

def forward_diffusion_sample(x_0, t, device=device):
    noise = torch.randn_like(x_0).to(device)
    sqrt_alphas_t = sqrt_alphas[t].to(device)
    sqrt_minus_alphas_t = sqrt_minus_alphas[t].to(device)
    return sqrt_alphas_t * x_0 + sqrt_minus_alphas_t * noise, noise

class DenoiseModel(nn.Module):
    def __init__(self, img_size):
        super()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_size * img_size, 512),
            nn.ReLU(),
            nn.Linear(512, img_size * img_size),
            nn.Unflatten(1, (1, img_size, img_size))
        )

        def forward(self, x, t):
            return self.fc(x)
