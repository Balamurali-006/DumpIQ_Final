import torch
import torch.nn as nn
import torch.nn.functional as F

class PointNetClassifier(nn.Module):
    """
    Lightweight PointNet classifier for local 3D terrain scan.
    Input shape: (B, 3, N) where:
      - B = Batch size
      - 3 = Feature dimensions (dx, dy, height)
      - N = Number of points (9 points in a 3x3 local scan)
    """
    def __init__(self, num_classes=3, num_points=9):
        super(PointNetClassifier, self).__init__()
        
        # Point-wise MLP layers
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        
        # Fully connected classification layers
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.bn_fc2 = nn.BatchNorm1d(64)

    def forward(self, x):
        # Input shape: (B, 3, N)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Max pool over the point dimension (symmetric function)
        # Shape becomes: (B, 256, 1)
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 256)
        
        # MLP classifier
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.fc3(x)
        return x
