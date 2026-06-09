import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

from pilenet_model import PointNetClassifier

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

class TerrainPointCloudDataset(Dataset):
    """
    Synthetic dataset representing local 3x3 scans.
    Features: (dx, dy, height)
    Classes:
      - 0: Free / Clear Road (heights ~0m)
      - 1: Truck Obstacle (heights ~4-6.5m representing physical truck height)
      - 2: Pile Obstacle (heights ~2.5-18m representing dump piles)
    """
    def __init__(self, num_samples=1000):
        self.samples = []
        self.labels = []
        
        # Grid grid coordinates for 3x3 window: dx in [-1,0,1], dy in [-1,0,1]
        grid_coords = []
        for dx in [-1.0, 0.0, 1.0]:
            for dy in [-1.0, 0.0, 1.0]:
                grid_coords.append((dx, dy))
        grid_coords = np.array(grid_coords) # shape (9, 2)
        
        # Generate Class 0: Free Ground
        for _ in range(num_samples):
            # Normal flat ground: heights close to 0
            heights = np.random.uniform(0.0, 0.05, size=(9, 1))
            pt_cloud = np.hstack([grid_coords, heights]) # shape (9, 3)
            # Transpose to shape (3, 9) for Conv1D in PointNet
            self.samples.append(pt_cloud.T.astype(np.float32))
            self.labels.append(0)
            
        # Generate Class 1: Truck Obstacle
        for _ in range(num_samples):
            # Ground with 1-3 cells occupied by a truck (height of truck ~4.0 to 6.5m)
            heights = np.random.uniform(0.0, 0.05, size=(9, 1))
            num_truck_cells = random.randint(1, 3)
            truck_indices = random.sample(range(9), num_truck_cells)
            for idx in truck_indices:
                heights[idx] = random.uniform(4.0, 6.5)
            pt_cloud = np.hstack([grid_coords, heights])
            self.samples.append(pt_cloud.T.astype(np.float32))
            self.labels.append(1)
            
        # Generate Class 2: Pile Obstacle
        for _ in range(num_samples):
            # Ground with 1-9 cells occupied by a dump pile (height of pile ~2.5 to 18.0m)
            heights = np.random.uniform(0.0, 0.05, size=(9, 1))
            num_pile_cells = random.randint(1, 9)
            pile_indices = random.sample(range(9), num_pile_cells)
            for idx in pile_indices:
                heights[idx] = random.uniform(2.5, 18.0)
            pt_cloud = np.hstack([grid_coords, heights])
            self.samples.append(pt_cloud.T.astype(np.float32))
            self.labels.append(2)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


def train():
    print("Generating synthetic 3D point cloud dataset...")
    dataset = TerrainPointCloudDataset(num_samples=1000)
    
    # Train / Test split
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    model = PointNetClassifier(num_classes=3, num_points=9)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    epochs = 15
    print(f"Training PointNetClassifier for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
        epoch_loss = total_loss / len(train_dataset)
        epoch_acc = correct / total
        
        # Test evaluation
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for test_inputs, test_targets in test_loader:
                test_outputs = model(test_inputs)
                _, test_pred = test_outputs.max(1)
                test_total += test_targets.size(0)
                test_correct += test_pred.eq(test_targets).sum().item()
                
        test_acc = test_correct / test_total
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%")
        
    # Save the model weights
    config_dir = os.path.join(os.path.dirname(__file__), "..", "config")
    os.makedirs(config_dir, exist_ok=True)
    model_path = os.path.join(config_dir, "pilenet_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\nPointNet model trained successfully and saved to: {model_path}")

if __name__ == "__main__":
    train()
