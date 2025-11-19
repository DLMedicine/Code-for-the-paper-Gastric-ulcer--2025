"""
Core Siamese Network Architecture for Treatment Effect Analysis
- Twin network with contrastive loss
- Input: Pre/post-treatment numerical features
- Output: Treatment effect embeddings
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.preprocessing import StandardScaler


# ============================================================================
# Dataset Class
# ============================================================================
class SiameseDataset(Dataset):
    """Dataset for paired pre/post-treatment samples"""

    def __init__(self, arr_pre, arr_post, pair_list):
        self.arr_pre = arr_pre
        self.arr_post = arr_post
        self.pairs = pair_list

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, y = self.pairs[idx]
        x_i = self.arr_pre[i].astype(np.float32)
        x_j = self.arr_post[j].astype(np.float32)
        return x_i, x_j, np.float32(y)


# ============================================================================
# Siamese Network Architecture
# ============================================================================
class SiameseEncoder(nn.Module):
    """
    Siamese encoder network architecture:
    - Input layer: Variable dimension (based on features)
    - Hidden layer: 128 neurons with ReLU activation
    - Embedding layer: 64-dimensional output
    """

    def __init__(self, input_dim, hidden_dim=128, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================================
# Contrastive Loss Function
# ============================================================================
def contrastive_loss(z1, z2, y, margin=1.0):
    """
    Contrastive loss for siamese networks
    - Positive pairs (y=1): Minimize distance
    - Negative pairs (y=0): Maximize distance beyond margin

    Args:
        z1, z2: Embedding vectors
        y: Labels (1 for same patient, 0 for different)
        margin: Distance threshold for negative pairs
    """
    diff = z1 - z2
    dist_sq = torch.sum(diff * diff, dim=1)
    dist = torch.sqrt(dist_sq + 1e-9)

    pos_part = y * 0.5 * dist_sq
    neg_part = (1 - y) * 0.5 * F.relu(margin - dist).pow(2)
    loss = pos_part + neg_part
    return loss.mean()


# ============================================================================
# Utility Functions
# ============================================================================
def build_pairs(arr_pre, arr_post, neg_ratio=3):
    """
    Build positive and negative pairs for training
    - Positive pairs: Same patient pre/post treatment
    - Negative pairs: Different patients
    """
    M = arr_pre.shape[0]
    # Positive pairs (same patient)
    pos_pairs = [(i, i, 1.0) for i in range(M)]

    # Negative pairs (different patients)
    num_neg = neg_ratio * M
    neg_pairs = []
    while len(neg_pairs) < num_neg:
        i = np.random.randint(0, M)
        j = np.random.randint(0, M)
        if i != j:
            neg_pairs.append((i, j, 0.0))

    all_pairs = pos_pairs + neg_pairs
    np.random.shuffle(all_pairs)
    return all_pairs


def predict_label(z1, z2, threshold=0.5):
    """
    Predict whether two embeddings belong to same patient
    Returns predictions and distances
    """
    dist = torch.sqrt(torch.sum((z1 - z2)**2, dim=1) + 1e-9)
    pred = (dist < threshold).float()
    return pred, dist


# ============================================================================
# Training Pipeline
# ============================================================================
def train_siamese_network(arr_pre, arr_post, n_epochs=50, batch_size=64,
                         hidden_dim=128, emb_dim=64, lr=1e-3, margin=1.0):
    """
    Complete training pipeline for siamese network

    Args:
        arr_pre: Pre-treatment features [N, D]
        arr_post: Post-treatment features [N, D]
        n_epochs: Number of training epochs
        batch_size: Batch size for training
        hidden_dim: Hidden layer dimension
        emb_dim: Embedding dimension
        lr: Learning rate
        margin: Contrastive loss margin

    Returns:
        model: Trained siamese network
        history: Training history
    """

    # Data preprocessing
    scaler = StandardScaler()
    arr_pre = scaler.fit_transform(arr_pre)
    arr_post = scaler.transform(arr_post)

    # Train/test split
    N = len(arr_pre)
    train_ids, test_ids = train_test_split(
        np.arange(N), test_size=0.2, shuffle=True, random_state=42
    )

    arr_pre_train = arr_pre[train_ids]
    arr_post_train = arr_post[train_ids]
    arr_pre_test = arr_pre[test_ids]
    arr_post_test = arr_post[test_ids]

    # Build training pairs
    train_pairs = build_pairs(arr_pre_train, arr_post_train, neg_ratio=3)
    test_pairs = build_pairs(arr_pre_test, arr_post_test, neg_ratio=3)

    # Create datasets and dataloaders
    train_dataset = SiameseDataset(arr_pre_train, arr_post_train, train_pairs)
    test_dataset = SiameseDataset(arr_pre_test, arr_post_test, test_pairs)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = arr_pre.shape[1]
    model = SiameseEncoder(input_dim, hidden_dim, emb_dim).to(device)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Training loop
    history = {'train_loss': [], 'test_loss': [], 'test_auc': []}

    for epoch in range(n_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for x_i, x_j, y in train_loader:
            x_i = x_i.to(device)
            x_j = x_j.to(device)
            y = y.to(device)

            z_i = model(x_i)
            z_j = model(x_j)
            loss = contrastive_loss(z_i, z_j, y, margin=margin)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Evaluation phase
        model.eval()
        test_loss = 0.0
        y_true_list = []
        y_score_list = []

        with torch.no_grad():
            for x_i, x_j, y in test_loader:
                x_i = x_i.to(device)
                x_j = x_j.to(device)
                y = y.to(device)

                z_i = model(x_i)
                z_j = model(x_j)
                loss = contrastive_loss(z_i, z_j, y, margin=margin)
                test_loss += loss.item()

                # Calculate distances for AUC
                dist = torch.sqrt(torch.sum((z_i - z_j)**2, dim=1) + 1e-9)
                y_true_list.extend(y.cpu().numpy())
                y_score_list.extend((-dist).cpu().numpy())

        avg_test_loss = test_loss / len(test_loader)
        test_auc = roc_auc_score(y_true_list, y_score_list)

        history['train_loss'].append(avg_train_loss)
        history['test_loss'].append(avg_test_loss)
        history['test_auc'].append(test_auc)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{n_epochs}, "
                  f"Train Loss: {avg_train_loss:.4f}, "
                  f"Test Loss: {avg_test_loss:.4f}, "
                  f"Test AUC: {test_auc:.4f}")

    return model, history


# ============================================================================
# Inference Functions
# ============================================================================
def extract_treatment_effects(model, arr_pre, arr_post):
    """
    Extract treatment effect embeddings for all samples

    Returns:
        diff_embeddings: Treatment effect vectors
    """
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        z_pre = model(torch.tensor(arr_pre, dtype=torch.float32).to(device))
        z_post = model(torch.tensor(arr_post, dtype=torch.float32).to(device))

    embeddings_pre = z_pre.cpu().numpy()
    embeddings_post = z_post.cpu().numpy()
    diff_embeddings = embeddings_post - embeddings_pre

    return diff_embeddings


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    # Example: Synthetic data
    np.random.seed(42)
    N_samples = 1000
    N_features = 50

    # Simulate pre/post treatment data
    arr_pre = np.random.randn(N_samples, N_features)
    arr_post = arr_pre + np.random.randn(N_samples, N_features) * 0.3  # Add treatment effect

    print(f"Training siamese network on {N_samples} samples with {N_features} features")

    # Train model
    model, history = train_siamese_network(
        arr_pre, arr_post,
        n_epochs=50,
        batch_size=64,
        hidden_dim=128,
        emb_dim=64,
        lr=1e-3,
        margin=1.0
    )

    print(f"\nFinal Test AUC: {history['test_auc'][-1]:.4f}")

    # Extract treatment effects
    treatment_effects = extract_treatment_effects(model, arr_pre, arr_post)
    print(f"Treatment effect embeddings shape: {treatment_effects.shape}")
