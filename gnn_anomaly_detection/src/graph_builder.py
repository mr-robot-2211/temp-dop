import numpy as np
import torch

def build_similarity_graph(X, gamma=1.0, delta=1.0):
    """
    Builds static graph based on Gaussian similarity of user profiles.
    X: np.ndarray of shape (T, N, F)
    Returns edge_index, edge_weight
    """
    # Handle different input shapes
    if len(X.shape) == 4:  # (batch, time, nodes, features)
        user_profiles = X.mean(axis=(0, 1))  # Average over batch and time
    else:  # (time, nodes, features)
        user_profiles = X.mean(axis=0)  # Average over time
    
    # Manual computation of pairwise distances
    N, F = user_profiles.shape
    dist_matrix = np.zeros((N, N))
    
    for i in range(N):
        for j in range(N):
            dist_matrix[i, j] = np.sqrt(np.sum((user_profiles[i] - user_profiles[j]) ** 2))
    
    # Apply Gaussian similarity
    W = np.exp(- (dist_matrix ** 2) / gamma)
    W[dist_matrix > delta] = 0.0
    
    # Convert to sparse format manually
    edge_index = []
    edge_weight = []
    
    for i in range(N):
        for j in range(N):
            if W[i, j] > 0 and i != j:  # Skip self-loops
                edge_index.append([i, j])
                edge_weight.append(W[i, j])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    
    return edge_index, edge_weight
