import torch
import torch.nn as nn
import torch.nn.functional as F

class NodeEmbedding(nn.Module):
    def __init__(self, num_nodes, embedding_dim):
        super(NodeEmbedding, self).__init__()
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        
    def forward(self):
        return self.embedding.weight

class SimpleGCN(nn.Module):
    """Simple Graph Convolution without external dependencies"""
    def __init__(self, in_channels, out_channels):
        super(SimpleGCN, self).__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        
    def forward(self, x, edge_index, edge_weight):
        # x: [N, F], edge_index: [2, E], edge_weight: [E]
        N = x.size(0)
        
        # Create adjacency matrix
        adj = torch.zeros(N, N, device=x.device)
        adj[edge_index[0], edge_index[1]] = edge_weight
        
        # Add self-loops
        adj = adj + torch.eye(N, device=x.device)
        
        # Normalize
        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0
        norm = degree_inv_sqrt.unsqueeze(0) * adj * degree_inv_sqrt.unsqueeze(1)
        
        # Apply convolution
        x = self.linear(x)
        x = torch.mm(norm, x)
        
        return x

class STGNN(nn.Module):
    def __init__(self, num_nodes, input_dim, hidden_dim):
        super(STGNN, self).__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.node_emb = NodeEmbedding(num_nodes, hidden_dim)
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.gcn = SimpleGCN(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, edge_index, edge_weight):
        # x: [batch, time, nodes, features]
        b, T, N, F = x.size()
        x = self.encoder(x)
        x = x + self.node_emb().unsqueeze(0).unsqueeze(0)  # broadcast node embeddings
        
        # Process each node's time series with GRU
        x_perm = x.permute(0, 2, 1, 3).reshape(b * N, T, -1)
        h, _ = self.gru(x_perm)
        h = h[:, -1, :]  # Take last hidden state
        h = h.view(b, N, -1)
        
        # Apply GCN for spatial modeling
        z_list = []
        for i in range(b):
            z_i = self.gcn(h[i], edge_index, edge_weight)
            z_list.append(z_i)
        z = torch.stack(z_list, dim=0)
        
        out = self.decoder(z)
        return out  # [batch, nodes, features]
