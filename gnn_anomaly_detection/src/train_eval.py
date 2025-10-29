import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from tqdm import tqdm

def train(model, train_loader, val_loader, edge_index, edge_weight, device, epochs=50, lr=1e-3):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_val = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, Y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            X, Y = X.to(device), Y.squeeze(1).to(device)
            optimizer.zero_grad()
            preds = model(X, edge_index, edge_weight)
            loss = criterion(preds, Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_loss = evaluate_loss(model, val_loader, edge_index, edge_weight, device, criterion)
        print(f"Epoch {epoch+1} | Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "best_model.pt")
            print("OK Saved best model.")
    print("Training finished.")

def train_with_tracking(model, train_loader, val_loader, edge_index, edge_weight, device, epochs=50, lr=1e-3):
    """Train model with detailed loss tracking for results storage"""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_val = float('inf')
    
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, Y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            X, Y = X.to(device), Y.squeeze(1).to(device)
            optimizer.zero_grad()
            preds = model(X, edge_index, edge_weight)
            loss = criterion(preds, Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_loss = evaluate_loss(model, val_loader, edge_index, edge_weight, device, criterion)
        
        # Track losses
        train_losses.append(total_loss)
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1} | Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "best_model.pt")
            print("OK Saved best model.")
    
    print("Training finished.")
    return train_losses, val_losses

def evaluate_loss(model, loader, edge_index, edge_weight, device, criterion):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X, Y in loader:
            X, Y = X.to(device), Y.squeeze(1).to(device)
            preds = model(X, edge_index, edge_weight)
            val_loss += criterion(preds, Y).item()
    return val_loss

def anomaly_detection(model, test_loader, edge_index, edge_weight, device, threshold_q=0.95):
    model.eval()
    all_scores = []
    with torch.no_grad():
        for X, Y in test_loader:
            X, Y = X.to(device), Y.squeeze(1).to(device)
            preds = model(X, edge_index, edge_weight)
            errs = (preds - Y).pow(2).mean(dim=[1,2])
            all_scores.append(errs.cpu().numpy())

    scores = np.concatenate(all_scores)
    thr = np.quantile(scores, threshold_q)
    preds = (scores > thr).astype(int)

    print(f"Anomaly Detection Results:")
    print(f"Threshold (95th percentile): {thr:.4f}")
    print(f"Number of anomalies detected: {preds.sum()}")
    print(f"Total samples: {len(preds)}")
    print(f"Anomaly rate: {preds.mean():.3f}")
    print(f"Top 10 anomaly scores: {np.sort(scores)[-10:]}")
    
    return scores, preds
