# src/facade_adapter/fusion.py
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "experiments" / "results"

def weighted_fusion(g_scores, c_scores, alpha=0.5):
    return alpha * g_scores + (1 - alpha) * c_scores

def train_meta(g_scores, c_scores, labels):
    X = np.vstack([g_scores, c_scores]).T
    clf = LogisticRegression(max_iter=1000).fit(X, labels)
    return clf

if __name__ == "__main__":
    # CURSOR: load your graph-based scores saved by your STGNN left-branch
    graph_scores_path = ROOT / "experiments" / "graph" / "graph_scores.npy"
    context_scores_path = ROOT / "experiments" / "clustering" / "context_scores.npy"
    labels_path = ROOT / "data" / "labels.npy"   # optional: if you have labels

    g = np.load(graph_scores_path)        # shape (N,)
    c = np.load(context_scores_path)      # shape (N,)
    if Path(labels_path).exists():
        y = np.load(labels_path)
        clf = train_meta(g, c, y)
        preds = clf.predict_proba(np.vstack([g,c]).T)[:,1]
        print("Meta AUC:", roc_auc_score(y, preds))
    else:
        fused = weighted_fusion(g, c, alpha=0.6)
        # Save fused
        EXP_DIR.mkdir(parents=True, exist_ok=True)
        np.save(EXP_DIR / "fused_scores.npy", fused)
        print("Saved fused scores to", EXP_DIR / "fused_scores.npy")
