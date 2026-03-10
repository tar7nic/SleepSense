"""
deep_models.py
--------------
PyTorch-based deep learning models for sleep apnea severity classification.

Models:
  - SleepCNN1D  : 1D Convolutional Neural Network
  - SleepLSTM   : Bidirectional LSTM with attention
  - DeepTrainer  : Training loop with early stopping
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging

logger = setup_logging()
config = load_config()


# ── Dataset ───────────────────────────────────────────────────────────────────

class SleepEpochDataset(Dataset):
    """PyTorch Dataset for sleep epoch feature vectors."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── 1D CNN ────────────────────────────────────────────────────────────────────

class SleepCNN1D(nn.Module):
    """
    1D Convolutional Neural Network for tabular feature classification.
    Input: (batch, n_features) — reshaped to (batch, 1, n_features).
    Output: (batch, n_classes)
    """
    def __init__(self, n_features: int, n_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.n_features = n_features
        self.n_classes = n_classes

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # Global average pooling
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features) → (batch, 1, n_features)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return self.classifier(x)


# ── Bidirectional LSTM with Attention ─────────────────────────────────────────

class AttentionLayer(nn.Module):
    """Simple scaled dot-product self-attention."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Linear(hidden_size * 2, 1)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out: (batch, seq_len, hidden*2)
        scores = self.attention(lstm_out).squeeze(-1)       # (batch, seq_len)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1) # (batch, seq_len, 1)
        context = (lstm_out * weights).sum(dim=1)            # (batch, hidden*2)
        return context


class SleepLSTM(nn.Module):
    """
    Bidirectional LSTM with attention for sleep epoch classification.
    Input: (batch, n_features) — reshaped as single-timestep sequence.
    For temporal modeling: (batch, seq_len, n_features).
    """
    def __init__(self, n_features: int, n_classes: int = 4,
                 hidden_size: int = 128, n_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size

        self.input_proj = nn.Linear(n_features, hidden_size)
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.attention = AttentionLayer(hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features) or (batch, seq_len, n_features)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # treat as single timestep
        # Project to hidden_size
        x = self.input_proj(x)   # (batch, seq_len, hidden_size)
        x = self.dropout(x)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)
        context = self.attention(lstm_out)   # (batch, hidden*2)
        return self.classifier(context)


# ── Deep Trainer ──────────────────────────────────────────────────────────────

class DeepTrainer:
    """Training loop for PyTorch models with early stopping and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        n_classes: int = 4,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = None,
        save_dir: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.n_classes = n_classes
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=5, factor=0.5)
        self.criterion = nn.CrossEntropyLoss()
        self.save_dir = Path(save_dir or config["paths"]["models_saved"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    def _run_epoch(self, loader: DataLoader, train: bool = True) -> Tuple[float, float]:
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total_loss += loss.item() * len(y_batch)
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)
        return total_loss / total, correct / total

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        patience: int = 10,
        model_name: str = "deep_model",
    ) -> Dict:
        """Train model with early stopping. Returns training history."""
        train_ds = SleepEpochDataset(X_train, y_train)
        val_ds = SleepEpochDataset(X_val, y_val)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        best_val_loss = np.inf
        patience_counter = 0
        best_path = self.save_dir / f"{model_name}_best.pt"

        for ep in range(1, epochs + 1):
            tr_loss, tr_acc = self._run_epoch(train_loader, train=True)
            val_loss, val_acc = self._run_epoch(val_loader, train=False)
            self.scheduler.step(val_loss)

            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(val_acc)

            if ep % 10 == 0 or ep == 1:
                logger.info(f"[{model_name}] Epoch {ep:03d}/{epochs} | "
                            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
                            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), str(best_path))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"[{model_name}] Early stopping at epoch {ep}")
                    break

        # Load best weights
        self.model.load_state_dict(torch.load(str(best_path), map_location=self.device))
        logger.info(f"[{model_name}] Training complete. Best val loss: {best_val_loss:.4f}")
        return self.history

    def predict_proba(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Return softmax probabilities."""
        self.model.eval()
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        probs = []
        with torch.no_grad():
            for (X_batch,) in loader:
                X_batch = X_batch.to(self.device)
                logits = self.model(X_batch)
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Return class predictions."""
        return self.predict_proba(X, batch_size).argmax(axis=1)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate model and return metrics dict."""
        from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
        y_prob = self.predict_proba(X_test)
        y_pred = y_prob.argmax(axis=1)
        try:
            auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
        except Exception:
            auc = 0.0
        return {
            "roc_auc_macro": auc,
            "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "y_pred": y_pred.tolist(),
            "y_prob": y_prob.tolist(),
            "y_test": y_test.tolist(),
        }


def train_deep_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    n_classes: int = 4,
    epochs: int = 50,
    batch_size: int = 64,
    save_dir: str = None,
) -> Dict:
    """Train both CNN and LSTM models and return their metrics."""
    from sklearn.model_selection import train_test_split
    save_dir = save_dir or config["paths"]["models_saved"]
    n_features = X_train.shape[1]

    # Validation split from training data
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
    )

    results = {}
    for model_cls, name in [(SleepCNN1D, "CNN1D"), (SleepLSTM, "LSTM")]:
        logger.info(f"\nTraining {name}...")
        try:
            model = model_cls(n_features=n_features, n_classes=n_classes)
            trainer = DeepTrainer(model, n_classes=n_classes, save_dir=save_dir)
            trainer.fit(X_tr, y_tr, X_val, y_val, epochs=epochs, batch_size=batch_size, model_name=name)
            metrics = trainer.evaluate(X_test, y_test)
            metrics["model_name"] = name
            metrics["label_names"] = ["None", "Mild", "Moderate", "Severe"]
            results[name] = metrics
            logger.info(f"[{name}] Test AUC: {metrics['roc_auc_macro']:.4f} | F1: {metrics['f1_macro']:.4f}")
        except Exception as e:
            logger.error(f"Failed to train {name}: {e}")

    return results
