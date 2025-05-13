"""
anomaly_detector.py
--------------------
Unsupervised anomaly detection for SpO2 desaturation events.

Methods:
  - IsolationForestDetector  : sklearn IsolationForest wrapper
  - SpO2Autoencoder          : PyTorch reconstruction-error autoencoder
  - AnomalyEvaluator         : precision / recall against annotated events
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

from src.utils import load_config, setup_logging, save_json

logger = setup_logging()
config = load_config()


# ── Isolation Forest ─────────────────────────────────────────────────────────

class IsolationForestDetector:
    """Wrapper around sklearn IsolationForest for tabular feature anomaly detection."""

    def __init__(self, contamination: float = None, random_state: int = 42):
        self.contamination = contamination or config["anomaly_detection"]["contamination"]
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=200,
            max_features=1.0,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """Fit on normal/unlabeled data."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.fitted = True
        logger.info(f"IsolationForest fitted on {X.shape[0]} samples × {X.shape[1]} features")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict: 1 = normal, -1 = anomaly (sklearn convention). Returns binary 0/1 (1=anomaly)."""
        X_scaled = self.scaler.transform(X)
        raw = self.model.predict(X_scaled)
        return (raw == -1).astype(int)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores. Higher = more anomalous.
        sklearn decision_function: negative = more anomalous, so we negate it.
        """
        X_scaled = self.scaler.transform(X)
        return -self.model.decision_function(X_scaled)

    def save(self, path: str):
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)
        logger.info(f"IsolationForest saved → {path}")

    def load(self, path: str) -> "IsolationForestDetector":
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.fitted = True
        return self


# ── SpO2 Autoencoder ──────────────────────────────────────────────────────────

class AutoencoderNet(nn.Module):
    """Simple feedforward autoencoder for reconstruction-error anomaly detection."""

    def __init__(self, input_dim: int, latent_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        h1 = max(64, input_dim // 2)
        h2 = max(32, input_dim // 4)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2),        nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h2, latent_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h2, h1),         nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class SpO2Autoencoder:
    """
    PyTorch autoencoder trained on normal SpO2 feature vectors.
    Anomaly detection via reconstruction error.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        device: str = None,
        save_dir: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = AutoencoderNet(input_dim, latent_dim).to(self.device)
        self.scaler = StandardScaler()
        self.threshold = None
        self.save_dir = Path(save_dir or config["paths"]["models_saved"])
        self.history = {"train_loss": [], "val_loss": []}

    def fit(
        self,
        X: np.ndarray,
        epochs: int = None,
        batch_size: int = None,
        lr: float = None,
        val_fraction: float = 0.1,
        patience: int = 10,
    ) -> "SpO2Autoencoder":
        epochs = epochs or config["anomaly_detection"]["autoencoder_epochs"]
        batch_size = batch_size or config["anomaly_detection"]["autoencoder_batch_size"]
        lr = lr or config["anomaly_detection"]["autoencoder_lr"]

        X_scaled = self.scaler.fit_transform(X)

        # Split
        n_val = max(1, int(len(X_scaled) * val_fraction))
        idx = np.random.permutation(len(X_scaled))
        X_val = X_scaled[idx[:n_val]]
        X_tr = X_scaled[idx[n_val:]]

        train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32))
        val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        optimizer = optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = nn.MSELoss()
        best_val_loss = np.inf
        patience_counter = 0
        best_path = self.save_dir / "autoencoder_best.pt"

        self.net.train()
        for ep in range(1, epochs + 1):
            # Train
            tr_losses = []
            for (Xb,) in train_loader:
                Xb = Xb.to(self.device)
                out = self.net(Xb)
                loss = criterion(out, Xb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                tr_losses.append(loss.item())

            # Validate
            self.net.eval()
            val_losses = []
            with torch.no_grad():
                for (Xb,) in val_loader:
                    Xb = Xb.to(self.device)
                    out = self.net(Xb)
                    val_losses.append(criterion(out, Xb).item())
            self.net.train()

            tr_loss = float(np.mean(tr_losses))
            val_loss = float(np.mean(val_losses))
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(val_loss)
            scheduler.step(val_loss)

            if ep % 10 == 0 or ep == 1:
                logger.info(f"[Autoencoder] Epoch {ep:03d}/{epochs} | Train: {tr_loss:.5f} | Val: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.net.state_dict(), str(best_path))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"[Autoencoder] Early stopping at epoch {ep}")
                    break

        self.net.load_state_dict(torch.load(str(best_path), map_location=self.device))
        logger.info(f"[Autoencoder] Training done. Best val loss: {best_val_loss:.5f}")
        return self

    def reconstruction_error(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Compute per-sample MSE reconstruction error."""
        X_scaled = self.scaler.transform(X)
        ds = TensorDataset(torch.tensor(X_scaled, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        errors = []
        self.net.eval()
        with torch.no_grad():
            for (Xb,) in loader:
                Xb = Xb.to(self.device)
                out = self.net(Xb)
                mse = ((out - Xb) ** 2).mean(dim=1).cpu().numpy()
                errors.append(mse)
        return np.concatenate(errors)

    def set_threshold(self, X_normal: np.ndarray, percentile: float = None) -> float:
        """Set anomaly threshold from reconstruction errors on normal data."""
        percentile = percentile or config["anomaly_detection"]["anomaly_threshold_percentile"]
        errors = self.reconstruction_error(X_normal)
        self.threshold = float(np.percentile(errors, percentile))
        logger.info(f"[Autoencoder] Threshold set at {percentile}th percentile: {self.threshold:.5f}")
        return self.threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary anomaly predictions (1 = anomaly)."""
        if self.threshold is None:
            raise RuntimeError("Call set_threshold() before predict().")
        errors = self.reconstruction_error(X)
        return (errors > self.threshold).astype(int)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Return reconstruction errors as anomaly scores."""
        return self.reconstruction_error(X)

    def save(self, path: str):
        torch.save({
            "state_dict": self.net.state_dict(),
            "scaler": self.scaler,
            "threshold": self.threshold,
        }, path)
        logger.info(f"Autoencoder saved → {path}")


# ── Anomaly Evaluator ─────────────────────────────────────────────────────────

class AnomalyEvaluator:
    """Evaluate anomaly detection against ground-truth desaturation events."""

    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray = None) -> Dict:
        """
        y_true: binary ground-truth (1 = anomaly / desaturation event)
        y_pred: binary predictions
        scores: continuous anomaly scores (for AP calculation)
        """
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        metrics = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_true_anomalies": int(y_true.sum()),
            "n_detected": int(y_pred.sum()),
        }

        if scores is not None:
            try:
                ap = float(average_precision_score(y_true, scores))
                metrics["average_precision"] = ap
            except Exception:
                pass

        logger.info(f"Anomaly Eval → Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
        return metrics


# ── Threshold Utilities ───────────────────────────────────────────────────────

def percentile_threshold(scores: np.ndarray, percentile: float = None) -> float:
    """Set anomaly threshold at given percentile of scores."""
    percentile = percentile or config["anomaly_detection"]["anomaly_threshold_percentile"]
    return float(np.percentile(scores, percentile))


# ── Master Anomaly Detection Pipeline ────────────────────────────────────────

def run_anomaly_detection(
    df: pd.DataFrame,
    spo2_feature_cols: List[str] = None,
    save_dir: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict:
    """
    Full anomaly detection pipeline on feature DataFrame.

    Fixes vs. the original version:
      1. Fits on a TRAIN split and evaluates on a separate held-out TEST
         split (previously fit() and evaluate() used the same full df,
         which inflates/misrepresents both precision and recall).
      2. Trains the autoencoder only on epochs flagged as NORMAL in the
         training split, matching its intended design (previously it
         trained on all epochs including anomalies, which shrinks the
         reconstruction-error gap between normal and anomalous epochs).
      3. Calibrates contamination / threshold percentile to the actual
         observed anomaly rate in the training data instead of a fixed
         95th percentile / 10% contamination, which was capping detected
         anomalies far below the true anomaly rate and silently capping
         recall.

    Returns dict with:
      - if_scores, if_predictions
      - ae_scores, ae_predictions
      - combined_scores, combined_predictions
      - metrics (if 'spo2_is_anomaly' column exists in df), computed on
        the held-out test split only
    """
    save_dir = save_dir or config["paths"]["models_saved"]
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    if spo2_feature_cols:
        feat_cols = [c for c in spo2_feature_cols if c in df.columns]
    else:
        meta = ["epoch_idx", "subject_id", "is_good_epoch", "sleep_stage",
                "severity", "ahi", "saved_at", "spo2_is_anomaly"]
        feat_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in meta]

    has_labels = "spo2_is_anomaly" in df.columns

    # Held-out split, grouped by subject where possible so we never
    # evaluate on the same epochs (or subjects) the model trained on.
    if "subject_id" in df.columns:
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(df, groups=df["subject_id"].values))
    else:
        from sklearn.model_selection import train_test_split as tts
        train_idx, test_idx = tts(np.arange(len(df)), test_size=test_size, random_state=random_state)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    X_train_full = train_df[feat_cols].fillna(0).values.astype(np.float32)
    X_test = test_df[feat_cols].fillna(0).values.astype(np.float32)

    logger.info(f"Anomaly detection — train: {X_train_full.shape[0]} epochs, "
                f"test: {X_test.shape[0]} epochs, {X_train_full.shape[1]} features")

    # Calibrate contamination / threshold to the OBSERVED anomaly rate in
    # training data, instead of blindly assuming 5-10%.
    if has_labels:
        train_anomaly_rate = float(train_df["spo2_is_anomaly"].fillna(0).mean())
        contamination = float(np.clip(train_anomaly_rate, 0.01, 0.5))
        ae_percentile = float(np.clip(100 * (1 - train_anomaly_rate), 50, 99))
        logger.info(f"Calibrated contamination={contamination:.3f}, "
                    f"AE threshold percentile={ae_percentile:.1f} "
                    f"(observed train anomaly rate={train_anomaly_rate:.3f})")
    else:
        contamination = config["anomaly_detection"]["contamination"]
        ae_percentile = config["anomaly_detection"]["anomaly_threshold_percentile"]

    # 1. Isolation Forest — fit on train, score/predict on held-out test
    logger.info("\n--- Isolation Forest ---")
    ifd = IsolationForestDetector(contamination=contamination)
    ifd.fit(X_train_full)
    if_scores = ifd.anomaly_scores(X_test)
    if_preds = ifd.predict(X_test)
    ifd.save(str(Path(save_dir) / "isolation_forest.pkl"))

    # 2. Autoencoder — train ONLY on epochs flagged normal in the training split
    logger.info("\n--- SpO2 Autoencoder ---")
    if has_labels:
        normal_mask = train_df["spo2_is_anomaly"].fillna(0).values == 0
        X_train_normal = X_train_full[normal_mask]
        logger.info(f"Training autoencoder on {X_train_normal.shape[0]} normal epochs "
                    f"(excluded {(~normal_mask).sum()} flagged anomalies from AE training)")
    else:
        X_train_normal = X_train_full

    ae = SpO2Autoencoder(input_dim=X_train_full.shape[1], save_dir=save_dir)
    ae.fit(X_train_normal, epochs=config["anomaly_detection"]["autoencoder_epochs"])
    ae.set_threshold(X_train_normal, percentile=ae_percentile)
    ae_scores = ae.anomaly_scores(X_test)
    ae_preds = ae.predict(X_test)
    ae.save(str(Path(save_dir) / "autoencoder.pt"))

    # 3. Combined score (normalized average), threshold also calibrated
    combined_scores = (if_scores / (if_scores.max() + 1e-8) + ae_scores / (ae_scores.max() + 1e-8)) / 2
    combined_thresh = percentile_threshold(combined_scores, percentile=ae_percentile)
    combined_preds = (combined_scores > combined_thresh).astype(int)

    results = {
        "if_scores": if_scores,
        "if_predictions": if_preds,
        "ae_scores": ae_scores,
        "ae_predictions": ae_preds,
        "combined_scores": combined_scores,
        "combined_predictions": combined_preds,
        "n_epochs": len(X_test),
        "n_anomalies_if": int(if_preds.sum()),
        "n_anomalies_ae": int(ae_preds.sum()),
        "n_anomalies_combined": int(combined_preds.sum()),
    }

    # Evaluate on the held-out TEST split only
    if has_labels:
        y_true = test_df["spo2_is_anomaly"].fillna(0).values.astype(int)
        for name, preds, scores in [
            ("IsolationForest", if_preds, if_scores),
            ("Autoencoder", ae_preds, ae_scores),
            ("Combined", combined_preds, combined_scores),
        ]:
            m = AnomalyEvaluator.evaluate(y_true, preds, scores)
            results[f"metrics_{name}"] = m

    # Save metrics
    saveable = {k: v for k, v in results.items() if not isinstance(v, np.ndarray)}
    save_json(saveable, f"{config['paths']['models_results']}/anomaly_metrics.json")

    return results
