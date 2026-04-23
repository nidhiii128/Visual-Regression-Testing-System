"""
autoencoder.py — Convolutional Autoencoder for Visual Anomaly Detection (Stage 4).

Architecture: Encoder compresses image to latent space → Decoder reconstructs.
Anomaly score = pixel-level reconstruction error (MSE).

This stage is OPTIONAL. Set autoencoder.enabled: true in config.yaml to activate.
Requires a trained model; training utilities are included.
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

from src.utils import setup_logger, clamp

logger = setup_logger("autoencoder")


# ---------------------------------------------------------------------------
# Model Definition (PyTorch)
# ---------------------------------------------------------------------------

def _build_model(latent_dim: int = 128, input_channels: int = 3):
    """
    Build a convolutional autoencoder.

    Architecture:
        Encoder: 3 × Conv2d + ReLU + MaxPool → Flatten → Linear(latent)
        Decoder: Linear(latent) → Unflatten → 3 × ConvTranspose2d + ReLU → Sigmoid

    Args:
        latent_dim: Size of the compressed representation vector.
        input_channels: 3 for RGB, 1 for grayscale.

    Returns:
        (encoder, decoder) tuple as nn.Sequential modules.
    """
    try:
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError("PyTorch required for autoencoder: pip install torch") from exc

    encoder = nn.Sequential(
        # Block 1: 256×256 → 128×128
        nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # Block 2: 128×128 → 64×64
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # Block 3: 64×64 → 32×32
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # Flatten → latent
        nn.Flatten(),
        nn.Linear(128 * 32 * 32, latent_dim),
        nn.ReLU(inplace=True),
    )

    decoder = nn.Sequential(
        nn.Linear(latent_dim, 128 * 32 * 32),
        nn.ReLU(inplace=True),
        nn.Unflatten(1, (128, 32, 32)),

        # Block 1: 32×32 → 64×64
        nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
        nn.ReLU(inplace=True),

        # Block 2: 64×64 → 128×128
        nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
        nn.ReLU(inplace=True),

        # Block 3: 128×128 → 256×256
        nn.ConvTranspose2d(32, input_channels, kernel_size=2, stride=2),
        nn.Sigmoid(),
    )

    return encoder, decoder


class ConvAutoencoder:
    """
    Thin wrapper around the encoder-decoder pair.

    Manages forward passes for reconstruction and error computation.
    """

    def __init__(self, latent_dim: int = 128, input_size: Tuple[int, int] = (256, 256)):
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError("PyTorch required: pip install torch") from exc

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = input_size
        self.latent_dim = latent_dim

        enc, dec = _build_model(latent_dim=latent_dim, input_channels=3)

        class _AE(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = enc
                self.decoder = dec

            def forward(self, x):
                latent = self.encoder(x)
                return self.decoder(latent)

        self.model = _AE().to(self.device)
        logger.debug(f"Autoencoder on device: {self.device}")

    def preprocess(self, img: np.ndarray) -> "torch.Tensor":
        """Resize and normalise a BGR image to a model-ready tensor."""
        import torch
        h, w = self.input_size
        resized = cv2.resize(img, (w, h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
        return tensor.unsqueeze(0).to(self.device)

    def reconstruct(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Reconstruct an image through the autoencoder.

        Returns:
            (reconstructed_bgr_image, mse_error_score)
        """
        import torch
        self.model.eval()
        with torch.no_grad():
            tensor = self.preprocess(img)
            output = self.model(tensor)

        # Convert output back to numpy uint8 BGR
        out_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_bgr = cv2.cvtColor((out_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # MSE between input and reconstruction
        inp_np = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        mse = float(np.mean((inp_np - out_np) ** 2))
        return out_bgr, mse

    def save(self, path: str | Path) -> None:
        """Save model weights to disk."""
        import torch
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), str(path))
        logger.info(f"Model saved → {path}")

    def load(self, path: str | Path) -> None:
        """Load model weights from disk."""
        import torch
        self.model.load_state_dict(torch.load(str(path), map_location=self.device))
        logger.info(f"Model loaded ← {path}")


# ---------------------------------------------------------------------------
# High-Level Anomaly Detector
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """
    Wraps ConvAutoencoder for anomaly scoring in the comparison pipeline.

    The similarity score is 1 - normalised_reconstruction_error:
        1.0 = perfect match (no anomaly)
        0.0 = completely anomalous

    Usage:
        detector = AnomalyDetector(config)
        detector.load("models/autoencoder.pth")
        score = detector.similarity_score(baseline, test)
    """

    def __init__(self, config: Dict[str, Any]):
        ae_cfg = config.get("autoencoder", {})
        self.input_size = tuple(ae_cfg.get("input_size", [256, 256]))
        self.latent_dim = ae_cfg.get("latent_dim", 128)
        self.threshold = ae_cfg.get("reconstruction_threshold", 0.05)
        self.model = ConvAutoencoder(
            latent_dim=self.latent_dim,
            input_size=self.input_size,
        )

    def load(self, path: str | Path) -> None:
        self.model.load(path)

    def similarity_score(
        self, baseline: np.ndarray, test: np.ndarray
    ) -> float:
        """
        Compute similarity between baseline and test using reconstruction error.

        The test image is fed through the autoencoder (trained on baseline data).
        High reconstruction error ↔ anomalous / changed content.

        Args:
            baseline: Reference image (used for comparison only).
            test: Test image to score.

        Returns:
            Similarity score in [0, 1].
        """
        _, test_error = self.model.reconstruct(test)

        # Normalise error to [0, 1] similarity (lower error = higher similarity)
        similarity = clamp(1.0 - (test_error / self.threshold))
        logger.debug(f"AE reconstruction MSE={test_error:.5f} → similarity={similarity:.4f}")
        return similarity

    def reconstruction_diff(
        self, img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the reconstruction and an error heatmap.

        Args:
            img: Input BGR image.

        Returns:
            (reconstructed_image, error_heatmap_bgr)
        """
        reconstructed, _ = self.model.reconstruct(img)

        # Resize reconstructed to match original
        h, w = img.shape[:2]
        rec_resized = cv2.resize(reconstructed, (w, h))

        # Error map
        diff = cv2.absdiff(img, rec_resized)
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        heatmap = cv2.applyColorMap(gray_diff * 3, cv2.COLORMAP_JET)
        return rec_resized, heatmap


# ---------------------------------------------------------------------------
# Training Utility (optional CLI usage)
# ---------------------------------------------------------------------------

def train_autoencoder(
    image_dir: str,
    model_path: str,
    config: Dict[str, Any],
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
) -> None:
    """
    Train the autoencoder on baseline images and save the model.

    Args:
        image_dir: Directory containing training images (PNG/JPG).
        model_path: Where to save the trained model.
        config: Config dict.
        epochs: Training epochs.
        batch_size: Batch size.
        lr: Learning rate.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise ImportError("PyTorch required for training: pip install torch") from exc

    ae_cfg = config.get("autoencoder", {})
    input_size = tuple(ae_cfg.get("input_size", [256, 256]))
    latent_dim = ae_cfg.get("latent_dim", 128)

    class ImageDataset(Dataset):
        def __init__(self, paths, size):
            self.paths = paths
            self.size = size

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = cv2.imread(str(self.paths[idx]))
            img = cv2.resize(img, self.size)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0

    image_paths = list(Path(image_dir).glob("*.png")) + list(Path(image_dir).glob("*.jpg"))
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    dataset = ImageDataset(image_paths, (input_size[1], input_size[0]))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    detector = AnomalyDetector(config)
    model = detector.model.model
    optimiser = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    device = detector.model.device

    logger.info(f"Training autoencoder on {len(image_paths)} images for {epochs} epochs…")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += loss.item()
        avg = total_loss / len(loader)
        logger.info(f"  Epoch {epoch + 1:3d}/{epochs} — loss={avg:.6f}")

    detector.model.save(model_path)
    logger.info(f"Training complete. Model saved to {model_path}")
