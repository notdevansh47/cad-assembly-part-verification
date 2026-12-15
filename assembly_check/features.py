"""Dense self-supervised image features (DINOv2) for local appearance comparison.

DINOv2 patch tokens describe local structure ("hex bolt head", "flat painted
plate", "hole") in a way that transfers reasonably well between a rendered
image and a photograph, and are very consistent between two crops of the same
photo. Both properties are used by the presence logic.
"""

from __future__ import annotations

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class PatchFeatureExtractor:
    def __init__(self, model_name: str = "facebook/dinov2-small", input_size: int = 560,
                 device: str | None = None, batch_size: int = 8):
        import logging

        import torch
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging

        for name in ("httpx", "httpx2", "httpcore", "httpcore2"):
            logging.getLogger(name).setLevel(logging.WARNING)
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()

        self._torch = torch
        self.patch = 14
        if input_size % self.patch:
            raise ValueError("input_size must be a multiple of 14")
        self.size = input_size
        self.grid = input_size // self.patch
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """BGR crops (already ``size x size``) -> L2-normalised features ``(N, G, G, C)``."""
        torch = self._torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops), self.batch_size):
                chunk = crops[i:i + self.batch_size]
                x = np.stack([(cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - _MEAN) / _STD
                              for c in chunk]).transpose(0, 3, 1, 2)
                tokens = self.model(pixel_values=torch.from_numpy(x).to(self.device)).last_hidden_state[:, 1:, :]
                tokens = torch.nn.functional.normalize(tokens, dim=-1)
                out.append(tokens.reshape(len(chunk), self.grid, self.grid, -1).cpu().numpy())
        return np.concatenate(out, 0)


def square_crop(img: np.ndarray, y: int, x: int, side: int, out_size: int) -> np.ndarray:
    """Crop the square [y:y+side, x:x+side] (zero padded at the borders) and resize."""
    pad = side
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    c = padded[y + pad:y + pad + side, x + pad:x + pad + side]
    return cv2.resize(c, (out_size, out_size), interpolation=cv2.INTER_AREA)


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-8)
