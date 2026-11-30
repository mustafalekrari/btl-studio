"""Étape 1 — Analyse de scène : profondeur (Depth Anything V2) + masques sol/murs (OneFormer ADE20K)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import get_device, load_config


@dataclass
class SceneAnalysis:
    depth: np.ndarray                    # profondeur relative [0, 1], 1 = proche, taille HxW de l'image
    depth_image: Image.Image             # visualisation RGB, condition du ControlNet
    floor_mask: np.ndarray | None = None  # booléen HxW
    wall_mask: np.ndarray | None = None   # booléen HxW


def _normalize(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


class DepthEstimator:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import pipeline

        cfg = load_config()
        self.device = device or get_device()
        self.pipe = pipeline(
            "depth-estimation",
            model=model_id or cfg["models"]["depth"],
            device=0 if self.device == "cuda" else -1,
        )

    def __call__(self, image: Image.Image) -> SceneAnalysis:
        image = image.convert("RGB")
        out = self.pipe(image)
        depth = _normalize(out["predicted_depth"].squeeze().float().cpu().numpy())
        depth_img = Image.fromarray((depth * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
        return SceneAnalysis(depth=np.asarray(depth_img, dtype=np.float32) / 255.0,
                             depth_image=depth_img.convert("RGB"))


class SceneSegmenter:
    """Segmentation sémantique ADE20K : renvoie les masques 'floor' et 'wall'."""

    FLOOR_LABELS = ("floor", "rug", "carpet")
    WALL_LABELS = ("wall",)

    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

        cfg = load_config()
        mid = model_id or cfg["models"]["scene_segmentation"]
        self.device = device or get_device()
        self.processor = OneFormerProcessor.from_pretrained(mid)
        self.model = OneFormerForUniversalSegmentation.from_pretrained(mid).to(self.device).eval()
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.floor_ids = [i for i, n in id2label.items() if n.split(",")[0].strip() in self.FLOOR_LABELS]
        self.wall_ids = [i for i, n in id2label.items() if n.split(",")[0].strip() in self.WALL_LABELS]

    def __call__(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        import torch

        image = image.convert("RGB")
        inputs = self.processor(images=image, task_inputs=["semantic"], return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        seg = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image.size[::-1]])[0].cpu().numpy()
        return np.isin(seg, self.floor_ids), np.isin(seg, self.wall_ids)


def analyze_scene(image: Image.Image, depth: DepthEstimator,
                  segmenter: SceneSegmenter | None = None) -> SceneAnalysis:
    res = depth(image)
    if segmenter is not None:
        res.floor_mask, res.wall_mask = segmenter(image)
    return res


def floor_contact_y(floor_mask: np.ndarray, x: int, fallback: int) -> int:
    """Ordonnée la plus basse du sol visible à la colonne x (point de contact par défaut)."""
    col = np.where(floor_mask[:, int(np.clip(x, 0, floor_mask.shape[1] - 1))])[0]
    return int(col.max()) if col.size else fallback
