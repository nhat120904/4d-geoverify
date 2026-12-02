"""Frozen foundation metric depth and semantic segmentation wrappers."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SEM_IGNORE = -1
SEM_DRIVABLE_ROAD = 0
SEM_OFFROAD_CURB = 1
SEM_LANE_MARKING = 2
SEM_DYNAMIC_AGENT = 3
SEM_STATIC_OBSTACLE = 4

_GROUP_NAMES = {
    SEM_IGNORE: "ignore",
    SEM_DRIVABLE_ROAD: "drivable_road",
    SEM_OFFROAD_CURB: "offroad_curb",
    SEM_LANE_MARKING: "lane_marking",
    SEM_DYNAMIC_AGENT: "dynamic_agent",
    SEM_STATIC_OBSTACLE: "static_obstacle",
}

_OFFROAD_KEYWORDS = (
    "curb",
    "sidewalk",
    "terrain",
    "vegetation",
    "pedestrian area",
    "bike lane",
    "parking",
    "rail track",
    "traffic island",
    "median",
    "sand",
    "snow",
    "water",
)

_DYNAMIC_KEYWORDS = (
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "person",
    "bicyclist",
    "motorcyclist",
    "other rider",
    "wheeled slow",
    "trailer",
    "caravan",
    "on rails",
    "boat",
)

_STATIC_KEYWORDS = (
    "building",
    "wall",
    "fence",
    "guard rail",
    "barrier",
    "pole",
    "traffic light",
    "traffic sign",
    "street light",
    "bench",
    "trash can",
    "fire hydrant",
    "junction box",
    "mailbox",
    "bollard",
    "cone",
    "pylon",
    "bridge",
    "tunnel",
)


def build_mapillary_group_lut(id2label: Dict[int | str, str]) -> Tuple[np.ndarray, Dict[str, List[str]]]:
    """Map Mapillary Vistas class IDs deterministically to canonical driving semantic groups."""
    if not id2label:
        raise ValueError("id2label mapping must not be empty")

    int_items = [(int(k), str(v)) for k, v in id2label.items()]
    max_id = max(k for k, _ in int_items)
    lut = np.full(max_id + 1, SEM_IGNORE, dtype=np.int8)
    grouped_labels: Dict[str, List[str]] = {name: [] for name in _GROUP_NAMES.values()}

    for cid, raw_label in int_items:
        lbl = raw_label.strip().lower()
        if any(tok in lbl for tok in ("ego vehicle", "sky", "bird", "unlabeled")):
            grp = SEM_IGNORE
        elif ("lane marking" in lbl or "crosswalk" in lbl) and "curb" not in lbl:
            grp = SEM_LANE_MARKING
        elif (
            lbl == "road"
            or "service lane" in lbl
            or ("road" in lbl and not any(ex in lbl for ex in ("off-road", "offroad", "rail", "crosswalk", "marking")))
        ):
            grp = SEM_DRIVABLE_ROAD
        elif any(tok in lbl for tok in _OFFROAD_KEYWORDS):
            grp = SEM_OFFROAD_CURB
        elif any(tok in lbl for tok in _DYNAMIC_KEYWORDS):
            grp = SEM_DYNAMIC_AGENT
        elif any(tok in lbl for tok in _STATIC_KEYWORDS):
            grp = SEM_STATIC_OBSTACLE
        else:
            grp = SEM_IGNORE

        lut[cid] = grp
        grouped_labels[_GROUP_NAMES[grp]].append(raw_label)

    for req_grp in (SEM_DRIVABLE_ROAD, SEM_OFFROAD_CURB, SEM_LANE_MARKING, SEM_DYNAMIC_AGENT):
        req_name = _GROUP_NAMES[req_grp]
        if not grouped_labels[req_name]:
            raise ValueError(f"Mismatched taxonomy: semantic group '{req_name}' matched 0 labels")

    return lut, grouped_labels


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve compute device ('auto' -> cuda > mps > cpu)."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MetricDepthWrapper(nn.Module):
    """Frozen Depth Anything V2 Metric Outdoor depth estimator."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device: str = "auto",
    ) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device_obj = resolve_device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
        self.model.to(self.device_obj)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def estimate_depths(
        self, images: Sequence[Image.Image], batch_size: int = 12
    ) -> list[np.ndarray]:
        """Estimate metric depth maps (in meters) at each image's native resolution."""
        rgb_imgs = [img.convert("RGB") for img in images]
        depths: list[np.ndarray] = []

        for start in range(0, len(rgb_imgs), max(1, batch_size)):
            chunk = rgb_imgs[start : start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device_obj) for k, v in inputs.items()}
            if self.device_obj.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            pred = outputs.predicted_depth.float().cpu()  # (N, Hd, Wd)

            for idx, img in enumerate(chunk):
                w, h = img.size
                d = F.interpolate(
                    pred[idx : idx + 1].unsqueeze(1),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()
                depths.append(d.astype(np.float32))
        return depths


class MapillarySemanticWrapper(nn.Module):
    """Frozen Mask2Former semantic segmentation wrapper mapped to canonical driving groups."""

    def __init__(
        self,
        model_id: str = "facebook/mask2former-swin-large-mapillary-vistas-semantic",
        device: str = "auto",
    ) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.device_obj = resolve_device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id)
        self.model.to(self.device_obj)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.group_lut, self.grouped_labels = build_mapillary_group_lut(self.model.config.id2label)

    @torch.inference_mode()
    def segment_groups(
        self, images: Sequence[Image.Image], batch_size: int = 4
    ) -> list[np.ndarray]:
        """Predict per-pixel canonical driving group maps (H, W) int8."""
        rgb_imgs = [img.convert("RGB") for img in images]
        group_maps: list[np.ndarray] = []

        for start in range(0, len(rgb_imgs), max(1, batch_size)):
            chunk = rgb_imgs[start : start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device_obj) for k, v in inputs.items()}
            if self.device_obj.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            target_sizes = [(img.size[1], img.size[0]) for img in chunk]
            seg_maps = self.processor.post_process_semantic_segmentation(
                outputs, target_sizes=target_sizes
            )
            for seg_t in seg_maps:
                cls_ids = np.clip(seg_t.detach().cpu().numpy().astype(np.int64), 0, len(self.group_lut) - 1)
                group_maps.append(self.group_lut[cls_ids].astype(np.int8))
        return group_maps
