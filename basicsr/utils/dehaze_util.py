"""Shared dataset pairing, checkpoint loading, and evaluation metrics for FSR-Net."""
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as _sk_psnr
from skimage.metrics import structural_similarity as _sk_ssim

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def natural_sort_key(path: Path):
    parts = re.split(r'(\d+)', path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def list_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f'Image directory does not exist: {folder}')
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS),
        key=natural_sort_key,
    )


def _strip_role_suffix(stem: str) -> str:
    return re.sub(r'(_|-)?(hazy|haze|input|lq|gt|clean|clear)$', '', stem, flags=re.IGNORECASE)


def _match_pairs(lq_files: List[Path], gt_files: List[Path], strategy: str) -> Optional[List[Tuple[Path, Path]]]:
    key_fn = {
        'exact': lambda p: p.name,
        'stem': lambda p: p.stem,
        'role': lambda p: _strip_role_suffix(p.stem),
        'prefix': lambda p: p.stem.split('_')[0],
    }[strategy]

    gt_map: Dict[str, Path] = {}
    for g in gt_files:
        k = key_fn(g)
        if k in gt_map:
            return None
        gt_map[k] = g

    pairs: List[Tuple[Path, Path]] = []
    seen_gt = set()
    for lq in lq_files:
        k = key_fn(lq)
        gt = gt_map.get(k)
        if gt is None or gt in seen_gt:
            return None
        seen_gt.add(gt)
        pairs.append((lq, gt))
    return pairs if len(pairs) == len(lq_files) else None


def discover_pairs(lq_dir: Path, gt_dir: Optional[Path] = None,
                   pair_mode: str = 'auto') -> List[Tuple[Path, Optional[Path]]]:
    """Pair hazy inputs with optional GT references across common dehazing directory layouts."""
    lq_files = list_images(lq_dir)
    if not lq_files:
        raise ValueError(f'No valid images found in: {lq_dir}')

    if gt_dir is None:
        return [(p, None) for p in lq_files]

    gt_files = list_images(gt_dir)
    if not gt_files:
        raise ValueError(f'No valid GT images found in: {gt_dir}')

    strategies = ['exact', 'stem', 'role', 'prefix'] if pair_mode == 'auto' else [pair_mode]
    for strat in strategies:
        if strat not in {'exact', 'stem', 'role', 'prefix'}:
            raise ValueError(f'Unsupported pair_mode: {pair_mode}')
        matched = _match_pairs(lq_files, gt_files, strat)
        if matched is not None:
            return matched

    raise ValueError(
        f'Could not uniquely pair {len(lq_files)} LQ images in {lq_dir} '
        f'with {len(gt_files)} GT images in {gt_dir} using pair_mode={pair_mode}.'
    )


def extract_state_dict(ckpt) -> Dict[str, torch.Tensor]:
    """Extract network weights from EMA/params/model/raw checkpoint formats."""
    if isinstance(ckpt, dict):
        for key in ('ema', 'params_ema', 'params', 'model', 'state_dict'):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]
                break
        else:
            sd = ckpt
    else:
        sd = ckpt
    return {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in sd.items()
    }


def load_rgb_uint8(path: Path, resize_to: Optional[Tuple[int, int]] = None) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert('RGB')
        if resize_to is not None and img.size != resize_to:
            img = img.resize(resize_to, Image.BICUBIC)
        return np.asarray(img, dtype=np.uint8)


def rgb_to_y_matlab(img_u8: np.ndarray) -> np.ndarray:
    """MATLAB-compatible BT.601 RGB -> Y channel in [16, 235] as float64."""
    img = img_u8.astype(np.float64)
    return (
        65.481 * (img[..., 0] / 255.0)
        + 128.553 * (img[..., 1] / 255.0)
        + 24.966 * (img[..., 2] / 255.0)
        + 16.0
    )


def compute_metrics_u8(pred_u8: np.ndarray, gt_u8: np.ndarray, crop_border_y: int = 4) -> Dict[str, float]:
    """Compute zero-crop RGB PSNR/SSIM and border-cropped Y-channel PSNR/SSIM."""
    psnr_rgb = float(_sk_psnr(gt_u8, pred_u8, data_range=255))
    ssim_rgb = float(_sk_ssim(gt_u8, pred_u8, data_range=255, channel_axis=-1))

    y_pred = rgb_to_y_matlab(pred_u8)
    y_gt = rgb_to_y_matlab(gt_u8)
    if crop_border_y > 0 and min(y_pred.shape[:2]) > 2 * crop_border_y:
        b = crop_border_y
        y_pred = y_pred[b:-b, b:-b]
        y_gt = y_gt[b:-b, b:-b]
    mse_y = float(np.mean((y_pred - y_gt) ** 2))
    psnr_y = float('inf') if mse_y == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse_y))
    ssim_y = float(_sk_ssim(y_gt, y_pred, data_range=255.0))

    return {
        'psnr_rgb': psnr_rgb,
        'ssim_rgb': ssim_rgb,
        'psnr_y': psnr_y,
        'ssim_y': ssim_y,
    }
