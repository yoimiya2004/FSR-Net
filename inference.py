"""Unified inference and evaluation script for FSR-Net."""
import argparse
import json
from pathlib import Path
import time
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from basicsr.archs.fsrnet_arch import FSRNet
from basicsr.utils.dehaze_util import compute_metrics_u8, discover_pairs, extract_state_dict, load_rgb_uint8

try:
    import lpips as _lpips_pkg
except ImportError:
    _lpips_pkg = None


def parse_wh(spec: str) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    parts = spec.lower().replace('x', ',').split(',')
    if len(parts) != 2:
        raise ValueError(f'Expected W,H for --resize-to, got: {spec}')
    return int(parts[0]), int(parts[1])


@torch.no_grad()
def forward_image(model: FSRNet, x: torch.Tensor, use_tta: bool = False,
                  tile_size: int = 0, tile_overlap: int = 32) -> torch.Tensor:
    def _run_once(inp: torch.Tensor) -> torch.Tensor:
        if tile_size <= 0 or (inp.shape[-2] <= tile_size and inp.shape[-1] <= tile_size):
            return model(inp)['output'].clamp(0.0, 1.0)

        _, c, h, w = inp.shape
        stride = max(tile_size - tile_overlap, 16)
        out_acc = inp.new_zeros((1, c, h, w))
        weight_acc = inp.new_zeros((1, 1, h, w))

        ys = list(range(0, max(h - tile_size, 0) + 1, stride))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(h - tile_size, 0))
        xs = list(range(0, max(w - tile_size, 0) + 1, stride))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(w - tile_size, 0))

        for y0 in ys:
            for x0 in xs:
                y1 = min(y0 + tile_size, h)
                x1 = min(x0 + tile_size, w)
                tile_out = model(inp[..., y0:y1, x0:x1])['output'].clamp(0.0, 1.0)
                out_acc[..., y0:y1, x0:x1] += tile_out
                weight_acc[..., y0:y1, x0:x1] += 1.0
        return out_acc / weight_acc.clamp_min(1.0)

    out = _run_once(x)
    if use_tta:
        out_flip = torch.flip(_run_once(torch.flip(x, dims=(-1,))), dims=(-1,))
        out = 0.5 * (out + out_flip)
    return out


def main():
    p = argparse.ArgumentParser(description='FSR-Net unified inference and evaluation')
    p.add_argument('-i', '--input', type=Path, required=True, help='Hazy image file or folder')
    p.add_argument('-g', '--gt', type=Path, default=None, help='Optional ground-truth image file or folder')
    p.add_argument('-w', '--weight', type=Path, required=True, help='Path to model checkpoint (.pth)')
    p.add_argument('-o', '--output', type=Path, default=Path('results/fsrnet'), help='Output directory')
    p.add_argument('--pair-mode', type=str, default='auto', choices=['auto', 'exact', 'stem', 'role', 'prefix'])
    p.add_argument('--resize-to', type=str, default='', help='Optional target W,H resolution')
    p.add_argument('--tta', action='store_true', help='Enable horizontal-flip test-time augmentation')
    p.add_argument('--deploy', action='store_true', help='Fuse RepConv3x3 branches for faster inference')
    p.add_argument('--tile-size', type=int, default=0, help='Enable tiled inference for ultra-large images')
    p.add_argument('--tile-overlap', type=int, default=32)
    p.add_argument('--no-save', action='store_true', help='Skip saving restored images')
    p.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    args = p.parse_args()

    device = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    resize_wh = parse_wh(args.resize_to)

    model = FSRNet().to(device)
    ckpt = torch.load(args.weight, map_location='cpu', weights_only=False)
    model.load_state_dict(extract_state_dict(ckpt), strict=True)
    if args.deploy:
        model.switch_to_deploy()
    model.eval()

    if args.input.is_file():
        pairs = [(args.input, args.gt)]
    else:
        pairs = discover_pairs(args.input, args.gt, args.pair_mode)

    if not args.no_save:
        args.output.mkdir(parents=True, exist_ok=True)

    lpips_fn = None
    if args.gt is not None and _lpips_pkg is not None:
        lpips_fn = _lpips_pkg.LPIPS(net='alex', version='0.1').eval().to(device)

    per_image = []
    total_time = 0.0

    for lq_path, gt_path in tqdm(pairs, unit='img'):
        lq_u8 = load_rgb_uint8(lq_path, resize_wh)
        x = (torch.from_numpy(lq_u8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        out = forward_image(model, x, use_tta=args.tta, tile_size=args.tile_size, tile_overlap=args.tile_overlap)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.time() - t0
        total_time += elapsed

        pred_u8 = (out[0].float().permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        if not args.no_save:
            Image.fromarray(pred_u8).save(args.output / lq_path.name)

        if gt_path is not None:
            gt_u8 = load_rgb_uint8(gt_path, resize_wh)
            m = compute_metrics_u8(pred_u8, gt_u8)
            row = {'name': lq_path.name, 'time_s': elapsed, **m}
            if lpips_fn is not None:
                p_t = torch.from_numpy(pred_u8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1.0
                g_t = torch.from_numpy(gt_u8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1.0
                with torch.no_grad():
                    row['lpips'] = float(lpips_fn(p_t, g_t).item())
            per_image.append(row)

    avg_ms = 1000.0 * total_time / max(len(pairs), 1)
    print(f'Processed {len(pairs)} images on {device} | Avg latency: {avg_ms:.2f} ms/img')

    if per_image:
        summary = {
            'count': len(per_image),
            'avg_latency_ms': avg_ms,
            'psnr_rgb': float(np.mean([r['psnr_rgb'] for r in per_image])),
            'ssim_rgb': float(np.mean([r['ssim_rgb'] for r in per_image])),
            'psnr_y': float(np.mean([r['psnr_y'] for r in per_image])),
            'ssim_y': float(np.mean([r['ssim_y'] for r in per_image])),
        }
        if 'lpips' in per_image[0]:
            summary['lpips'] = float(np.mean([r['lpips'] for r in per_image]))
        print(
            f"RGB PSNR={summary['psnr_rgb']:.4f} SSIM={summary['ssim_rgb']:.4f} | "
            f"Y PSNR={summary['psnr_y']:.4f} SSIM={summary['ssim_y']:.4f}"
            + (f" | LPIPS={summary['lpips']:.5f}" if 'lpips' in summary else '')
        )
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'metrics.json').write_text(
            json.dumps({'summary': summary, 'per_image': per_image}, indent=2, ensure_ascii=False),
            encoding='utf-8',
        )


if __name__ == '__main__':
    main()
