"""Standalone paired image folder evaluator for FSR-Net."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from basicsr.utils.dehaze_util import compute_metrics_u8, discover_pairs, load_rgb_uint8

try:
    import lpips as _lpips_pkg
except ImportError:
    _lpips_pkg = None


def main():
    p = argparse.ArgumentParser(description='Evaluate restored images against ground truth')
    p.add_argument('--pred', type=Path, required=True, help='Folder of restored images')
    p.add_argument('--gt', type=Path, required=True, help='Folder of ground-truth images')
    p.add_argument('--pair-mode', type=str, default='auto', choices=['auto', 'exact', 'stem', 'role', 'prefix'])
    p.add_argument('--resize-to', type=str, default='', help='Optional W,H resize before evaluation')
    p.add_argument('--out', type=Path, default=None, help='Optional JSON summary output path')
    p.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    args = p.parse_args()

    resize_wh = None
    if args.resize_to:
        parts = args.resize_to.lower().replace('x', ',').split(',')
        resize_wh = (int(parts[0]), int(parts[1]))

    pairs = discover_pairs(args.pred, args.gt, args.pair_mode)
    device = torch.device('cuda' if (args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())) else 'cpu')
    lpips_fn = _lpips_pkg.LPIPS(net='alex', version='0.1').eval().to(device) if _lpips_pkg is not None else None

    rows = []
    for pred_path, gt_path in pairs:
        pred_u8 = load_rgb_uint8(pred_path, resize_wh)
        gt_u8 = load_rgb_uint8(gt_path, resize_wh)
        if pred_u8.shape != gt_u8.shape:
            raise ValueError(f'Shape mismatch for {pred_path.name}: {pred_u8.shape} vs {gt_u8.shape}')
        m = compute_metrics_u8(pred_u8, gt_u8)
        row = {'name': pred_path.name, **m}
        if lpips_fn is not None:
            p_t = torch.from_numpy(pred_u8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1.0
            g_t = torch.from_numpy(gt_u8).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1.0
            with torch.no_grad():
                row['lpips'] = float(lpips_fn(p_t, g_t).item())
        rows.append(row)

    summary = {
        'count': len(rows),
        'psnr_rgb': float(np.mean([r['psnr_rgb'] for r in rows])),
        'ssim_rgb': float(np.mean([r['ssim_rgb'] for r in rows])),
        'psnr_y': float(np.mean([r['psnr_y'] for r in rows])),
        'ssim_y': float(np.mean([r['ssim_y'] for r in rows])),
    }
    if rows and 'lpips' in rows[0]:
        summary['lpips'] = float(np.mean([r['lpips'] for r in rows]))

    print(
        f"Evaluated {summary['count']} pairs | RGB={summary['psnr_rgb']:.4f}/{summary['ssim_rgb']:.4f} | "
        f"Y={summary['psnr_y']:.4f}/{summary['ssim_y']:.4f}"
        + (f" | LPIPS={summary['lpips']:.5f}" if 'lpips' in summary else '')
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'summary': summary, 'per_image': rows}, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
