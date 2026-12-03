"""Evaluate Phase 2 best FSRNetV2 EMA checkpoints on all 1000 RESIDE-6K test images using GPU1."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

import numpy as np
from PIL import Image
import torch
import pyiqa

ROOT = Path('/home/hexiaodong/code/FSR-Net_revision_20261027')
P2_DIR = Path('/home/hexiaodong/code/FSR-Net_revision_20261027/review_runs/RESIDE6K_FSRNET_V2_P2_LARGECROP_GPU0_20261202')
OUT_DIR = Path(__file__).resolve().parent
SPLIT_MANIFEST = ROOT / 'review_runs/RESIDE6K_FORMAL_STAGE2_GPU0_20261121/split_manifest.json'

sys.path.insert(0, str(ROOT))
from basicsr.archs import build_network
from basicsr.archs.fsrnet_v2_arch import AxialSS2D


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0


def gpu_rgb_psnr_u8(pred_clamped: torch.Tensor, gt_t: torch.Tensor) -> float:
    pred_u8 = pred_clamped.mul(255.0).round()
    gt_u8 = gt_t.mul(255.0).round()
    mse = (pred_u8.double() - gt_u8.double()).square().mean()
    if mse == 0:
        return 100.0
    return float(10.0 * torch.log10((255.0 ** 2) / mse))


def score_pair(pred_t: torch.Tensor, gt_t: torch.Tensor, rgb_ssim_m, y_psnr_m, y_ssim_m, lpips_m):
    pred_clamped = pred_t.clamp(0.0, 1.0)
    pred_u8_t = pred_clamped.mul(255.0).round() / 255.0
    rgb_psnr = gpu_rgb_psnr_u8(pred_clamped, gt_t)
    rgb_ssim = float(rgb_ssim_m(pred_u8_t, gt_t))
    y_psnr = float(y_psnr_m(pred_clamped, gt_t))
    y_ssim = float(y_ssim_m(pred_clamped, gt_t))
    lp = float(lpips_m(pred_clamped, gt_t))
    assert np.isfinite([rgb_psnr, rgb_ssim, y_psnr, y_ssim, lp]).all()
    return dict(rgb_psnr=rgb_psnr, rgb_ssim=rgb_ssim, y_psnr=y_psnr, y_ssim=y_ssim, lpips=lp)


def agg(rows):
    keys = ('rgb_psnr', 'rgb_ssim', 'y_psnr', 'y_ssim', 'lpips')
    return {k: float(np.mean([r[k] for r in rows])) for k in keys} | {'count': len(rows)}


def split_test(rows, total_fwd_ms: float):
    avg_ms = float(total_fwd_ms / len(rows))
    return {
        'all': agg(rows) | {'avg_ms_per_img': avg_ms},
        'outdoor': agg([r for r in rows if r['name'].endswith('.jpg')]),
        'indoor': agg([r for r in rows if r['name'].endswith('.png')]),
    }


def attach_noscale_hooks(model):
    hooks = []
    for mod in model.modules():
        if isinstance(mod, AxialSS2D):
            hooks.append(
                mod.register_forward_pre_hook(
                    lambda md, inp: setattr(
                        md, 'ref_len', inp[0].shape[3] if md.axis == 'horizontal' else inp[0].shape[2]
                    )
                )
            )
    assert len(hooks) > 0, 'No AxialSS2D modules found'
    return hooks


def eval_checkpoint(ckpt_name: str, ckpt_path: Path, test_pairs, root: Path, metrics):
    rgb_ssim_m, y_psnr_m, y_ssim_m, lpips_m = metrics
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch_cfg = ck.get('arch_cfg', {'type': 'FSRNetV2'})
    model = build_network(arch_cfg)
    model.load_state_dict(ck['ema'], strict=True)
    model.cuda().eval().requires_grad_(False)
    attach_noscale_hooks(model)
    step = int(ck['step'])
    print(f'Loaded {ckpt_name} at step {step}', flush=True)

    # Warmup
    with torch.inference_mode():
        w0 = to_tensor(np.array(Image.open(root / 'test/hazy' / test_pairs[0]['name']).convert('RGB')))
        _ = model(w0)
        torch.cuda.synchronize()

    t0 = time.time()
    fwd_ms_nat = 0.0
    fwd_ms_tta = 0.0
    nat_rows, tta_rows = [], []

    with torch.inference_mode():
        for i, row in enumerate(test_pairs, 1):
            lq = to_tensor(np.array(Image.open(root / 'test/hazy' / row['name']).convert('RGB')))
            gt = to_tensor(np.array(Image.open(root / 'test/GT' / row['name']).convert('RGB')))

            torch.cuda.synchronize()
            tf0 = time.perf_counter()
            p_orig = model(lq)['output']
            torch.cuda.synchronize()
            dt1 = (time.perf_counter() - tf0) * 1000.0

            tf1 = time.perf_counter()
            p_flip = torch.flip(model(torch.flip(lq, dims=(-1,)))['output'], dims=(-1,))
            p_tta = (0.5 * (p_orig + p_flip)).clamp(0.0, 1.0)
            torch.cuda.synchronize()
            dt2 = (time.perf_counter() - tf1) * 1000.0

            fwd_ms_nat += dt1
            fwd_ms_tta += dt1 + dt2

            s_n = score_pair(p_orig, gt, rgb_ssim_m, y_psnr_m, y_ssim_m, lpips_m)
            s_t = score_pair(p_tta, gt, rgb_ssim_m, y_psnr_m, y_ssim_m, lpips_m)
            s_n['name'] = row['name']
            s_t['name'] = row['name']
            nat_rows.append(s_n)
            tta_rows.append(s_t)

            if i % 250 == 0:
                print(f'[{ckpt_name}@{step}] {i}/1000 elapsed={time.time()-t0:.1f}s', flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        'checkpoint_file': ckpt_name,
        'step': step,
        'native': split_test(nat_rows, fwd_ms_nat),
        'hflip_tta': split_test(tta_rows, fwd_ms_tta),
        'elapsed_sec': time.time() - t0,
    }


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding='utf-8'))
    root = Path(manifest['dataset_root'])
    test_pairs = manifest['test']
    assert len(test_pairs) == 1000

    metrics = (
        pyiqa.create_metric('ssim', device='cuda', test_y_channel=False, crop_border=0),
        pyiqa.create_metric('psnr', device='cuda', test_y_channel=True, crop_border=4),
        pyiqa.create_metric('ssim', device='cuda', test_y_channel=True, crop_border=4),
        pyiqa.create_metric('lpips', device='cuda'),
    )

    summary = {'results': []}
    seen_steps = set()
    for name in ('best_ema_combo.pth', 'best_ema_s620.pth', 'best_ema_rgb.pth'):
        p = P2_DIR / name
        if not p.exists():
            continue
        meta_p = p.with_suffix('.json')
        if meta_p.exists():
            st = int(json.loads(meta_p.read_text(encoding='utf-8'))['step'])
            if st in seen_steps:
                print(f'Skipping {name} (duplicate step {st})', flush=True)
                continue
        res = eval_checkpoint(name, p, test_pairs, root, metrics)
        seen_steps.add(res['step'])
        summary['results'].append(res)
        atomic_json(OUT_DIR / 'summary.json', summary)
        print(f'Saved {name}@{res["step"]} to summary.json', flush=True)

    print('DONE_EVAL_P2_TEST1000', flush=True)


if __name__ == '__main__':
    main()
