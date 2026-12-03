"""Phase 2 Large-Crop Fine-Tuning script for FSRNetV2 on RESIDE-6K (GPU0)."""
import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import pyiqa

ROOT = Path('/home/hexiaodong/code/FSR-Net_revision_20261027')
STAGE1_BEST = ROOT / 'review_runs/RESIDE6K_FSRNET_V2_GPU0_20261129/best_ema_rgb.pth'
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from basicsr.archs import build_network
from basicsr.archs.fsrnet_v2_arch import AxialSS2D
from basicsr.models.cal_ssim import SSIM

SPLIT_MANIFEST = ROOT / 'review_runs/RESIDE6K_FORMAL_STAGE2_GPU0_20261121/split_manifest.json'
HARD_SAMPLING = ROOT / 'review_runs/RESIDE6K_PAIRED_ZOOM24K_GPU0_20261128/TRAIN/sampling.json'

# (crop_h, crop_w, prob, micro_batch, grad_accum) -> effective batch always 16
SHAPE_SPECS = [
    (384, 384, 0.35, 4, 4),
    (400, 400, 0.25, 4, 4),
    (384, 512, 0.20, 2, 8),
    (448, 576, 0.20, 2, 8),
]


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def append_jsonl(path: Path, obj):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj) + '\n')


def attach_noscale_hooks(model: nn.Module) -> int:
    count = 0
    for mod in model.modules():
        if isinstance(mod, AxialSS2D):
            mod.register_forward_pre_hook(
                lambda md, inp: setattr(
                    md, 'ref_len', inp[0].shape[3] if md.axis == 'horizontal' else inp[0].shape[2]
                )
            )
            count += 1
    assert count > 0, 'No AxialSS2D modules found'
    return count


def fft_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast('cuda', enabled=False):
        pf = torch.fft.rfft2(pred.float())
        tf = torch.fft.rfft2(target.float())
        return F.l1_loss(torch.view_as_real(pf), torch.view_as_real(tf))


def gpu_rgb_psnr_u8(pred_clamped: torch.Tensor, gt_t: torch.Tensor) -> float:
    mse = (pred_clamped.mul(255.0).round().double() - gt_t.mul(255.0).round().double()).square().mean()
    if mse == 0:
        return 100.0
    return float(10.0 * torch.log10((255.0 ** 2) / mse))


class ResideDevDataset(Dataset):
    def __init__(self, root: Path, pairs: list):
        self.hazy_dir = root / 'train/hazy'
        self.gt_dir = root / 'train/GT'
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        row = self.pairs[idx]
        lq_np = np.asarray(Image.open(self.hazy_dir / row['name']).convert('RGB'), dtype=np.uint8)
        gt_np = np.asarray(Image.open(self.gt_dir / row['name']).convert('RGB'), dtype=np.uint8)
        lq = torch.from_numpy(lq_np.transpose(2, 0, 1).copy()).float() / 255.0
        gt = torch.from_numpy(gt_np.transpose(2, 0, 1).copy()).float() / 255.0
        return lq, gt, row['gt_sha'], row['name']


def sample_largecrop_batch(
    hazy_dir: Path,
    gt_dir: Path,
    indoor_names: list,
    outdoor_names: list,
    batch_size: int,
    crop_h: int,
    crop_w: int,
    indoor_prob: float = 0.60,
):
    lqs, gts = [], []
    for _ in range(batch_size):
        pool = indoor_names if random.random() < indoor_prob else outdoor_names
        name = random.choice(pool)
        lq_np = np.asarray(Image.open(hazy_dir / name).convert('RGB'), dtype=np.float32) / 255.0
        gt_np = np.asarray(Image.open(gt_dir / name).convert('RGB'), dtype=np.float32) / 255.0
        lq = torch.from_numpy(lq_np.transpose(2, 0, 1))
        gt = torch.from_numpy(gt_np.transpose(2, 0, 1))

        _, h, w = lq.shape
        min_scale = max(float(crop_h) / float(h), float(crop_w) / float(w))
        if (crop_h, crop_w) == (400, 400) and h == 400 and w == 400 and random.random() < 0.5:
            scale = 1.0
        else:
            scale = random.uniform(min_scale, max(min_scale, min_scale * 1.15))

        if abs(scale - 1.0) > 1e-4:
            nh = max(crop_h, int(round(h * scale)))
            nw = max(crop_w, int(round(w * scale)))
            pair = F.interpolate(torch.stack((lq, gt), dim=0), size=(nh, nw), mode='bilinear', align_corners=False)
            lq, gt = pair[0], pair[1]
        else:
            nh, nw = h, w

        top = random.randint(0, nh - crop_h)
        left = random.randint(0, nw - crop_w)
        lq = lq[:, top:top + crop_h, left:left + crop_w]
        gt = gt[:, top:top + crop_h, left:left + crop_w]

        if random.random() < 0.5:
            lq = torch.flip(lq, dims=(-1,))
            gt = torch.flip(gt, dims=(-1,))

        lqs.append(lq)
        gts.append(gt)

    return torch.stack(lqs, dim=0), torch.stack(gts, dim=0)


def compute_p2_loss(res: dict, gt: torch.Tensor, ssim_loss_fn: SSIM):
    pred_f = res['output'].float()
    s1_f = res['stage1'].float()
    gt_f = gt.float()

    diff = pred_f - gt_f
    l_charb = torch.sqrt(diff.pow(2) + 1e-6).mean()
    mse_per_img = diff.pow(2).mean(dim=(1, 2, 3))
    l_psnr_raw = torch.log(mse_per_img + 1e-8).mean()
    l_psnr = 0.015 * l_psnr_raw
    l_ssim = 1.0 - ssim_loss_fn(pred_f.clamp(0.0, 1.0), gt_f)
    l_fft = fft_l1_loss(pred_f, gt_f)
    l_s1 = F.l1_loss(s1_f, gt_f) + 0.05 * fft_l1_loss(s1_f, gt_f)

    loss = 0.5 * l_charb + l_psnr + 0.08 * l_ssim + 0.05 * l_fft + 0.15 * l_s1
    if res.get('aux_q') is not None:
        aux_f = res['aux_q'].float()
        gt_q = F.avg_pool2d(gt_f, kernel_size=4, stride=4)
        loss = loss + 0.05 * F.l1_loss(aux_f, gt_q)
    return loss, float(l_charb.item()), float(l_psnr_raw.item()), float(l_ssim.item()), float(l_s1.item())


def make_ema_model(model: nn.Module) -> nn.Module:
    ema = copy.deepcopy(model)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema_fixed(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(b)


def lr_lambda(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return (min_lr + (base_lr - min_lr) * cos) / base_lr


def run_preflight(device: torch.device, model: nn.Module, ssim_loss_fn: SSIM, use_bf16: bool):
    print('=== RUNNING PHASE 2 PREFLIGHT ===', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5)
    results = {}
    for ch, cw, _, mb, _ in SHAPE_SPECS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.rand(mb, 3, ch, cw, device=device)
        gt = torch.rand(mb, 3, ch, cw, device=device)
        model.train()
        times = []
        last_loss = None
        for it in range(2):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                res = model(x)
            loss, *_ = compute_p2_loss(res, gt, ssim_loss_fn)
            assert torch.isfinite(loss), f'Non-finite loss on {(ch, cw)}'
            loss.backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad {name}'
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
            last_loss = float(loss.item())
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        key = f'{ch}x{cw}_bs{mb}'
        results[key] = {'peak_vram_gb': round(peak_gb, 2), 'ms_per_micro': round(times[-1], 1), 'loss': round(last_loss, 4)}
        print(f'PREFLIGHT {key}: {json.dumps(results[key])}', flush=True)
        assert peak_gb < 21.0, f'VRAM too high on {key}: {peak_gb:.2f} GiB'
        del x, gt
    torch.cuda.empty_cache()
    print('PREFLIGHT_ALL_OK', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--total-steps', type=int, default=40000)
    parser.add_argument('--warmup-steps', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=8e-5)
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--val-freq', type=int, default=2000)
    parser.add_argument('--no-bf16', action='store_true')
    parser.add_argument('--init-ckpt', type=Path, default=STAGE1_BEST)
    parser.add_argument('--resume', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=777)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    device = torch.device('cuda:0')
    use_bf16 = not args.no_bf16

    arch_cfg = {'type': 'FSRNetV2'}
    model = build_network(arch_cfg).to(device)
    n_hooks_m = attach_noscale_hooks(model)

    ssim_loss_fn = SSIM().to(device)

    if args.preflight:
        ck = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['ema'], strict=True)
        run_preflight(device, model, ssim_loss_fn, use_bf16)
        return

    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding='utf-8'))
    root = Path(manifest['dataset_root'])
    hazy_dir = root / 'train/hazy'
    gt_dir = root / 'train/GT'
    train_pairs = manifest['train']
    dev_pairs = manifest['dev']
    assert len(train_pairs) == 5401 and len(dev_pairs) == 599
    hard_dev = set(json.loads(HARD_SAMPLING.read_text(encoding='utf-8'))['hard_dev'])
    scale620_indices = list(range(0, len(dev_pairs), 6))[:100]

    indoor_names = [
        r['name'] for r in train_pairs
        if r['name'].split('.')[0].isdigit() and int(r['name'].split('.')[0]) > 3000
    ]
    outdoor_names = [
        r['name'] for r in train_pairs
        if not (r['name'].split('.')[0].isdigit() and int(r['name'].split('.')[0]) > 3000)
    ]
    assert len(indoor_names) == 2703 and len(outdoor_names) == 2698

    dev_ds = ResideDevDataset(root, dev_pairs)

    # Load Stage 1 best EMA into both model & ema_model
    ck_init = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck_init['ema'], strict=True)
    ema_model = make_ema_model(model)
    n_hooks_e = attach_noscale_hooks(ema_model)
    init_step = int(ck_init.get('step', -1))
    print(f'Initialized Phase 2 from {args.init_ckpt} (stage1 step={init_step}), hooks={n_hooks_m}/{n_hooks_e}', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda st: lr_lambda(st, args.warmup_steps, args.total_steps, args.lr, args.min_lr),
    )

    rgb_ssim_m = pyiqa.create_metric('ssim', device='cuda', test_y_channel=False, crop_border=0)
    y_psnr_m = pyiqa.create_metric('psnr', device='cuda', test_y_channel=True, crop_border=4)
    y_ssim_m = pyiqa.create_metric('ssim', device='cuda', test_y_channel=True, crop_border=4)

    protocol = {
        'phase': 2,
        'init_ckpt': str(args.init_ckpt),
        'init_stage1_step': init_step,
        'arch': arch_cfg,
        'params': sum(p.numel() for p in model.parameters()),
        'axial_scale': 1.0,
        'shapes': SHAPE_SPECS,
        'indoor_prob': 0.60,
        'indoor_count': len(indoor_names),
        'outdoor_count': len(outdoor_names),
        'total_steps': args.total_steps,
        'warmup_steps': args.warmup_steps,
        'lr': args.lr,
        'min_lr': args.min_lr,
        'ema_decay': 0.999,
        'bf16': use_bf16,
        'loss': '0.5*Charb + 0.015*logMSE + 0.08*(1-SSIM) + 0.05*FFT + 0.15*(S1_L1+0.05*S1_FFT) + 0.05*aux_q',
    }
    atomic_json(RUN_DIR / 'protocol.json', protocol)

    step = 0
    best_rgb = -1.0
    best_s620 = -1.0
    best_combo = -1.0
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        ema_model.load_state_dict(ck['ema'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        step = int(ck['step'])
        best_rgb = float(ck.get('best_rgb', -1.0))
        best_s620 = float(ck.get('best_s620', -1.0))
        best_combo = float(ck.get('best_combo', -1.0))
        print(f'Resumed Phase 2 from {args.resume} at step {step}', flush=True)

    stopped = False

    def handle_stop(_sig, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    def save_ckpt(path: Path):
        tmp = path.with_suffix('.pth.tmp')
        torch.save({
            'step': step,
            'model': model.state_dict(),
            'ema': ema_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_rgb': best_rgb,
            'best_s620': best_s620,
            'best_combo': best_combo,
            'arch_cfg': arch_cfg,
        }, tmp)
        tmp.replace(path)

    @torch.inference_mode()
    def validate(cur_step: int):
        nonlocal best_rgb, best_s620, best_combo
        t_val = time.time()
        ema_model.eval()
        rgb_psnrs, rgb_ssims, y_psnrs, y_ssims, s1_psnrs = [], [], [], [], []
        hard_psnrs, other_psnrs = [], []

        for idx in range(len(dev_ds)):
            lq, gt, gt_sha, _ = dev_ds[idx]
            lq = lq.unsqueeze(0).to(device)
            gt = gt.unsqueeze(0).to(device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                res = ema_model(lq)
            pred = res['output'].float().clamp(0.0, 1.0)
            s1 = res['stage1'].float().clamp(0.0, 1.0)

            pred_u8_t = pred.mul(255.0).round() / 255.0
            rp = gpu_rgb_psnr_u8(pred, gt)
            rs = float(rgb_ssim_m(pred_u8_t, gt))
            sp = gpu_rgb_psnr_u8(s1, gt)
            yp = float(y_psnr_m(pred, gt))
            ys = float(y_ssim_m(pred, gt))

            rgb_psnrs.append(rp)
            rgb_ssims.append(rs)
            y_psnrs.append(yp)
            y_ssims.append(ys)
            s1_psnrs.append(sp)
            if gt_sha in hard_dev:
                hard_psnrs.append(rp)
            else:
                other_psnrs.append(rp)

        s620_rgb, s620_y = [], []
        for idx in scale620_indices:
            lq, gt, _, _ = dev_ds[idx]
            lq_up = F.interpolate(lq.unsqueeze(0).to(device), size=(460, 620), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            gt_up = F.interpolate(gt.unsqueeze(0).to(device), size=(460, 620), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                pred_up = ema_model(lq_up)['output'].float().clamp(0.0, 1.0)
            s620_rgb.append(gpu_rgb_psnr_u8(pred_up, gt_up))
            s620_y.append(float(y_psnr_m(pred_up, gt_up)))

        rgb_m = float(np.mean(rgb_psnrs))
        s620_m = float(np.mean(s620_rgb))
        combo_m = 0.5 * rgb_m + 0.5 * s620_m

        summary = {
            'step': cur_step,
            'rgb_psnr': rgb_m,
            'rgb_ssim': float(np.mean(rgb_ssims)),
            'y_psnr': float(np.mean(y_psnrs)),
            'y_ssim': float(np.mean(y_ssims)),
            'stage1_rgb_psnr': float(np.mean(s1_psnrs)),
            'hard_rgb_psnr': float(np.mean(hard_psnrs)),
            'other_rgb_psnr': float(np.mean(other_psnrs)),
            'scale620_rgb_psnr': s620_m,
            'scale620_y_psnr': float(np.mean(s620_y)),
            'combo_rgb': combo_m,
            'val_sec': time.time() - t_val,
        }
        if cur_step == 0:
            atomic_json(RUN_DIR / 'baseline_step0.json', summary)
        if rgb_m > best_rgb:
            best_rgb = rgb_m
            save_ckpt(RUN_DIR / 'best_ema_rgb.pth')
            atomic_json(RUN_DIR / 'best_ema_rgb.json', summary)
        if s620_m > best_s620:
            best_s620 = s620_m
            save_ckpt(RUN_DIR / 'best_ema_s620.pth')
            atomic_json(RUN_DIR / 'best_ema_s620.json', summary)
        if combo_m > best_combo:
            best_combo = combo_m
            save_ckpt(RUN_DIR / 'best_ema_combo.pth')
            atomic_json(RUN_DIR / 'best_ema_combo.json', summary)

        summary['best_rgb'] = best_rgb
        summary['best_s620'] = best_s620
        summary['best_combo'] = best_combo
        append_jsonl(RUN_DIR / 'metrics.jsonl', summary)
        print('VAL ' + json.dumps(summary), flush=True)
        torch.cuda.empty_cache()
        return summary

    # Baseline step=0 validation under scale=1.0
    if step == 0:
        validate(0)

    shape_weights = [sp[2] for sp in SHAPE_SPECS]
    t_start = time.time()
    t_log = t_start
    loss_acc = 0.0
    charb_acc = 0.0
    psnr_raw_acc = 0.0
    ssim_acc = 0.0
    s1_acc = 0.0
    log_steps = 0

    model.train()
    while step < args.total_steps and not stopped:
        ch, cw, _, mb, g_acc = random.choices(SHAPE_SPECS, weights=shape_weights, k=1)[0]
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_charb = 0.0
        step_praw = 0.0
        step_ssim = 0.0
        step_s1 = 0.0

        for _ in range(g_acc):
            lq, gt = sample_largecrop_batch(hazy_dir, gt_dir, indoor_names, outdoor_names, mb, ch, cw, 0.60)
            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                res = model(lq)
            loss_raw, lc, lp, ls, ls1 = compute_p2_loss(res, gt, ssim_loss_fn)
            (loss_raw / float(g_acc)).backward()
            step_loss += float(loss_raw.item()) / float(g_acc)
            step_charb += lc / float(g_acc)
            step_praw += lp / float(g_acc)
            step_ssim += ls / float(g_acc)
            step_s1 += ls1 / float(g_acc)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1
        update_ema_fixed(ema_model, model, decay=0.999)

        loss_acc += step_loss
        charb_acc += step_charb
        psnr_raw_acc += step_praw
        ssim_acc += step_ssim
        s1_acc += step_s1
        log_steps += 1

        if step % 50 == 0 or step == args.total_steps:
            now = time.time()
            dt = max(1e-6, now - t_log)
            sps = log_steps / dt
            eta_h = (args.total_steps - step) / max(sps, 1e-6) / 3600.0
            row = {
                'step': step,
                'loss': round(loss_acc / log_steps, 5),
                'l_charb': round(charb_acc / log_steps, 5),
                'l_psnr_raw': round(psnr_raw_acc / log_steps, 4),
                'l_ssim': round(ssim_acc / log_steps, 5),
                'l_s1': round(s1_acc / log_steps, 5),
                'lr': optimizer.param_groups[0]['lr'],
                'steps_per_sec': round(sps, 3),
                'eta_hours': round(eta_h, 2),
                'elapsed_sec': round(now - t_start, 1),
            }
            print('TRAIN ' + json.dumps(row), flush=True)
            loss_acc = charb_acc = psnr_raw_acc = ssim_acc = s1_acc = 0.0
            log_steps = 0
            t_log = now

        if step % args.val_freq == 0:
            validate(step)
            save_ckpt(RUN_DIR / 'latest.pth')
            model.train()

    save_ckpt(RUN_DIR / 'latest.pth')
    if not stopped and step % args.val_freq != 0:
        validate(step)
    print(f"FINISHED phase=2 stopped={stopped} step={step}", flush=True)


if __name__ == '__main__':
    main()
